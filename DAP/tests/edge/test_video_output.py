"""Direct Edge HEVC matches the supplied conversion recipe without packed I/O."""

from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from dap.annotations.edge.video import atomic_video_writer, validate_video
from dap.registry import NODES


def decode(path: Path) -> bytes:
    """Decode actual HEVC frames to RGB for comparisons across writing paths."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          check=True, capture_output=True).stdout


def test_direct_encoding_matches_conversion_recipe(tmp_path: Path) -> None:
    """The same masks yield the same decoded pixels as edge2mp4.py --crf 26."""
    masks = np.zeros((9, 24, 32), np.uint8)
    for index, mask in enumerate(masks):
        mask[:, index * 3:index * 3 + 3] = 255
    direct = tmp_path / "direct.mp4"
    with atomic_video_writer(direct, width=32, height=24, fps=30, expected_frames=9,
                             crf=26, encoder_threads=1, queue_size=2) as writer:
        for mask in masks:
            writer.write(mask)
    reference = tmp_path / "reference.mp4"
    # Match the user's decompressed bit-mask -> gray rawvideo conversion.
    unpacked = np.unpackbits(np.packbits(masks, axis=2, bitorder="little"), axis=2, bitorder="little") * 255
    subprocess.run([
        "ffmpeg", "-v", "error", "-n", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", "32x24", "-r", "30", "-i", "pipe:0", "-c:v", "libx265", "-preset", "ultrafast",
        "-crf", "26", "-tune", "fastdecode", "-x265-params", "pools=1:frame-threads=4:bframes=0",
        "-g", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(reference),
    ], input=unpacked.tobytes(), check=True, capture_output=True)
    assert decode(direct) == decode(reference)
    details = validate_video(direct, width=32, height=24, fps=30, frames=9)
    assert details["codec_name"] == "hevc"
    assert len(decode(direct)) == 9 * 24 * 32 * 3
    assert {path.suffix for path in tmp_path.iterdir()} == {".mp4"}


@pytest.mark.parametrize("failure", ["inference", "shape", "dtype", "count", "encoder"])
def test_failed_attempt_never_exposes_completed_mp4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """GPU, frame, codec and final-count errors clean up only this attempt."""
    if failure == "encoder":
        original = subprocess.Popen

        def fail_encoder(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
            """Run real ffmpeg with an unavailable encoder to exercise pipe cleanup."""
            command[command.index("libx265")] = "missing_edge_encoder"
            return original(command, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", fail_encoder)
    target = tmp_path / "file-042.mp4"
    with pytest.raises((RuntimeError, ValueError)):
        with atomic_video_writer(target, width=32, height=24, fps=30, expected_frames=2,
                                 crf=26, encoder_threads=1, queue_size=1) as writer:
            mask = np.zeros((24, 32), np.uint8)
            if failure == "shape":
                mask = mask[:16]
            elif failure == "dtype":
                mask = mask.astype(np.float32)
            writer.write(mask)
            if failure == "inference":
                raise RuntimeError("inference failed")
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    """Retry cannot replace an already completed file, including foreign data."""
    target = tmp_path / "file-042.mp4"
    target.write_bytes(b"existing result")
    with pytest.raises(FileExistsError):
        with atomic_video_writer(target, width=32, height=24, fps=30, expected_frames=1,
                                 crf=26, encoder_threads=1, queue_size=1):
            pytest.fail("Existing output must fail before encoder startup")
    assert target.read_bytes() == b"existing result"


@pytest.mark.parametrize("params", [{"crf": -1}, {"crf": 52}, {"encoder_threads": 0}, {"compression": "zstd"}])
def test_invalid_encoding_configuration_is_rejected(params: dict[str, Any]) -> None:
    """Invalid or unknown encoding parameters are rejected before planning."""
    spec = NODES["edge"]
    with pytest.raises(ValueError):
        spec.validate({**{name: "fixture" for name in spec.required}, **params})
    assert spec.defaults["crf"] == 26 and spec.schema_version == "1"
