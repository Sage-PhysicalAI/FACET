"""Depth assembly retains full decoding while bounding decoder threads."""

import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pytest

from dap.annotations.depth.assembly import assemble_depth
from dap.media.encoding import Gray12Encoder
from dap.media.video import concat_segments
from dap.storage.objects import ObjectStore


def test_depth_assembly_uses_four_threads_for_every_decode(tmp_path: Path) -> None:
    """Real segment and final scans use four threads without changing codes."""
    store = ObjectStore(str(tmp_path / "state"))
    camera = "observation.images.top"
    source_video = f"videos/{camera}/chunk-000/file-000.mp4"
    receipts = []
    arrays = []
    for episode in range(2):
        codes = np.random.default_rng(episode).integers(0, 4096, (3, 24, 32), dtype=np.uint16)
        arrays.append(codes)
        path = tmp_path / f"segment-{episode}.mp4"
        encoder = Gray12Encoder(path, 32, 24, 30)
        encoder.write(codes)
        encoder.close()
        artifact = store.upload_unique(f"segments/{episode}.mp4", path)
        artifact["metadata"] = {"kind": "depth_segment", "camera": camera,
                                "source_video": source_video, "episode": episode,
                                "start": episode * 3, "stop": (episode + 1) * 3}
        receipts.append({"camera": camera, "artifacts": [artifact], "episode_mappings": [
            {"episode_index": episode, "videos": {camera: [
                {"path": source_video, "start": episode * 3, "stop": (episode + 1) * 3,
                 "episode_start": 0}]}}]})
    with patch("dap.media.video.subprocess.run", wraps=subprocess.run) as run:
        videos, _ = assemble_depth(store, {"dataset_key": "fixture", "dataset_uri": "fixture"},
                                   receipts, tmp_path / "assembly")
    probes = [call.args[0] for call in run.call_args_list if "-count_frames" in call.args[0]]
    assert len(probes) == 3
    assert all("-threads" in command and command[command.index("-threads") + 1] == "4"
               for command in probes)
    artifact = next(value for value in videos.values() if value["metadata"]["kind"] == "video")
    assert artifact["metadata"]["video_info"]["frames"] == 6
    result = subprocess.run(["ffmpeg", "-v", "error", "-i", str(store.root / artifact["key"]),
                             "-f", "rawvideo", "-pix_fmt", "gray12le", "pipe:1"],
                            check=True, capture_output=True)
    assert result.stdout == np.concatenate(arrays).tobytes()


@pytest.mark.parametrize("decode_threads", [None, 8])
def test_concat_retains_frame_count_failure(tmp_path: Path, decode_threads: int | None) -> None:
    """Thread selection preserves segment frame-count rejection and caller defaults."""
    info = {"codec_name": "hevc", "pix_fmt": "gray12le", "width": 32, "height": 24,
            "r_frame_rate": "30/1", "time_base": "1/15360", "nb_read_frames": "2"}
    result = subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [info]}))
    options = {} if decode_threads is None else {"decode_threads": decode_threads}
    with patch("dap.media.video.subprocess.run", return_value=result) as run:
        with pytest.raises(ValueError, match="segment frame count"):
            concat_segments([(0, 3, tmp_path / "segment.mp4")], tmp_path / "output.mp4", 3, **options)
    command = run.call_args.args[0]
    assert ("-threads" in command) == (decode_threads is not None)


def test_concat_rejects_incomplete_final_video(tmp_path: Path) -> None:
    """Eight-thread decoding still rejects a truncated merged output."""
    info = {"codec_name": "hevc", "pix_fmt": "gray12le", "width": 32, "height": 24,
            "r_frame_rate": "30/1", "time_base": "1/15360", "nb_read_frames": "3"}
    segment = subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [info]}))
    final = subprocess.CompletedProcess([], 0, stdout=json.dumps({
        "streams": [{**info, "nb_read_frames": "2"}]}))
    with patch("dap.media.video.subprocess.run", side_effect=[
        segment, subprocess.CompletedProcess([], 0), final,
    ]):
        with pytest.raises(ValueError, match="Assembled video"):
            concat_segments([(0, 3, tmp_path / "segment.mp4")], tmp_path / "output.mp4", 3,
                            decode_threads=8)
    assert not (tmp_path / "output.mp4").exists()
