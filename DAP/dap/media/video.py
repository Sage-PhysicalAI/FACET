"""Frame-span decoding and CPU video validation/assembly."""

from __future__ import annotations

import json
from concurrent.futures import Executor, ThreadPoolExecutor
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


def frames(root: Path, spans: list[dict[str, Any]]) -> Iterator[Any]:
    """Yield RGB frames across files without resetting the caller's temporal state."""
    import cv2
    from dap.media.input import open_capture

    for span in spans:
        capture = open_capture(str(root / span["path"]))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot decode video: {span['path']}")
            if span["start"]:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, span["start"]) or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != span["start"]:
                    raise RuntimeError(f"Video seek mismatch: {span['path']}")
            for index in range(span["start"], span["stop"]):
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(f"Truncated video at frame {index}: {span['path']}")
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()


def probe(path: Path, *, decode_threads: int | None = None) -> dict[str, Any]:
    """Probe codec parameters and actual decoded frame count without model imports.

    Args:
        path: Video to decode and inspect.
        decode_threads: Explicit decoder thread count, or the ffprobe default.

    Returns:
        Codec parameters and the actual decoded frame count.
    """
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
               "stream=codec_name,pix_fmt,width,height,r_frame_rate,time_base,nb_read_frames", "-of", "json", str(path)]
    if decode_threads is not None:
        command[1:1] = ["-threads", str(decode_threads)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    info = streams[0]
    info["frames"] = int(info.pop("nb_read_frames"))
    info["fps"] = float(Fraction(info["r_frame_rate"]))
    if info["frames"] <= 0 or info["fps"] <= 0:
        raise ValueError(f"Invalid video frame count or FPS: {path}")
    return info


def concat_segments(segments: list[tuple[int, int, Path]], output: Path, expected_frames: int, *,
                    decode_threads: int | None = None,
                    validation_executor: Executor | None = None) -> dict[str, Any]:
    """Validate and concatenate compatible MP4s, retaining full decode checks.

    Args:
        segments: Ordered output intervals and their encoded video paths.
        output: Destination MP4 path.
        expected_frames: Required total frame count.
        decode_threads: Decoder threads for every segment and final output scan.
            None preserves the ffprobe default for existing callers.
        validation_executor: Shared pool bounding scans across independent videos.

    Returns:
        Validated encoding parameters and decoded output frame count.
    """
    if not segments:
        raise ValueError("Cannot assemble an empty video")
    ordered = sorted(segments)
    cursor = 0
    for start, stop, _ in ordered:
        if start != cursor or stop <= start:
            raise ValueError("Video segments have a gap or overlap")
        cursor = stop
    if cursor != expected_frames:
        raise ValueError("Video segment coverage is incomplete")
    if validation_executor is None:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix='video-validation') as pool:
            scans = [pool.submit(probe, path, decode_threads=decode_threads) for _, _, path in ordered]
            details = [scan.result() for scan in scans]
    else:
        scans = [validation_executor.submit(probe, path, decode_threads=decode_threads)
                 for _, _, path in ordered]
        details = [scan.result() for scan in scans]
    reference = None
    for (start, stop, _), info in zip(ordered, details):
        if info["frames"] != stop - start:
            raise ValueError("Video segment frame count differs from its source range")
        encoding = {key: value for key, value in info.items() if key != "frames"}
        if reference is not None and encoding != reference:
            raise ValueError("Video segments have incompatible encoding parameters")
        reference = encoding
    output.parent.mkdir(parents=True, exist_ok=True)
    attempt = uuid4().hex
    listing = output.with_name(f".{attempt}.concat.txt")
    temporary = output.with_name(f".{attempt}.partial.mp4")
    try:
        listing.write_text("".join("file '" + str(path.resolve()).replace("'", "'\\''") + "'\n" for _, _, path in ordered))
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(temporary)], check=True, capture_output=True)
        result = (probe(temporary, decode_threads=decode_threads) if validation_executor is None else
                  validation_executor.submit(probe, temporary, decode_threads=decode_threads).result())
        if result["frames"] != expected_frames or {key: value for key, value in result.items() if key != "frames"} != reference:
            raise ValueError("Assembled video does not preserve its encoding and frame mapping")
        temporary.replace(output)
        return result
    finally:
        listing.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
