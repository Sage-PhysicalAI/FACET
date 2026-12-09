"""Native normal MP4 output with bounded decode/predict/write overlap."""

from __future__ import annotations

from _thread import LockType
from contextlib import nullcontext
from fractions import Fraction

import subprocess
import json
import math
import time
from pathlib import Path
from typing import Any, Iterator, TypedDict

import cv2
from dap.media.input import open_capture
import numpy as np
from loguru import logger

from dap.annotations.normal.normal_ops import Intrinsics, normal_to_rgb
from dap.annotations.normal.streaming import OrderedWriter, prefetched


class SourceVideoInfo(TypedDict):
    """Container properties without a source-wide decoded frame count."""

    width: int
    height: int
    fps: float
    frames: int | None


def probe_source(path: Path) -> SourceVideoInfo:
    """Read source geometry, FPS and optional container frame count without scanning frames.

    Args:
        path: Source video containing the selected episode ranges.

    Returns:
        Container properties; frames is None when the container has no count.

    Raises:
        ValueError: The selected stream has invalid geometry, FPS or frame count.
    """
    from dap.media.input import video_uri

    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames", "-of", "json", video_uri(path)],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one Normal source video stream: {path}")
    info = streams[0]
    width, height = int(info["width"]), int(info["height"])
    try:
        fps = float(Fraction(info["r_frame_rate"]))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Invalid Normal source FPS: {path}") from error
    frames = None if info.get("nb_frames") in {None, "N/A"} else int(info["nb_frames"])
    if min(width, height) <= 0 or not math.isfinite(fps) or fps <= 0 or (frames is not None and frames <= 0):
        raise ValueError(f"Invalid Normal source video properties: {path}")
    return {"width": width, "height": height, "fps": fps, "frames": frames}


def open_encoder(
    path: Path, width: int, height: int, fps: float, keyframe_interval: int
) -> subprocess.Popen[bytes]:
    """Open an H.264 encoder using the source resolution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-g",
        str(keyframe_interval),
        "-keyint_min",
        str(keyframe_interval),
        "-sc_threshold",
        "0",
        "-pix_fmt",
        "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def finish_encoder(encoder: subprocess.Popen[bytes]) -> None:
    """Close the encoder and raise a useful error if ffmpeg failed."""
    if encoder.stdin is not None:
        encoder.stdin.close()
    stderr = (
        encoder.stderr.read().decode("utf-8", errors="replace")
        if encoder.stderr
        else ""
    )
    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with {return_code}: {stderr}")


def synchronize(torch_module: object) -> None:
    """Synchronize CUDA when the backend exposes torch."""
    torch = torch_module
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def render_video(
    backend: Any,
    input_path: Path,
    output_path: Path,
    *,
    frame_count: int,
    batch_size: int,
    intrinsics: Intrinsics,
    shape: tuple[int, int, int],
    fps: float = 30.0,
    keyframe_interval: int = 16,
    prefetch: int = 0,
    write_depth: int = 0,
    frame_ranges: list[tuple[int, int]] | None = None,
    inference_lock: LockType | None = None,
) -> dict[str, Any]:
    """Render ordered half-open source ranges, including short final batches.

    Only one worker calls the GPU model. CPU decode and visualization/encoding
    can overlap it through bounded queues. Report wall time separately from
    overlapping stage durations; do not add stage times to estimate wall time.
    """
    if min(frame_count, batch_size, fps) <= 0 or not 1 <= keyframe_interval <= 30:
        raise ValueError("positive counts/FPS and GOP between 1 and 30 required")
    if min(prefetch, write_depth) < 0:
        raise ValueError("queue depths must be non-negative")
    ranges = [(0, frame_count)] if frame_ranges is None else frame_ranges
    previous_stop = 0
    decode_ranges: list[tuple[int, int]] = []
    for start, stop in ranges:
        if start < previous_stop or stop <= start:
            raise ValueError("frame ranges must be ordered, nonoverlapping and nonnegative")
        if decode_ranges and start == previous_stop:
            decode_ranges[-1] = (decode_ranges[-1][0], stop)
        else:
            decode_ranges.append((start, stop))
        previous_stop = stop
    if sum(stop - start for start, stop in ranges) != frame_count:
        raise ValueError("frame ranges must match frame_count")
    if output_path.exists():
        raise FileExistsError(output_path)
    timings = dict(decode_seconds=0.0, predict_seconds=0.0, encode_submit_seconds=0.0)
    capture = None
    encoder = None
    rendered = 0
    started = time.perf_counter()

    def decode() -> Iterator[tuple[int, list[np.ndarray]]]:
        """Seek to selected spans and decode their frames without resampling."""
        assert capture is not None
        source_cursor = 0
        output_cursor = 0
        for start, stop in decode_ranges:
            decode_started = time.perf_counter()
            if start != source_cursor:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, start) or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != start:
                    raise RuntimeError(f"Video seek mismatch at source frame {start}: {input_path}")
            timings["decode_seconds"] += time.perf_counter() - decode_started
            for offset in range(start, stop, batch_size):
                frames = []
                decode_started = time.perf_counter()
                for _ in range(min(batch_size, stop - offset)):
                    is_read, frame = capture.read()
                    if not is_read or frame.shape != shape:
                        raise RuntimeError(f"missing/wrong-sized source frame {offset + len(frames)}")
                    frames.append(frame)
                timings["decode_seconds"] += time.perf_counter() - decode_started
                yield output_cursor, frames
                output_cursor += len(frames)
            source_cursor = stop

    def write(predictions: list[Any]) -> None:
        """Map the original float32 predictions and feed the CPU encoder."""
        assert encoder is not None and encoder.stdin is not None
        write_started = time.perf_counter()
        for prediction in predictions:
            if (
                prediction.normal.shape != shape
                or not np.isfinite(prediction.normal).all()
            ):
                raise RuntimeError(
                    "model output has invalid native shape or nonfinite values"
                )
            encoder.stdin.write(
                np.ascontiguousarray(normal_to_rgb(prediction.normal)).tobytes()
            )
        timings["encode_submit_seconds"] += time.perf_counter() - write_started

    try:
        capture = open_capture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open {input_path}")
        if abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 1e-3:
            raise ValueError("source FPS differs; this renderer does not resample")
        encoder = open_encoder(output_path, shape[1], shape[0], fps, keyframe_interval)
        with prefetched(decode(), prefetch) as batches:
            with OrderedWriter(write, write_depth) as writer:
                for offset, frames in batches:
                    prepared = backend.prepare_batch(frames) if inference_lock is not None else None
                    with inference_lock if inference_lock is not None else nullcontext():
                        synchronize(backend.torch)
                        predict_started = time.perf_counter()
                        predictions = (backend.predict_batch(frames, [intrinsics] * len(frames))
                                       if inference_lock is None else
                                       backend.predict_prepared_batch(prepared, [intrinsics] * len(frames)))
                        synchronize(backend.torch)
                        timings["predict_seconds"] += time.perf_counter() - predict_started
                    if len(predictions) != len(frames):
                        raise RuntimeError("model returned the wrong frame count")
                    writer.submit(predictions)
                    rendered += len(frames)
                    if rendered % 30 < batch_size or rendered == frame_count:
                        logger.info("Rendered {}/{} frames", rendered, frame_count)
        flush_started = time.perf_counter()
        finish_encoder(encoder)
        timings["encode_flush_seconds"] = time.perf_counter() - flush_started
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait(timeout=5)
        if capture is not None:
            capture.release()
    return dict(
        frames=rendered,
        streaming_seconds=time.perf_counter() - started,
        video=str(output_path),
        video_bytes=output_path.stat().st_size,
        batch_size=batch_size,
        prefetch_batches=prefetch,
        writer_queue_batches=write_depth,
        **timings,
    )


def validate_video(
    path: Path,
    *,
    frames: int,
    shape: tuple[int, int, int],
    fps: float = 30.0,
    max_gop: int = 16,
) -> dict[str, Any]:
    """Inspect the actual encoded bitstream instead of trusting encoder options."""
    result = subprocess.run(
        [
            "ffprobe",
            "-threads",
            "4",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames,duration:frame=key_frame",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    if len(payload.get('streams', [])) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    metadata = payload['streams'][0]
    numerator, denominator = map(int, str(metadata["avg_frame_rate"]).split("/"))
    if (
        int(metadata["nb_read_frames"]) != frames
        or (metadata["height"], metadata["width"]) != shape[:2]
        or abs(numerator / denominator - fps) > 1e-6
        or abs(float(metadata["duration"]) - frames / fps) > 1e-3
    ):
        raise RuntimeError("MP4 frame count, native dimensions, FPS or duration is incorrect")
    records = payload["frames"]
    keyframes = [index for index, frame in enumerate(records) if frame["key_frame"]]
    if len(records) != frames or not keyframes or keyframes[0] != 0:
        raise RuntimeError("MP4 frame/keyframe index is invalid")
    gap = max(right - left for left, right in zip(keyframes, keyframes[1:] + [frames]))
    if gap > max_gop:
        raise RuntimeError(f"MP4 keyframe interval {gap} exceeds {max_gop}")
    return dict(**metadata, keyframe_indices=keyframes, max_keyframe_interval=gap)
