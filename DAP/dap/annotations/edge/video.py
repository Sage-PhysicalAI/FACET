"""Stream backend grayscale masks directly into frame-aligned HEVC MP4."""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterator
from uuid import uuid4

import numpy as np

from dap.annotations.edge.streaming import AsyncEdgeWriter


def validate_video(path: Path, *, width: int, height: int, fps: float, frames: int) -> dict[str, Any]:
    """Check the finalized container against frames actually sent to the encoder.

    Read MP4 sample counts without decoding a potentially hours-long video again.
    The decoder and writer independently enforce the source and written counts.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("Edge MP4 must contain one video stream")
    info = streams[0]
    if (info.get("codec_name") != "hevc" or info.get("pix_fmt") != "yuv420p"
            or (info.get("width"), info.get("height")) != (width, height)
            or int(info.get("nb_frames", 0)) != frames
            or abs(float(Fraction(info["avg_frame_rate"])) - fps) > 1e-6
            or abs(float(info["duration"]) - frames / fps) > 1e-3):
        raise ValueError("Edge MP4 codec, shape, frame count, FPS or duration mismatch")
    return {**info, "frames": frames, "fps": fps}


class EdgeVideoWriter:
    """Feed native uint8 0/255 masks to a bounded-thread x265 subprocess."""

    def __init__(self, path: Path, *, width: int, height: int, fps: float, crf: int, encoder_threads: int) -> None:
        """Open the encoder; stderr goes to a file to prevent pipe deadlocks."""
        if min(width, height) < 16 or width % 2 or height % 2:
            raise ValueError("Edge HEVC yuv420p requires even dimensions of at least 16 pixels")
        if not math.isfinite(fps) or fps <= 0 or not 0 <= crf <= 51 or encoder_threads <= 0:
            raise ValueError("Edge encoding requires positive FPS/threads and CRF in [0, 51]")
        self.width, self.height = width, height
        self.frames = 0
        self._stderr = tempfile.TemporaryFile()
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-filter_threads", "1",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
            "-r", str(Fraction(fps).limit_denominator(1000000)), "-i", "pipe:0", "-an",
            "-c:v", "libx265", "-preset", "ultrafast", "-crf", str(crf), "-tune", "fastdecode",
            "-x265-params", f"pools={encoder_threads}:frame-threads=4:bframes=0",
            "-g", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr)
        except BaseException:
            self._stderr.close()
            raise

    def write(self, edge: np.ndarray) -> None:
        """Write the backend's existing binary bytes without packing or rescaling."""
        if edge.shape != (self.height, self.width):
            raise ValueError("Edge mask shape differs from the source video")
        if edge.dtype != np.uint8:
            raise TypeError("Edge MP4 writer requires backend-produced uint8 0/255 masks")
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(edge).tobytes())
        self.frames += 1

    def close(self) -> None:
        """Flush delayed frames and fail if ffmpeg could not finalize the MP4."""
        assert self.process.stdin is not None
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            # Read the encoder's failure after collecting its exit status.
            pass
        code = self.process.wait()
        if code:
            self._stderr.seek(0, os.SEEK_END)
            self._stderr.seek(max(0, self._stderr.tell() - 8192))
            raise RuntimeError(f"Edge ffmpeg exited with {code}: {self._stderr.read().decode(errors='replace')}")

    def release(self) -> None:
        """Reap a failed encoder and close owned descriptors on every exit path."""
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=5)
        if self.process.stdin is not None and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                # The encoder has already been reaped; discard buffered input.
                pass
        self._stderr.close()


@contextmanager
def atomic_video_writer(path: Path, *, width: int, height: int, fps: float, expected_frames: int,
                        crf: int, encoder_threads: int, queue_size: int) -> Iterator[AsyncEdgeWriter]:
    """Publish only a validated MP4; failures remove this attempt's partial file."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.partial.mp4")
    raw_writer = EdgeVideoWriter(temporary, width=width, height=height, fps=fps,
                                crf=crf, encoder_threads=encoder_threads)
    try:
        writer = AsyncEdgeWriter(raw_writer, queue_size=queue_size)
        try:
            yield writer
        finally:
            writer.close()
        if raw_writer.frames == 0 or (expected_frames and raw_writer.frames != expected_frames):
            raise ValueError("Edge MP4 writer received an incomplete source video")
        validate_video(temporary, width=width, height=height, fps=fps, frames=raw_writer.frames)
        # Link atomically without replacing a pre-existing completed result.
        os.link(temporary, path)
    finally:
        try:
            raw_writer.release()
        finally:
            temporary.unlink(missing_ok=True)
