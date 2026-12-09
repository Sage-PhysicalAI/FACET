"""Shared numeric video encoder for depth and optical flow."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

VIDEO_PIX_FMT = "gray12le"
VIDEO_CODEC = "libx265"
VIDEO_GOP = 2
ENCODER_THREADS = 4
X265_PARAMS = f"lossless=1:pools={ENCODER_THREADS}:frame-threads=2"


class Gray12Encoder:
    """Stream numeric 12-bit frames into lossless HEVC without model dependencies."""

    def __init__(self, path: Path, packed_width: int, height: int, fps: float,
                 *, preset: str = "medium") -> None:
        """Open a bounded ffmpeg pipe using the established numeric video codec."""
        if preset not in {"ultrafast", "superfast", "veryfast", "faster", "fast",
                          "medium", "slow", "slower", "veryslow", "placebo"}:
            raise ValueError(f"Unsupported x265 preset: {preset}")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        self.path = path
        self.packed_width = packed_width
        self.height = height
        self.frames = 0
        self.log_path = path.with_name(f"{path.name}.ffmpeg.log")
        self.log = self.log_path.open("wb")
        self.process = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", VIDEO_PIX_FMT,
                "-s:v", f"{packed_width}x{height}",
                "-r", f"{fps:.12g}", "-i", "pipe:0", "-an",
                "-c:v", VIDEO_CODEC, "-preset", preset, "-g", str(VIDEO_GOP),
                "-x265-params", X265_PARAMS,
                "-pix_fmt", VIDEO_PIX_FMT,
                "-threads", str(ENCODER_THREADS),
                "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE, stderr=self.log,
        )

    def write(self, codes: np.ndarray) -> None:
        """Write an aligned uint16 batch with one 12-bit grayscale channel."""
        if codes.dtype != np.uint16 or codes.shape[1:] != (self.height, self.packed_width):
            raise ValueError(f"expected uint16 [B, {self.height}, {self.packed_width}], "
                             f"got {codes.dtype} {codes.shape}")
        self.process.stdin.write(np.ascontiguousarray(codes).tobytes())
        self.frames += len(codes)

    def close(self) -> None:
        """Finish encoding and propagate failures with the ffmpeg diagnostic."""
        self.process.stdin.close()
        returncode = self.process.wait()
        self.log.close()
        if returncode:
            detail = self.log_path.read_text(errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (exit {returncode}) for {self.path}: {detail}")
        self.log_path.unlink(missing_ok=True)

    def abort(self) -> None:
        """Terminate an incomplete encoder and reap its process."""
        if self.process.stdin is not None and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if not self.log.closed:
            self.log.close()
        self.log_path.unlink(missing_ok=True)
