"""Source-resolution color flow videos."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FLOW_CAP = 16.0
VIDEO_CODEC = "libx264"
VIDEO_CODEC_NAME = "h264"
VIDEO_PIX_FMT = "yuv420p"
VIDEO_GOP = 30
VIDEO_PRESET = "medium"
VIDEO_CRF = 23
ENCODER_THREADS = 4


PROCESS_RES = 504
MODEL_PATCH_SIZE = 14
PROCESS_RES_METHOD = "upper_bound_resize"


def visualization_pix_fmt(width: int, height: int) -> str:
    """Preserve odd source dimensions using 4:4:4 instead of padding or cropping."""
    return "yuv444p" if width % 2 or height % 2 else VIDEO_PIX_FMT


def visualize_flow(flow: np.ndarray, width: int, height: int,
                   flow_cap: float) -> np.ndarray:
    """Render source-pixel vectors as RGB at the exact source dimensions.

    Args:
        flow: Finite [B, grid H, grid W, 2] vectors in source pixels.
        width: Source video width.
        height: Source video height.
        flow_cap: Source-pixel magnitude rendered at maximum brightness.

    Returns:
        RGB uint8 frames; zero motion is black. Directions rotate clockwise
        in image coordinates: right red, down yellow-green, left cyan, up violet.
    """
    import cv2

    if flow.ndim != 4 or flow.shape[-1] != 2 or not np.isfinite(flow).all():
        raise ValueError("Expected finite flow [B, H, W, 2]")
    if min(width, height) <= 0 or not np.isfinite(flow_cap) or flow_cap <= 0:
        raise ValueError("Dimensions and finite flow_cap must be positive")
    frames = []
    for vectors in flow:
        resized = cv2.resize(vectors, (width, height), interpolation=cv2.INTER_LINEAR)
        dx, dy = resized[..., 0], resized[..., 1]
        hue = np.mod(np.arctan2(dy, dx), 2 * np.pi) * (180 / np.pi)
        value = np.sqrt(np.minimum(np.hypot(dx, dy) / flow_cap, 1))
        hsv = np.stack((hue, np.ones_like(value), value), axis=-1).astype(np.float32)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        frames.append(np.rint(rgb * 255).clip(0, 255).astype(np.uint8))
    return np.stack(frames)


class FlowVisualizationEncoder:
    """Stream RGB batches into a bounded H.264 pipe with lossy CRF encoding."""

    def __init__(self, path: Path, width: int, height: int, fps: float,
                 crf: int = VIDEO_CRF) -> None:
        """Start ffmpeg without changing the source geometry or frame rate."""
        encoding_settings(DEFAULT_FLOW_CAP, crf)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        self.path = path
        self.width = width
        self.height = height
        self.frames = 0
        self.log_path = path.with_name(f"{path.name}.ffmpeg.log")
        self.log = self.log_path.open("wb")
        try:
            self.process = subprocess.Popen(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
                 "-r", f"{fps:.12g}", "-i", "pipe:0", "-an",
                 "-c:v", VIDEO_CODEC, "-preset", VIDEO_PRESET, "-crf", str(crf),
                 "-g", str(VIDEO_GOP), "-pix_fmt", visualization_pix_fmt(width, height),
                 "-threads", str(ENCODER_THREADS), "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stderr=self.log)
        except OSError:
            self.log.close()
            self.log_path.unlink(missing_ok=True)
            raise

    def write(self, frames: np.ndarray) -> None:
        """Write uint8 RGB frames in source order."""
        if frames.dtype != np.uint8 or frames.shape[1:] != (self.height, self.width, 3):
            raise ValueError(f"Expected uint8 [B, {self.height}, {self.width}, 3]")
        self.process.stdin.write(np.ascontiguousarray(frames).tobytes())
        self.frames += len(frames)

    def close(self) -> None:
        """Finish the MP4 and propagate codec failures with diagnostics."""
        self.process.stdin.close()
        returncode = self.process.wait()
        self.log.close()
        if returncode:
            detail = self.log_path.read_text(errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (exit {returncode}) for {self.path}: {detail}")
        self.log_path.unlink(missing_ok=True)

    def abort(self) -> None:
        """Reap the encoder after a failed decode, prediction, or write."""
        if not self.process.stdin.closed:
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


def _nearest_patch_multiple(value: int, patch_size: int) -> int:
    """Round a positive dimension to the nearest patch multiple, rounding ties up."""
    lower = (value // patch_size) * patch_size
    upper = lower + patch_size
    return max(1, upper if upper - value <= value - lower else lower)


def flow_output_size(source_width: int, source_height: int) -> tuple[int, int]:
    """Return the depth-aligned grid with long side 504 and nearest 14-pixel rounding."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(f"source dimensions must be positive, got {source_width}x{source_height}")
    scale = PROCESS_RES / float(max(source_width, source_height))
    width = max(1, int(round(source_width * scale)))
    height = max(1, int(round(source_height * scale)))
    return (_nearest_patch_multiple(width, MODEL_PATCH_SIZE),
            _nearest_patch_multiple(height, MODEL_PATCH_SIZE))


def source_pixel_scales(source_width: int, source_height: int,
                        output_width: int, output_height: int) -> tuple[float, float]:
    """Return axis-specific factors converting processed displacements to source pixels."""
    if min(source_width, source_height, output_width, output_height) <= 0:
        raise ValueError("source and output dimensions must be positive")
    return source_width / float(output_width), source_height / float(output_height)


def encoding_settings(flow_cap: float, crf: int = VIDEO_CRF) -> dict[str, Any]:
    """Record the lossy color visualization and inference-grid contract."""
    if not np.isfinite(flow_cap) or flow_cap <= 0:
        raise ValueError(f"flow_cap must be finite and positive, got {flow_cap}")
    if type(crf) is not int or not 0 <= crf <= 51:
        raise ValueError("crf must be an integer between 0 and 51")
    return dict(
        format="flow_visualization", flow_cap=float(flow_cap),
        codec=VIDEO_CODEC_NAME, pix_fmt=VIDEO_PIX_FMT, lossless=False, crf=crf,
        preset=VIDEO_PRESET, gop=VIDEO_GOP, encoder_threads=ENCODER_THREADS,
        layout="RGB direction/magnitude visualization [source H, source W, 3]",
        color_mapping="HSV: hue=atan2(dy,dx) modulo 2pi; saturation=1; value=sqrt(min(magnitude/flow_cap,1)); zero=black",
        recoverable_displacements=False,
        resolution=dict(method="source_resolution", interpolation="bilinear vector field before color mapping"),
        inference_resolution=dict(method=PROCESS_RES_METHOD, max_side=PROCESS_RES,
                        patch_size=MODEL_PATCH_SIZE, interpolation="bilinear", units="source_pixels"),
    )


def probe_flow_video(path: Path) -> dict[str, Any]:
    """Return codec_name, pix_fmt, width, height, frames of the first stream."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is not available on PATH")
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-count_packets", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_read_packets",
            "-of", "default=noprint_wrappers=1", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    info = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    return dict(
        codec_name=info.get("codec_name"), pix_fmt=info.get("pix_fmt"),
        width=int(info.get("width", 0)), height=int(info.get("height", 0)),
        frames=int(info.get("nb_read_packets", 0)),
    )
