#!/usr/bin/env python3
"""DA3 episode inference primitives used by the streaming depth scheduler."""
from __future__ import annotations

from _thread import LockType
from contextlib import nullcontext

import importlib
from loguru import logger
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

WINDOW_SIZE = 32
WINDOW_OVERLAP = 4
WINDOW_STRIDE = WINDOW_SIZE - WINDOW_OVERLAP

_backend: Any | None = None


def remove_empty_library_search_paths() -> None:
    """Prevent OpenCV's trailing colon from searching the remote working directory.

    Empty LD_LIBRARY_PATH entries make every child process consult the current
    directory for shared libraries, which can stall on a remote dataset mount.
    Explicit library directories retain their original order.
    """
    if "LD_LIBRARY_PATH" in os.environ:
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            directory for directory in os.environ["LD_LIBRARY_PATH"].split(":")
            if directory
        )


def load_backend() -> Any:
    """Load the validated DA3 model, quantization, and encoding backend lazily.

    `depth.backend` contains only the reusable DA3 implementation consumed by
    the production streaming queue; it is not a scheduler entry point.
    """
    global _backend
    if _backend is None:
        _backend = importlib.import_module("dap.annotations.depth.backend")
    return _backend


@dataclass(frozen=True)
class EpisodeSpan:
    episode_index: int
    start_frame: int
    stop_frame: int

    @property
    def length(self) -> int:
        return self.stop_frame - self.start_frame


def process_one_episode(
    model: Any,
    span: EpisodeSpan,
    read_frames: Callable[[int], list[Any]],
    encode_depths: Callable[[Any], None],
    output_height: int,
    output_width: int,
    source: Path,
    gpu_id: int,
    *, inference_lock: LockType | None = None,
) -> None:
    """Infer one episode and reset all DA3 overlap state at its boundary."""
    backend = load_backend()
    remaining = span.length
    decoded = 0

    def read_episode_frames(count: int) -> list[Any]:
        nonlocal remaining, decoded
        requested = min(count, remaining)
        frames = read_frames(requested)
        if len(frames) != requested:
            raise RuntimeError(
                f"video ended inside episode {span.episode_index}: "
                f"decoded={decoded}, expected={span.length} ({source})"
            )
        remaining -= len(frames)
        decoded += len(frames)
        return frames

    frames_rgb = read_episode_frames(WINDOW_SIZE)
    previous_overlap_frames: list[Any] | None = None
    previous_overlap_depths: Any | None = None
    encoded = 0
    while frames_rgb:
        with inference_lock if inference_lock is not None else nullcontext():
            prediction = model.inference(
                frames_rgb,
                process_res=backend.PROCESS_RES,
                process_res_method=backend.PROCESS_RES_METHOD,
                use_ray_pose=False,
                infer_gs=False,
                ref_view_strategy=backend.REF_VIEW_STRATEGY,
                export_dir=None,
            )
            # Fusion below mutates these arrays. A peer must never inherit a
            # backend-owned result buffer while this task still uses it.
            depths = (backend.np.array(prediction.depth, dtype=backend.np.float32, copy=True)
                      if inference_lock is not None else
                      backend.np.asarray(prediction.depth, dtype=backend.np.float32))
        if depths.shape[0] != len(frames_rgb):
            raise RuntimeError(
                f"DA3 returned {depths.shape[0]} depths for {len(frames_rgb)} frames "
                f"in episode {span.episode_index}"
            )
        if depths.shape[1:] != (output_height, output_width):
            raise RuntimeError(
                f"DA3 depth size {depths.shape[2]}x{depths.shape[1]} differs from "
                f"{output_width}x{output_height} in episode {span.episode_index}"
            )
        leading_overlap = 0
        if previous_overlap_depths is not None:
            leading_overlap = len(previous_overlap_depths)
            depths *= backend.estimate_overlap_scale(
                previous_overlap_depths, depths[:leading_overlap]
            )
            blended = backend.blend_overlap_depths(
                previous_overlap_depths, depths[:leading_overlap]
            )
            encode_depths(blended)
            encoded += len(blended)

        if remaining == 0:
            tail = depths[leading_overlap:]
            encode_depths(tail)
            encoded += len(tail)
            break

        middle = depths[leading_overlap:-WINDOW_OVERLAP]
        encode_depths(middle)
        encoded += len(middle)
        previous_overlap_frames = frames_rgb[-WINDOW_OVERLAP:]
        previous_overlap_depths = backend.np.ascontiguousarray(
            depths[-WINDOW_OVERLAP:]
        )
        frames_rgb = previous_overlap_frames + read_episode_frames(WINDOW_STRIDE)

    if remaining != 0 or decoded != span.length or encoded != span.length:
        raise RuntimeError(
            f"episode {span.episode_index} accounting mismatch: "
            f"decoded={decoded}, encoded={encoded}, expected={span.length}"
        )
    logger.info("GPU={} episode={} frames={} range=[{},{}) complete",
                gpu_id, span.episode_index, span.length, span.start_frame, span.stop_frame)
