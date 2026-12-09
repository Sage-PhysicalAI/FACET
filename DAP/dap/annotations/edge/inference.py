"""Single-video edge inference; Ray exclusively owns GPU allocation and task retries."""
from __future__ import annotations

from _thread import LockType

from types import SimpleNamespace
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any, TypeVar

from loguru import logger

from dap.annotations.edge.edge_backends import SaugeMatchedBackend
from dap.annotations.edge.video import atomic_video_writer
from dap.annotations.edge.frame_source import iter_frames, prefetch_frames, probe_video
from dap.annotations.edge.frame_source import VideoItem
from dap.annotations.edge.streaming import overlapped_predictions

ITEM = "edge"
BatchItem = TypeVar("BatchItem")


def _iter_frame_batches(
    frames: Iterable[BatchItem], batch_size: int,
) -> Iterator[list[BatchItem]]:
    """Group items in source order, preserving the final incomplete batch."""
    batch: list[BatchItem] = []
    for item in frames:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _backend_options(args: SimpleNamespace) -> dict[str, Any]:
    """Build the fixed model configuration with operational checkpoint overrides."""
    return {
        "sauge_root": args.sauge_root,
        "sam_ckpt": args.sam_ckpt,
        "sauge_ckpt": args.sauge_ckpt,
        "matched_ckpt": args.matched_ckpt,
        "device": "cuda:0",
        "sam_type": "vit_b",
        "threshold": args.threshold,
        "blur_kernel": args.blur_kernel,
        "points_per_side": args.points_per_side,
        "points_per_batch": args.points_per_batch,
        "tf32": args.tf32,
    }


def _annotate_video(
    item: VideoItem,
    args: SimpleNamespace,
    backend: SaugeMatchedBackend,
    output_root: Path,
    frame_ranges: list[tuple[int, int]] | None = None,
    inference_lock: LockType | None = None,
) -> dict[str, Any]:
    """Stream selected ranges or a complete video into a validated feature file."""
    meta = probe_video(item.path)
    if frame_ranges is not None:
        previous_stop = 0
        for start, stop in frame_ranges:
            if start < previous_stop or stop <= start or stop > meta.frame_count:
                raise ValueError("Edge selection has invalid or out-of-bounds frame ranges")
            previous_stop = stop
        if not frame_ranges:
            raise ValueError("Edge selection must contain frame ranges")
    expected_frames = sum(stop - start for start, stop in frame_ranges) if frame_ranges is not None else meta.frame_count
    relative = Path(item.rel_key)
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        raise ValueError(f"Invalid input-relative video key: {item.rel_key}")
    output_path = output_root / ITEM / f"{item.rel_key}.mp4"
    frame_arguments = {
        "max_frames": frame_ranges[-1][1] if frame_ranges is not None else 0,
        "start_frame": frame_ranges[0][0] if frame_ranges is not None else 0,
    }
    frames = (
        prefetch_frames(item.path, meta, queue_size=args.prefetch_frames, **frame_arguments)
        if args.prefetch_frames else iter_frames(item.path, meta, **frame_arguments)
    )
    source_frames = frames
    if frame_ranges is not None:
        def selected_frames() -> Iterator[tuple[int, float, Any]]:
            """Skip unselected decoded frames without changing source indices."""
            position = 0
            with closing(source_frames):
                for frame in source_frames:
                    while position < len(frame_ranges) and frame[0] >= frame_ranges[position][1]:
                        position += 1
                    if position == len(frame_ranges):
                        return
                    if frame[0] >= frame_ranges[position][0]:
                        yield frame

        frames = selected_frames()
    processed = 0
    prediction_seconds = 0.0
    started = time.perf_counter()
    last_progress = started
    with closing(frames), atomic_video_writer(
        output_path, width=meta.width, height=meta.height,
        fps=meta.fps, expected_frames=expected_frames, crf=args.crf,
        encoder_threads=args.encoder_threads, queue_size=args.writer_queue_size,
    ) as writer:
        batches = _iter_frame_batches(frames, args.batch_size)
        with closing(overlapped_predictions(iter(batches), backend, inference_lock=inference_lock)) as predictions:
            for prediction in predictions:
                edges = prediction.edges
                if len(edges) != len(prediction.frames):
                    raise RuntimeError(f"edge batch frame count mismatch: {len(edges)}")
                prediction_seconds += prediction.prediction_seconds
                for edge in edges:
                    writer.write(edge)
                    processed += 1
                now = time.perf_counter()
                if now - last_progress >= 10:
                    logger.info(
                        "edge progress video={} frames={}/{} elapsed={:.1f}s",
                        item.rel_key, processed, expected_frames or "unknown", now - started,
                    )
                    last_progress = now
        if processed == 0 or (expected_frames and processed != expected_frames):
            raise RuntimeError(
                f"incomplete video: expected {expected_frames or 'nonzero'} frames, got {processed}"
            )
    processing_seconds = time.perf_counter() - started
    output_bytes = output_path.stat().st_size
    logger.info(
        "edge done video={} frames={} predict={:.3f}s elapsed={:.3f}s bytes={} output={}",
        item.rel_key, processed, prediction_seconds, processing_seconds, output_bytes, output_path,
    )
    return {
        "status": "ok", "rel_key": item.rel_key, "output": str(output_path),
        "frames": processed, "prediction_seconds": prediction_seconds,
        "processing_seconds": processing_seconds, "output_bytes": output_bytes,
        "source_frames": meta.frame_count,
        "video_info": {"width": meta.width, "height": meta.height, "frames": processed,
                       "fps": meta.fps, "codec_name": "hevc", "pix_fmt": "yuv420p"},
    }
