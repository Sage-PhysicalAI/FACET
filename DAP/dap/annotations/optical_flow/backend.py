"""Persistent FreeFlow inference with bounded frame batches and atomic output."""
from __future__ import annotations

from _thread import LockType
from contextlib import nullcontext

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import cv2
from dap.media.input import open_capture
import numpy as np
from loguru import logger

from dap.annotations.optical_flow.jobs import ShardJob

from dap.annotations.optical_flow.encoding import (
    DEFAULT_FLOW_CAP, VIDEO_CODEC_NAME, VIDEO_CRF, FlowVisualizationEncoder,
    flow_output_size, source_pixel_scales, probe_flow_video, visualize_flow, visualization_pix_fmt,
)


class FreeFlowBackend:
    """Resident FreeFlow predictor with runtime-only Torch imports."""

    def __init__(self, model: str, device: str) -> None:
        """Load the pinned model inside the assigned runtime device mask."""
        import torch
        from freeflow import FreeFlow

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; the optical_flow node requires a GPU-visible worker")
        self.model = FreeFlow.from_pretrained(model).eval().to(self.device)

    def predict(self, sequence: list[np.ndarray]) -> np.ndarray:
        """Predict forward vectors in inference-grid pixels for adjacent frames."""
        return self.predict_prepared(self.prepare_batch(sequence))

    def prepare_batch(self, sequence: list[np.ndarray]) -> np.ndarray:
        """Build adjacent RGB pairs in independent CPU memory."""
        return np.stack([np.stack([a[..., ::-1], b[..., ::-1]])
                         for a, b in zip(sequence, sequence[1:])])

    def predict_prepared(self, images: np.ndarray) -> np.ndarray:
        """Complete H2D, bf16 inference and CPU materialization within model ownership."""
        torch = self.torch
        batch = torch.from_numpy(images.copy()).permute(0, 1, 4, 2, 3).to(self.device)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16):
            flow = self.model(batch).float().permute(0, 2, 3, 1)
        return flow.cpu().numpy()


def process_shard(shard: ShardJob, backend: FreeFlowBackend, batch_size: int,
                  flow_cap: float = DEFAULT_FLOW_CAP, crf: int = VIDEO_CRF,
                  *, inference_lock: LockType | None = None) -> Path:
    """Encode one source video shard into one frame-aligned flow video.

    Selected intervals are decoded in source order and compacted. Full-file
    work still verifies complete contiguous coverage. Every episode starts with a zero-flow
    sentinel; frame i then holds the flow from source frame i-1 to i. Flow is
    inferred on the depth-aligned grid, converted to source-pixel displacements,
    interpolated to source dimensions and rendered as RGB direction/magnitude
    colors in a lossy H.264 video. Zero motion is black.

    Args:
        shard: Ordered episode intervals and source video geometry.
        backend: Resident predictor returning inference-grid pixel vectors.
        batch_size: Maximum adjacent frame pairs per prediction.
        flow_cap: Source-pixel magnitude mapped to maximum brightness.
        crf: H.264 quality, from 0 through 51.

    Returns:
        Validated MP4 at the shard's native video-relative output path.

    Raises:
        FileExistsError: A published output already exists.
        ValueError: Source geometry, FPS, or model output is invalid.
        RuntimeError: Decoding, encoding, or output validation fails.
    """
    output_width, output_height = flow_output_size(shard.width, shard.height)
    pixel_scales = np.asarray(source_pixel_scales(
        shard.width, shard.height, output_width, output_height), dtype=np.float32)
    output = shard.output / shard.video_relative
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.name}.{uuid4().hex}.tmp.mp4")
    capture = open_capture(str(shard.video))
    encoder = None
    started = time.monotonic()
    timings = dict(decode=0.0, predict=0.0, visualize=0.0, encode_wait=0.0)
    processed = 0
    source_cursor = 0
    last_report = started
    sentinel = np.zeros((1, shard.height, shard.width, 3), dtype=np.uint8)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {shard.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or abs(fps - shard.fps) > 1e-3:
            raise ValueError(f"Video fps {fps} differs from dataset fps {shard.fps}")

        def read_frame(episode: int) -> np.ndarray:
            """Validate source geometry and resize the next frame onto the depth grid."""
            nonlocal source_cursor
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended inside episode {episode}: {shard.video}")
            if frame.shape != (shard.height, shard.width, 3):
                raise ValueError("Decoded video dimensions differ from metadata")
            source_cursor += 1
            return cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_LINEAR)

        encoder = FlowVisualizationEncoder(partial, shard.width, shard.height, shard.fps, crf)
        # One pending batch bounds memory and overlaps the blocking pipe with inference.
        # The executor joins before abort/close, including on decoding/model failures.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="flow-encode") as pool:
            pending: Future[None] | None = None

            def wait_encoder() -> None:
                """Propagate encoder failures and measure producer backpressure."""
                before = time.monotonic()
                if pending is not None:
                    pending.result()
                timings["encode_wait"] += time.monotonic() - before

            for job in shard.episodes:
                before = time.monotonic()
                if source_cursor != job.start_frame:
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, job.start_frame):
                        raise RuntimeError(f"Cannot seek to episode {job.episode}: {shard.video}")
                    source_cursor = job.start_frame
                previous = read_frame(job.episode)
                timings["decode"] += time.monotonic() - before
                wait_encoder()
                pending = pool.submit(encoder.write, sentinel)
                processed += 1
                pairs = job.length - 1
                count = 0
                while count < pairs:
                    before = time.monotonic()
                    frames = [read_frame(job.episode)
                              for _ in range(min(batch_size, pairs - count))]
                    timings["decode"] += time.monotonic() - before
                    prepared = backend.prepare_batch([previous, *frames]) if inference_lock is not None else None
                    with inference_lock if inference_lock is not None else nullcontext():
                        before = time.monotonic()
                        flow = (backend.predict([previous, *frames]) if inference_lock is None
                                else backend.predict_prepared(prepared))
                        timings["predict"] += time.monotonic() - before
                    before = time.monotonic()
                    if flow.shape != (len(frames), output_height, output_width, 2):
                        raise ValueError("Invalid optical flow")
                    colors = visualize_flow(flow * pixel_scales, shard.width, shard.height, flow_cap)
                    timings["visualize"] += time.monotonic() - before
                    wait_encoder()
                    pending = pool.submit(encoder.write, colors)
                    count += len(frames)
                    processed += len(frames)
                    previous = frames[-1]
                    now = time.monotonic()
                    if now - last_report >= 10:
                        logger.info("flow progress video={} episode={} processed={}/{} "
                                    "encoded={} elapsed={:.1f}s fps={:.2f} timings={}",
                                    shard.video_relative, job.episode, processed,
                                    shard.total_frames, encoder.frames, now - started,
                                    processed / (now - started), timings)
                        last_report = now
            wait_encoder()
        if not shard.is_partial and capture.read()[0]:
            raise RuntimeError(
                f"video has more frames than the shard's episodes: {shard.video}")
        before = time.monotonic()
        encoder.close()
        timings["encode_wait"] += time.monotonic() - before
        encoder = None
        probe = probe_flow_video(partial)
        if (probe["codec_name"] != VIDEO_CODEC_NAME
                or probe["pix_fmt"] != visualization_pix_fmt(shard.width, shard.height)
                or (probe["width"], probe["height"]) != (shard.width, shard.height)
                or probe["frames"] != shard.total_frames):
            raise RuntimeError(f"encoded flow video failed validation: {probe}")
        os.link(partial, output)
        logger.info("flow done video={} frames={} elapsed={:.1f}s bytes={} timings={}",
                    shard.video_relative, processed, time.monotonic() - started,
                    output.stat().st_size, timings)
        return output
    finally:
        capture.release()
        if encoder is not None:
            encoder.abort()
        partial.unlink(missing_ok=True)
