"""Native-order video decoding and bounded prefetch for production edge."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
from dap.media.input import open_capture

_FRAME_SENTINEL = object()


@dataclass(frozen=True)
class VideoMeta:
    """Source dimensions, FPS and container-reported frame count."""

    path: str
    frame_count: int
    fps: float
    width: int
    height: int


def probe_video(path: str | Path) -> VideoMeta:
    """Read video metadata without decoding or allocating a frame-index list."""
    cap = open_capture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0 or fps > 1000:
        # 少量容器会给出异常 fps；只用于时间戳，不据此改变原始帧序。
        fps = 30.0
    return VideoMeta(path=str(path), frame_count=max(frame_count, 0), fps=fps, width=width, height=height)


def iter_frames(
    path: str | Path,
    meta: VideoMeta,
    *,
    max_frames: int = 0,
    start_frame: int = 0,
) -> Iterator[tuple[int, float, "cv2.Mat"]]:
    """Decode selected source spans retaining absolute frame indices and times."""
    from dap.media.input import video_input

    prepared = video_input(path)
    ranges = [(start_frame, max_frames or None)]
    if prepared is not None:
        ranges = [(max(start_frame, start), min(max_frames or stop, stop))
                  for start, stop in prepared['spans']
                  if max(start_frame, start) < min(max_frames or stop, stop)]
    cap = open_capture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    try:
        for start, stop in ranges:
            if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise ValueError(f"Cannot seek to selected Edge start: {path}")
            frame_index = start
            while stop is None or frame_index < stop:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = frame_index / meta.fps if meta.fps > 0 else 0.0
                yield frame_index, timestamp, frame
                frame_index += 1
    finally:
        cap.release()


def prefetch_frames(
    path: str | Path,
    meta: VideoMeta,
    *,
    max_frames: int = 0,
    start_frame: int = 0,
    queue_size: int = 4,
) -> Iterator[tuple[int, float, Any]]:
    """Decode frames on a CPU thread while the GPU predicts the previous frame.

    A single model instance remains responsible for all GPU work. The bounded
    queue only overlaps video decoding with inference and prevents unbounded
    host-memory growth on long videos.
    """

    if queue_size <= 0:
        yield from iter_frames(path, meta, max_frames=max_frames, start_frame=start_frame)
        return

    frames: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
    errors: list[BaseException] = []
    stop = threading.Event()

    def offer(item: Any) -> bool:
        """Bound queue waits so closing the consumer also stops the decoder."""
        while not stop.is_set():
            try:
                frames.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def producer() -> None:
        """Decode in order until exhausted or the consumer cancels."""
        try:
            for item in iter_frames(
                path,
                meta,
                max_frames=max_frames,
                start_frame=start_frame,
            ):
                if not offer(item):
                    break
        except BaseException as exc:  # propagate decoder failures to the consumer
            errors.append(exc)
        finally:
            offer(_FRAME_SENTINEL)

    thread = threading.Thread(target=producer, name="edge-video-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            item = frames.get()
            if item is _FRAME_SENTINEL:
                if errors:
                    raise RuntimeError(f"video prefetch failed for {path}") from errors[0]
                break
            yield item
    finally:
        stop.set()
        thread.join(timeout=5.0)


@dataclass(frozen=True)
class VideoItem:
    """Local source and relative output key, excluding the file extension."""

    path: str
    rel_key: str
