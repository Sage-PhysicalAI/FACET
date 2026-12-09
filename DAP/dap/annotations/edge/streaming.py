"""Bounded overlap of edge input preparation, GPU work and CPU consumption."""

from __future__ import annotations

from _thread import LockType

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import queue
import threading
from typing import Any, Iterator

import numpy as np


@dataclass
class PreparedFrameBatch:
    """Keep ordered source frames alive while SAM's compact input is prepared."""

    frames: list[Any]
    prepared: Any


@dataclass
class PredictedFrameBatch:
    """One ordered CPU result and its compute-stream time for operational logs."""

    frames: list[Any]
    edges: np.ndarray
    prediction_seconds: float


def _prepare_next(batches: Iterator[list[Any]], backend: Any, cpu_only: bool = False) -> PreparedFrameBatch | None:
    """Prepare at most one lookahead batch; model state stays on the main thread."""
    frames = next(batches, None)
    if frames is None:
        return None
    images = [item[2] for item in frames]
    prepared = backend.prepare_cpu_batch(images) if cpu_only else backend.prepare_batch(images)
    return PreparedFrameBatch(frames, prepared)


def overlapped_predictions(
    batches: Iterator[list[Any]], backend: Any, *, inference_lock: LockType | None = None,
) -> Iterator[PredictedFrameBatch]:
    """Keep one CPU preparation and at most two GPU batches in flight.

    The next GPU batch is submitted before consuming the previous CPU result.
    Transfer-slot events prevent input reuse, and each pending result owns its
    pinned output rather than reusing storage retained by the writer thread.
    Closing the iterator cancels lookahead and drains device work.
    """
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-sam-prepare")
    future = pool.submit(_prepare_next, batches, backend, inference_lock is not None)
    previous: tuple[PreparedFrameBatch, Any] | None = None

    def finish(entry: tuple[PreparedFrameBatch, Any]) -> PredictedFrameBatch:
        """Materialize the oldest result only after its successor is queued."""
        prepared, pending = entry
        edges = pending.result()
        return PredictedFrameBatch(
            prepared.frames, edges, pending.prediction_seconds,
        )

    try:
        while True:
            current = future.result()
            if current is None:
                break
            future = pool.submit(_prepare_next, batches, backend, inference_lock is not None)
            if inference_lock is not None:
                # Slots and model-side cached features are shared. Releasing
                # after enqueue would allow a peer to reuse unfinished buffers.
                with inference_lock:
                    try:
                        pending = backend.enqueue_prepared(backend.transfer_batch(*current.prepared))
                        prediction = finish((current, pending))
                    except BaseException:
                        backend.synchronize()
                        raise
                yield prediction
                continue
            pending = backend.enqueue_prepared(current.prepared)
            if previous is not None:
                yield finish(previous)
            previous = (current, pending)
        if previous is not None:
            yield finish(previous)
    finally:
        future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        if inference_lock is None:
            backend.synchronize()


class AsyncEdgeWriter:
    """Write edge frames on a bounded background writer thread.

    The queue preserves frame order. The producer only waits when the writer
    falls behind, which lets GPU inference and CPU encoding work overlap.
    """

    def __init__(self, writer: Any, *, queue_size: int = 4) -> None:
        """Start a bounded writer thread and own its error propagation."""
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        self.writer = writer
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._sentinel = object()
        self._errors: list[BaseException] = []
        self._thread = threading.Thread(
            target=self._run,
            name="edge-output-writer",
            daemon=True,
        )
        self._thread.start()

    def write(self, edge: np.ndarray) -> None:
        """Enqueue one immutable view of a binary edge frame."""

        while True:
            if self._errors:
                raise RuntimeError("edge output writer failed") from self._errors[0]
            try:
                self._queue.put(edge, timeout=0.1)
                break
            except queue.Full:
                continue

    def _run(self) -> None:
        """Consume frames in order and forward write failures to the caller."""
        while True:
            edge = self._queue.get()
            if edge is self._sentinel:
                return
            try:
                self.writer.write(edge)
            except BaseException as exc:  # propagate the original failure at close
                self._errors.append(exc)
                return

    def close(self) -> None:
        """Drain queued frames, finalize the wrapped writer, and re-raise errors."""

        while self._thread.is_alive():
            try:
                self._queue.put(self._sentinel, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join()
        if self._errors:
            try:
                self.writer.close()
            finally:
                raise RuntimeError("edge output writer failed") from self._errors[0]
        self.writer.close()
