"""Serial and process-pool execution infrastructure."""

from __future__ import annotations

import multiprocessing
import pickle
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any

from ..utils.validation import is_integral

_WORKER_FN: Any = None


def _initialize_callable(fn) -> None:
    initialize = getattr(fn, "initialize", None)
    if initialize is not None:
        initialize()


def _set_progress_sink(fn, sink) -> None:
    setter = getattr(fn, "set_progress_sink", None)
    if setter is not None:
        setter(sink)


def _initialize_worker(fn, progress_queue) -> None:
    global _WORKER_FN
    if progress_queue is not None:
        _set_progress_sink(fn, progress_queue.put)
    _initialize_callable(fn)
    _WORKER_FN = fn


def _call_worker(item):
    if _WORKER_FN is None:  # pragma: no cover - defensive process bootstrap guard
        raise RuntimeError("pool worker callable was not initialized")
    return _WORKER_FN(item)


class SerialExecutor:
    def __init__(self) -> None:
        self._initialized_fn = None

    def validate(self, fn, items) -> None:
        if self._initialized_fn is not fn:
            _initialize_callable(fn)
            self._initialized_fn = fn

    def map(self, fn, items, progress_callback=None) -> list:
        # Domain errors are already represented by fn; infrastructure errors
        # must propagate and abort the shard.
        if self._initialized_fn is not fn:
            _initialize_callable(fn)
            self._initialized_fn = fn
        _set_progress_sink(fn, progress_callback)
        try:
            return [fn(item) for item in items]
        finally:
            _set_progress_sink(fn, None)


class PoolExecutor:
    def __init__(self, workers: int, max_in_flight: int | None = None) -> None:
        if not is_integral(workers):
            raise ValueError(f"pool workers must be an integer >= 1, got {workers!r}")
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError(f"pool workers must be >= 1, got {workers!r}")
        if max_in_flight is not None and not is_integral(max_in_flight):
            raise ValueError(
                f"max_in_flight must be an integer >= 1, got {max_in_flight!r}"
            )
        self.max_in_flight = (
            self.workers * 2 if max_in_flight is None else int(max_in_flight)
        )
        if self.max_in_flight < 1:
            raise ValueError(f"max_in_flight must be >= 1, got {max_in_flight!r}")

    def validate(self, fn, items) -> None:
        pickle.dumps(fn, protocol=pickle.HIGHEST_PROTOCOL)
        for item in items:
            pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)

    def map(self, fn, items, progress_callback=None) -> list:
        # Fail before creating workers (and before run_manifest publication in
        # run_shard) for callables that cannot cross the process boundary.
        pickle.dumps(fn, protocol=pickle.HIGHEST_PROTOCOL)
        indexed_items = iter(enumerate(items))
        try:
            first = next(indexed_items)
        except StopIteration:
            return []

        results: dict[int, Any] = {}
        pending = {}
        submitted = 0
        with _ProgressRelay(progress_callback) as relay:
            with ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_initialize_worker,
                initargs=(fn, relay.queue),
            ) as pool:
                index, item = first
                pending[pool.submit(_call_worker, item)] = index
                submitted += 1
                while len(pending) < self.max_in_flight:
                    try:
                        index, item = next(indexed_items)
                    except StopIteration:
                        break
                    pending[pool.submit(_call_worker, item)] = index
                    submitted += 1

                while pending:
                    done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        results[index] = future.result()
                        try:
                            next_index, next_item = next(indexed_items)
                        except StopIteration:
                            continue
                        pending[pool.submit(_call_worker, next_item)] = next_index
                        submitted += 1
        return [results[index] for index in range(submitted)]


class _ProgressRelay:
    """Own the queue and drainer thread relaying worker progress events.

    ``queue`` is None when no callback is given, so callers pass it straight to
    worker initargs and workers skip reporting entirely. Exit must run only
    after pool shutdown has joined worker processes and flushed their queue
    feeder threads, so every worker event is queued before the sentinel and the
    drainer delivers them all before exiting.
    """

    def __init__(self, callback) -> None:
        self._callback = callback
        self.queue = None
        self._drainer = None

    def __enter__(self):
        if self._callback is not None:
            self.queue = multiprocessing.Queue()
            self._drainer = threading.Thread(
                target=_drain_progress,
                args=(self.queue, self._callback),
                name="dfp-progress-drain",
                daemon=True,
            )
            self._drainer.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.queue is not None:
            self.queue.put(None)
            self._drainer.join()
            self.queue.close()
            self.queue.join_thread()
        return False


def _drain_progress(progress_queue, callback) -> None:
    while True:
        event = progress_queue.get()
        if event is None:
            return
        # The drain loop must keep consuming the queue even if the callback
        # fails (e.g. a broken stderr pipe raising from a progress write). If it
        # died here, workers would block on a full queue during pool shutdown
        # and hang the shard, so a failed update is swallowed, not propagated.
        try:
            callback(event)
        except Exception:
            pass


def make_executor(kind: str, workers: int):
    if kind == "serial":
        return SerialExecutor()
    if kind == "pool":
        return PoolExecutor(workers)
    raise ValueError(f"unknown executor kind {kind!r} (serial|pool)")
