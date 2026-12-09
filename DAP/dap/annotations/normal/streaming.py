"""Bounded, ordered CPU decode/write overlap for a single normal GPU worker."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from types import TracebackType
from typing import Callable, Generic, Iterable, Iterator, TypeVar

Item = TypeVar("Item")


@contextmanager
def prefetched(source: Iterable[Item], depth: int) -> Iterator[Iterator[Item]]:
    """Read up to ``depth`` batches ahead without reordering or leaking workers.

    Zero means truly synchronous iteration. Depth counts batches, not frames.
    Producer exceptions propagate to the consumer; early exit cancels queued
    reads and closes a generator only after its active read has finished.
    """
    if depth < 0:
        raise ValueError("prefetch depth must be non-negative")
    iterator = iter(source)
    executor = ThreadPoolExecutor(max_workers=1) if depth else None
    pending: deque[Future[Item]] = deque()

    def consume() -> Iterator[Item]:
        """Maintain a bounded look-ahead window on the single producer."""
        assert executor is not None
        for _ in range(depth):
            pending.append(executor.submit(next, iterator))
        while pending:
            try:
                value = pending.popleft().result()
            except StopIteration:
                return
            pending.append(executor.submit(next, iterator))
            yield value

    try:
        yield consume() if depth else iterator
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


class OrderedWriter(Generic[Item]):
    """Bound outstanding writes; surface worker failures and preserve batch order."""

    def __init__(self, write: Callable[[Item], None], depth: int) -> None:
        """Create one CPU writer, or keep writes synchronous at depth zero."""
        if depth < 0:
            raise ValueError("writer depth must be non-negative")
        self.write = write
        self.depth = depth
        self.executor = ThreadPoolExecutor(max_workers=1) if depth else None
        self.pending: deque[Future[None]] = deque()

    def submit(self, item: Item) -> None:
        """Apply backpressure instead of retaining an unbounded video in RAM."""
        if self.executor is None:
            self.write(item)
            return
        while self.pending and (
            self.pending[0].done() or len(self.pending) >= self.depth
        ):
            self.pending.popleft().result()
        self.pending.append(self.executor.submit(self.write, item))

    def finish(self) -> None:
        """Flush every accepted batch and stop the worker, even on write errors."""
        try:
            while self.pending:
                self.pending.popleft().result()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> OrderedWriter[Item]:
        """Return the bounded writer for deterministic cleanup."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Flush pending writes before the encoder is closed by its owner."""
        self.finish()
