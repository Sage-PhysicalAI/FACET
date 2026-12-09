"""Parent-owned episode progress reporting for shard execution."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TextIO

from ..utils.names import has_portable_name_chars
from ..utils.validation import (
    is_finite_number,
    is_strict_int,
    is_strict_int_at_least,
    require,
    require_strict_int_at_least,
)

MODES = ("auto", "bar", "log", "off")
STATUSES = ("kept", "filtered", "failed")
DEFAULT_INTERVAL = 60.0


def _require_progress_mode(mode: str) -> None:
    """Single authority for the mode check the preflight and factory share."""

    require(
        mode in MODES,
        f"progress mode must be one of {'|'.join(MODES)}, got {mode!r}",
    )


def _require_progress_interval(interval: float) -> None:
    """Reject an infinite, NaN or non-positive heartbeat interval."""
    require(
        is_finite_number(interval) and interval > 0,
        f"progress interval must be a finite number > 0, got {interval!r}",
    )


def validate_progress_options(mode: str, interval: float) -> None:
    """Validate progress options strictly, before any work begins.

    Applied before any work begins so that a bad value fails once, up front,
    instead of killing the heartbeat of every dataset in a batch run.
    """

    _require_progress_mode(mode)
    _require_progress_interval(interval)


@dataclass(frozen=True)
class EpisodeProgress:
    status: str

    def __post_init__(self) -> None:
        require(
            self.status in STATUSES,
            f"unknown episode progress status {self.status!r}",
        )


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    whole = max(0, int(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _normalize_context(
    context: Mapping[str, int] | None,
) -> tuple[tuple[str, int], ...]:
    if context is None:
        return ()
    normalized = []
    for key, value in context.items():
        if not has_portable_name_chars(key):
            raise ValueError(f"invalid progress context key: {key!r}")
        if not is_strict_int(value):
            raise ValueError(f"progress context {key} must be an integer")
        normalized.append((key, value))
    return tuple(sorted(normalized))


class _BaseProgress:
    kind = "base"

    def __init__(
        self,
        total: int,
        shard_index: int,
        num_shards: int,
        stream: TextIO,
        context: Mapping[str, int] | None = None,
    ) -> None:
        require_strict_int_at_least(total, "progress total", 0)
        require_strict_int_at_least(num_shards, "progress num_shards", 1)
        require(
            is_strict_int_at_least(shard_index, 0) and shard_index < num_shards,
            f"progress shard_index {shard_index!r} out of range "
            f"for num_shards={num_shards}",
        )
        self.total = total
        self.shard_index = shard_index
        self.num_shards = num_shards
        self.stream = stream
        self.context = _normalize_context(context)
        # The context is fixed at construction, so the rendered suffix is built
        # once here instead of on every emit. It is appended, never inserted:
        # operators and log shippers anchor on the "dfp progress state=" prefix,
        # which the parallel collection runs that supply a context still match.
        self._context_suffix = "".join(f" {key}={value}" for key, value in self.context)
        self.counts = {status: 0 for status in STATUSES}
        self._terminal = False
        self._lock = threading.Lock()

    @property
    def completed(self) -> int:
        return sum(self.counts.values())

    @property
    def sink(self):
        """Per-episode event callback for executors; None disables reporting."""
        return self.update

    def _record(self, event: EpisodeProgress) -> bool:
        if not isinstance(event, EpisodeProgress):
            raise TypeError(
                f"progress update must be EpisodeProgress, got {type(event).__name__}"
            )
        with self._lock:
            if self._terminal:
                return False
            self.counts[event.status] += 1
            return True

    def start(self) -> None:
        return None

    def update(self, event: EpisodeProgress) -> None:
        self._record(event)

    def _enter_terminal(self) -> bool:
        with self._lock:
            if self._terminal:
                return False
            self._terminal = True
            return True

    def _teardown(self, failed: bool) -> None:
        return None

    def finish(self) -> None:
        if self._enter_terminal():
            self._teardown(False)

    def fail(self) -> None:
        if self._enter_terminal():
            self._teardown(True)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish()
        else:
            try:
                self.fail()
            except BaseException:
                # Progress teardown must not replace the in-flight error.
                pass
        return False


class NoOpProgress(_BaseProgress):
    kind = "off"
    sink = None


class LogProgress(_BaseProgress):
    kind = "log"

    def __init__(
        self,
        total: int,
        shard_index: int,
        num_shards: int,
        stream: TextIO,
        clock=time.monotonic,
        interval: float = DEFAULT_INTERVAL,
        background_heartbeat: bool = True,
        context: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(total, shard_index, num_shards, stream, context)
        _require_progress_interval(interval)
        self.interval = float(interval)
        self.background_heartbeat = bool(background_heartbeat)
        self.clock = clock
        self.started_at: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.started_at = self.clock()
        self._emit("start", now=self.started_at)
        if self.background_heartbeat:
            self._thread = threading.Thread(
                target=self._heartbeat,
                name="dfp-progress",
                daemon=True,
            )
            self._thread.start()

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval):
            self._emit("running")

    def _emit(self, state: str, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        with self._lock:
            completed = self.completed
            started_at = now if self.started_at is None else self.started_at
            elapsed = max(0.0, now - started_at)
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = max(0, self.total - completed)
            eta = remaining / rate if rate > 0 else None
            percent = 100.0 if self.total == 0 else 100.0 * completed / self.total
            counts = " ".join(f"{s}={self.counts[s]}" for s in STATUSES)
            line = (
                "dfp progress "
                f"state={state} "
                f"shard={self.shard_index + 1}/{self.num_shards} "
                f"episodes={completed}/{self.total} "
                f"percent={percent:.1f} "
                f"rate={rate:.2f}ep/s "
                f"elapsed={_duration(elapsed)} "
                f"eta={_duration(eta)} "
                f"{counts}{self._context_suffix}"
            )
        # Progress output must never break a shard. A closed/broken stderr pipe
        # raises OSError (BrokenPipeError) here, and a closed stream raises
        # ValueError; swallow both so an already-committed shard is not reported
        # as failed and the daemon heartbeat thread is not killed mid-run.
        try:
            print(line, file=self.stream, flush=True)
        except (OSError, ValueError):
            pass

    def _teardown(self, failed: bool) -> None:
        self._stop.set()
        if self._thread is not None:
            # Bound the join: the daemon heartbeat thread may be wedged writing
            # to a stalled stderr pipe. Teardown must not block the shard forever
            # after its results are already on disk, so give up on the thread and
            # skip the terminal line (which would wedge on the same pipe) instead
            # of joining unconditionally.
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                return
        self._emit("failed" if failed else "complete")


class BarProgress(_BaseProgress):
    kind = "bar"

    # tqdm repaints at most every ``mininterval`` (0.1s), so formatting the
    # postfix on every episode is wasted work at high episode rates; refresh it
    # on the same order of cadence and once more with the final counts.
    _POSTFIX_INTERVAL = 0.5

    def __init__(
        self,
        total: int,
        shard_index: int,
        num_shards: int,
        stream: TextIO,
        context: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(total, shard_index, num_shards, stream, context)
        self._bar = None
        self._postfix_at = float("-inf")

    def start(self) -> None:
        from tqdm import tqdm

        self._bar = tqdm(
            total=self.total,
            desc=f"dfp shard {self.shard_index + 1}/{self.num_shards}",
            unit="ep",
            dynamic_ncols=True,
            file=self.stream,
        )

    def update(self, event: EpisodeProgress) -> None:
        if not self._record(event):
            return
        now = time.monotonic()
        if now - self._postfix_at >= self._POSTFIX_INTERVAL:
            self._postfix_at = now
            self._bar.set_postfix(self.counts, refresh=False)
        self._bar.update(1)

    def _teardown(self, failed: bool) -> None:
        counts = {**self.counts, "state": "failed"} if failed else self.counts
        self._bar.set_postfix(counts)
        self._bar.close()


def make_progress(
    mode: str,
    total: int,
    shard_index: int,
    num_shards: int,
    *,
    stream: TextIO | None = None,
    interval: float = DEFAULT_INTERVAL,
    context: Mapping[str, int] | None = None,
):
    _require_progress_mode(mode)
    _require_progress_interval(interval)
    stream = sys.stderr if stream is None else stream
    if stream is None:
        # No usable output stream (e.g. a detached process whose sys.stderr is
        # None): progress cannot be displayed, so report nothing rather than
        # crashing on stream.isatty()/writes before any work is done.
        return NoOpProgress(total, shard_index, num_shards, stream, context)
    if mode == "auto":
        selected = "bar" if stream.isatty() else "log"
    else:
        selected = mode
    if selected == "bar":
        return BarProgress(total, shard_index, num_shards, stream, context)
    if selected == "log":
        return LogProgress(
            total, shard_index, num_shards, stream, interval=interval, context=context
        )
    return NoOpProgress(total, shard_index, num_shards, stream, context)
