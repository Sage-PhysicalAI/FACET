"""Dataset-level collection scheduling primitives."""

from __future__ import annotations

import functools
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import wait as wait_for_connections
from pathlib import Path
from typing import Any

from ..security import redact_error

# SIGTERM-to-SIGKILL budget for one supervisor process group. A worker blocked
# in an uninterruptible object-store read needs more than a moment to reap.
_TERMINATION_GRACE_SECONDS = 5.0
# How long a supervisor may take to exit once it is known to be finished. The
# wait is bounded so one wedged supervisor cannot stall the whole schedule.
_SUPERVISOR_EXIT_TIMEOUT_SECONDS = 60.0
_SUPPORTS_EXCEPTION_NOTES = hasattr(BaseException, "add_note")


def _annotate_error(error: BaseException, note: str) -> None:
    """Attach a cleanup note to an in-flight error on every supported Python.

    ``BaseException.add_note`` is 3.11+, but this project supports 3.10, where
    calling it would raise ``AttributeError`` from inside the cleanup handler
    and discard both the note and the original error.
    """

    if _SUPPORTS_EXCEPTION_NOTES:
        error.add_note(note)
        return
    try:
        error.__notes__ = [*getattr(error, "__notes__", []), note]
    except AttributeError:
        pass
    # 3.10 tracebacks do not render ``__notes__``, so the note would otherwise
    # never reach the operator.
    print(note, file=sys.stderr, flush=True)


def _with_cleanup_note(message: str, cleanup_error: str | None) -> str:
    if cleanup_error is None:
        return message
    return f"{message}; cleanup failed: {cleanup_error}"


def _with_wedge_note(published_error: str | None, wedge_message: str) -> str:
    if not published_error:
        return wedge_message
    return f"{published_error}; {wedge_message}"


@dataclass(frozen=True)
class SupervisorSpec:
    """Serializable inputs for one dataset supervisor process."""

    entry: dict
    config: str
    output: str
    workers: int
    progress: str
    progress_interval: float
    force: bool = False


@dataclass(frozen=True)
class SupervisorResult:
    """Serializable outcome published by one dataset supervisor."""

    index: int
    succeeded: bool
    error: str | None = None


@dataclass(eq=False)
class _SupervisorHandle:
    """Parent-owned resources for one spawned dataset supervisor."""

    index: int
    process: Any
    receive_connection: Any
    closed: bool = False
    send_connection: Any | None = None

    @property
    def sentinel(self) -> Any:
        # Only read while the handle is active; a released handle's process is
        # closed and no longer exposes its sentinel.
        return self.process.sentinel


def order_parallel_entries(entries: list[dict]) -> list[dict]:
    """Return entries in deterministic largest-first scheduling order."""

    return sorted(entries, key=lambda entry: (-entry["total_frames"], entry["index"]))


def _is_result_for(handle: _SupervisorHandle, result: Any) -> bool:
    return isinstance(result, SupervisorResult) and result.index == handle.index


def _supervisor_main(send_connection: Any, spec: SupervisorSpec, work: Any) -> None:
    """Run one dataset in a new process group and publish its outcome."""

    try:
        os.setsid()
        try:
            work(spec)
        except Exception as error:
            result = SupervisorResult(
                index=spec.entry["index"],
                succeeded=False,
                error=redact_error(str(error)),
            )
        else:
            result = SupervisorResult(index=spec.entry["index"], succeeded=True)
        send_connection.send(result)
    finally:
        send_connection.close()


def _raise_system_exit_on_sigterm(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


@contextmanager
def _scoped_sigterm_handler():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous_handler = signal.getsignal(signal.SIGTERM)
    if previous_handler is None:
        # ``getsignal`` reports None when the current disposition was installed
        # outside Python. That handler is already unreachable once ours is
        # installed, and ``signal.signal(SIGTERM, None)`` raises TypeError, so
        # the default disposition is the only restorable approximation.
        previous_handler = signal.SIG_DFL
    try:
        signal.signal(signal.SIGTERM, _raise_system_exit_on_sigterm)
        yield
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def _can_defer_sigterm() -> bool:
    return threading.current_thread() is threading.main_thread() and all(
        hasattr(signal, name)
        for name in ("pthread_sigmask", "SIG_BLOCK", "SIG_SETMASK")
    )


@contextmanager
def _deferred_sigterm():
    if not _can_defer_sigterm():
        yield None
        return
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        yield previous_mask
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def _run_with_restored_signal_mask(
    send_connection: Any,
    spec: SupervisorSpec,
    target: Any,
    signal_mask: set,
) -> None:
    signal.pthread_sigmask(signal.SIG_SETMASK, signal_mask)
    target(send_connection, spec)


def _terminate_process(process: Any, grace_seconds: float) -> None:
    process.terminate()
    process.join(grace_seconds)
    if process.is_alive():
        process.kill()
        process.join(grace_seconds)
    if process.is_alive():
        raise RuntimeError(f"process {process.pid} survived SIGKILL")


def _process_group_exists(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_process_group_exit(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + max(timeout, 0)
    while _process_group_exists(pid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.05, remaining))
    return True


def _terminate_group(process: Any, grace_seconds: float) -> None:
    """Terminate a supervisor process group with a bounded direct fallback."""

    pid = getattr(process, "pid", None)
    if pid is None or pid <= 0:
        raise ValueError("supervisor process must have a positive PID")

    term_deadline = time.monotonic() + max(grace_seconds, 0)
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        if process.is_alive():
            _terminate_process(process, grace_seconds)
        return

    process.join(grace_seconds)
    term_remaining = max(0, term_deadline - time.monotonic())
    if _wait_for_process_group_exit(pid, term_remaining):
        return

    kill_deadline = time.monotonic() + max(grace_seconds, 0)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        if process.is_alive():
            process.kill()
    process.join(grace_seconds)
    kill_remaining = max(0, kill_deadline - time.monotonic())
    if not _wait_for_process_group_exit(pid, kill_remaining):
        raise RuntimeError(f"process group {pid} survived SIGKILL")
    if process.is_alive():
        raise RuntimeError(f"supervisor process {pid} survived SIGKILL")


class _SpawnBackend:
    """Own spawned supervisors and their parent-side IPC resources."""

    def __init__(self, *, work=None, target=None, context=None):
        # ``work`` reaches the spawned child bound into the supervisor entry
        # point; a module-level callable pickles by reference under spawn.
        self._target = (
            target
            if target is not None
            else functools.partial(_supervisor_main, work=work)
        )
        self._context = context or multiprocessing.get_context("spawn")
        # ``_SupervisorHandle`` is ``eq=False``, so a set already tracks handles
        # by identity; two handles for the same index never collide.
        self._handles: set[_SupervisorHandle] = set()

    @staticmethod
    def _close_connection(connection: Any) -> None:
        try:
            connection.close()
        except (OSError, ValueError):
            pass

    def _release(self, handle: _SupervisorHandle) -> None:
        if not handle.closed:
            if handle.send_connection is not None:
                self._close_connection(handle.send_connection)
                handle.send_connection = None
            self._close_connection(handle.receive_connection)
            # A failure here leaves the handle unclosed and still owned, so the
            # caller can retry or report it rather than losing the process.
            handle.process.close()
            handle.closed = True
        self._handles.discard(handle)

    def _terminate(self, handle: _SupervisorHandle) -> None:
        if handle.closed:
            return
        _terminate_group(handle.process, grace_seconds=_TERMINATION_GRACE_SECONDS)
        self._release(handle)

    def _terminate_reporting(self, handle: _SupervisorHandle) -> str | None:
        """Terminate one supervisor, degrading cleanup failure to a message.

        One dataset's process group refusing to die is a dataset-scoped
        failure; the caller folds the message into that dataset's result
        instead of aborting every other in-flight dataset.
        """

        try:
            self._terminate(handle)
        except Exception as error:
            return redact_error(str(error))
        return None

    @staticmethod
    def _exitcode(process: Any) -> Any:
        try:
            return process.exitcode
        except (OSError, ValueError):
            return None

    def _reap_after_exit(self, handle: _SupervisorHandle) -> tuple[Any, str | None]:
        """Clean an exited supervisor's process group, then reap and release it.

        The group is signalled before the leader is reaped: an unreaped leader
        still pins its process group id, so the signal cannot land on a group
        that a recycled PID handed to some other supervisor.
        """

        try:
            _terminate_group(handle.process, grace_seconds=_TERMINATION_GRACE_SECONDS)
        except Exception as error:
            return self._exitcode(handle.process), redact_error(str(error))
        exitcode = self._exitcode(handle.process)
        self._release(handle)
        return exitcode, None

    def start(self, spec: SupervisorSpec) -> _SupervisorHandle:
        receive_connection, send_connection = self._context.Pipe(duplex=False)
        process = None
        handle = None
        try:
            with _deferred_sigterm() as previous_mask:
                if previous_mask is None:
                    target = self._target
                    args = (send_connection, spec)
                else:
                    target = _run_with_restored_signal_mask
                    args = (send_connection, spec, self._target, previous_mask)
                process = self._context.Process(target=target, args=args)
                process.daemon = False
                handle = _SupervisorHandle(
                    index=spec.entry["index"],
                    process=process,
                    receive_connection=receive_connection,
                    send_connection=send_connection,
                )
                process.start()
                self._handles.add(handle)
            send_connection.close()
            handle.send_connection = None
        except BaseException as original_error:
            self._close_connection(send_connection)
            pid = getattr(process, "pid", None) if process is not None else None
            if pid is not None and pid > 0 and handle is not None:
                # Idempotent: an interrupt between ``start`` and registration
                # still leaves the live child owned by this backend.
                self._handles.add(handle)
                try:
                    self._terminate(handle)
                except BaseException as cleanup_error:
                    _annotate_error(
                        original_error,
                        "partially started supervisor cleanup failed: "
                        f"{redact_error(str(cleanup_error))}",
                    )
            else:
                self._close_connection(receive_connection)
                if process is not None:
                    try:
                        process.close()
                    except (OSError, ValueError):
                        pass
            raise
        return handle

    @staticmethod
    def _select_ready_handle(
        handles: list[_SupervisorHandle], ready: list[Any]
    ) -> _SupervisorHandle:
        for handle in handles:
            if handle.receive_connection in ready or handle.sentinel in ready:
                return handle
        raise RuntimeError("supervisor readiness did not match an active handle")

    @staticmethod
    def _receive_if_ready(
        handle: _SupervisorHandle, ready: list[Any]
    ) -> tuple[bool, Any]:
        if handle.receive_connection not in ready:
            return False, None
        try:
            return True, handle.receive_connection.recv()
        except EOFError:
            return False, None

    @staticmethod
    def _wait_for_exit(handle: _SupervisorHandle, ready: list[Any]) -> bool:
        """Wait, bounded, for the supervisor to exit without reaping it."""

        if handle.sentinel in ready:
            return True
        return bool(
            wait_for_connections([handle.sentinel], _SUPERVISOR_EXIT_TIMEOUT_SECONDS)
        )

    @staticmethod
    def _require_single_result(handle: _SupervisorHandle, result: Any) -> None:
        if not isinstance(result, SupervisorResult):
            raise RuntimeError(
                "supervisor communication returned invalid result type "
                f"for index {handle.index}: {type(result).__name__}"
            )
        if result.index != handle.index:
            raise RuntimeError(
                "supervisor communication returned mismatched result index "
                f"{result.index} for index {handle.index}"
            )
        if handle.receive_connection.poll():
            try:
                handle.receive_connection.recv()
            except EOFError:
                return
            raise RuntimeError(
                f"supervisor communication returned multiple results for index {handle.index}"
            )

    def _wedged_result(
        self, handle: _SupervisorHandle, received: bool, result: Any
    ) -> SupervisorResult:
        """Force-clean a supervisor that wedged after its work finished.

        The leader is still running, so its process group is unambiguously ours
        to signal, and no other dataset may be left queued behind this one.
        """

        message = _with_cleanup_note(
            "supervisor did not exit within "
            f"{_SUPERVISOR_EXIT_TIMEOUT_SECONDS:g}s and was terminated",
            self._terminate_reporting(handle),
        )
        published = result if received and _is_result_for(handle, result) else None
        if published is None:
            return SupervisorResult(index=handle.index, succeeded=False, error=message)
        if published.succeeded:
            # The dataset published its outcome before wedging, so only the
            # cleanup was forced; its results are already complete.
            print(
                f"collection index={handle.index} cleanup: {message}",
                file=sys.stderr,
                flush=True,
            )
            return published
        # The dataset diagnosed its own failure before wedging. That cause is
        # what the operator must fix before the rerun, so the forced cleanup is
        # appended to it rather than replacing it.
        return SupervisorResult(
            index=handle.index,
            succeeded=False,
            error=_with_wedge_note(published.error, message),
        )

    def wait_one(self, active: dict[int, _SupervisorHandle]) -> SupervisorResult:
        handles = list(active.values())
        if not handles:
            raise ValueError("cannot wait without active supervisors")
        waitables = [
            waitable
            for handle in handles
            for waitable in (handle.receive_connection, handle.sentinel)
        ]
        ready = wait_for_connections(waitables)
        handle = self._select_ready_handle(handles, ready)
        received, result = self._receive_if_ready(handle, ready)

        if not self._wait_for_exit(handle, ready):
            return self._wedged_result(handle, received, result)

        if received:
            self._require_single_result(handle, result)
        exitcode, cleanup_error = self._reap_after_exit(handle)

        if not received:
            return SupervisorResult(
                index=handle.index,
                succeeded=False,
                error=_with_cleanup_note(
                    f"supervisor exited without a result (exitcode={exitcode})",
                    cleanup_error,
                ),
            )
        if exitcode != 0:
            return SupervisorResult(
                index=handle.index,
                succeeded=False,
                error=_with_cleanup_note(
                    f"supervisor exited abnormally (exitcode={exitcode})",
                    cleanup_error,
                ),
            )
        if cleanup_error is not None:
            print(
                f"collection index={handle.index} cleanup failed: {cleanup_error}",
                file=sys.stderr,
                flush=True,
            )
        return result

    def terminate_all(self, handles) -> None:
        first_error = None
        for handle in tuple(handles):
            try:
                self._terminate(handle)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        self.terminate_all(tuple(self._handles))


def _print_result(result: SupervisorResult) -> None:
    # Progress lines are the only record of where an interrupted collection run
    # got to, so they must reach the log before the next dataset starts rather
    # than sit in a block-buffered stdout that a SIGKILL discards.
    if result.succeeded:
        print(f"collection index={result.index} succeeded", flush=True)
        return
    message = f"collection index={result.index} failed"
    if result.error:
        message += f": {redact_error(result.error)}"
    print(message, file=sys.stderr, flush=True)


def process_entries_parallel(
    entries: list[dict],
    *,
    work: Any = None,
    config: str | Path,
    output: str | Path,
    dataset_workers: int,
    workers: int,
    progress: str,
    progress_interval: float,
    force: bool = False,
    _backend=None,
) -> int:
    """Process datasets with bounded, dynamically refilled supervisors.

    ``work`` is the module-level callable each spawned supervisor runs on its
    ``SupervisorSpec``; the scheduler owns supervision, not the workload.
    SIGTERM is scoped for the whole schedule so an interrupted parent tears its
    supervisor process groups down instead of orphaning them.
    """

    if _backend is None and work is None:
        raise ValueError("a work callable is required to spawn supervisors")
    with _scoped_sigterm_handler():
        # Largest-first only buys anything when supervisors compete for slots; a
        # single supervisor keeps worklist order so that the succeeded lines stay
        # a contiguous prefix and ``--start-index`` remains a usable resume point.
        pending = deque(
            order_parallel_entries(entries) if dataset_workers > 1 else list(entries)
        )
        backend = _backend if _backend is not None else _SpawnBackend(work=work)
        active: dict[int, Any] = {}
        succeeded = 0
        failed_indices: list[int] = []
        close_error: str | None = None
        try:
            while pending or active:
                while pending and len(active) < dataset_workers:
                    entry = pending.popleft()
                    spec = SupervisorSpec(
                        entry=entry,
                        config=str(config),
                        output=str(output),
                        workers=workers,
                        progress=progress,
                        progress_interval=progress_interval,
                        force=force,
                    )
                    try:
                        handle = backend.start(spec)
                    except Exception as error:
                        # One supervisor that cannot be spawned -- a transient
                        # ENOMEM under peak fan-out, say -- is that dataset's
                        # failure; every remaining dataset must still run.
                        result = SupervisorResult(
                            index=entry["index"],
                            succeeded=False,
                            error=redact_error(str(error)),
                        )
                        _print_result(result)
                        failed_indices.append(result.index)
                        continue
                    active[entry["index"]] = handle
                    print(f"collection index={entry['index']} started", flush=True)

                if not active:
                    # Every refill attempt failed to spawn, so there is nothing
                    # to wait on; the outer condition ends the schedule.
                    continue

                result = backend.wait_one(active)
                active.pop(result.index)
                _print_result(result)
                if result.succeeded:
                    succeeded += 1
                else:
                    failed_indices.append(result.index)
        except BaseException as original_error:
            try:
                backend.terminate_all(active.values())
            except BaseException as cleanup_error:
                _annotate_error(
                    original_error,
                    "collection supervisor termination cleanup failed: "
                    f"{redact_error(str(cleanup_error))}",
                )
            try:
                backend.close()
            except BaseException as cleanup_error:
                _annotate_error(
                    original_error,
                    "collection scheduler backend close failed: "
                    f"{redact_error(str(cleanup_error))}",
                )
            raise
        else:
            try:
                backend.close()
            except Exception as error:
                # A supervisor group that refused to die must not cost the
                # operator the summary line naming which datasets to rerun. The
                # run still fails, but it fails with its resume information.
                close_error = redact_error(str(error))
                print(
                    f"collection scheduler backend close failed: {close_error}",
                    file=sys.stderr,
                    flush=True,
                )

        failed_indices.sort()
        print(
            f"collection succeeded={succeeded} failed={len(failed_indices)} "
            f"total={len(entries)} failed_indices={','.join(map(str, failed_indices))}",
            flush=True,
        )
        return 1 if failed_indices or close_error is not None else 0
