import multiprocessing
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

import dfp.collection.scheduler as scheduler


def _successful_spawn_target(send_connection, spec):
    os.setsid()
    try:
        send_connection.send(scheduler.SupervisorResult(spec.entry["index"], True))
    finally:
        send_connection.close()


def _no_result_spawn_target(send_connection, _spec):
    os.setsid()
    send_connection.close()


def _invalid_result_spawn_target(send_connection, spec):
    os.setsid()
    try:
        send_connection.send({"index": spec.entry["index"], "succeeded": True})
    finally:
        send_connection.close()


def _spawn_long_lived_descendant():
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _abnormal_target_with_descendant(send_connection, spec):
    os.setsid()
    descendant = _spawn_long_lived_descendant()
    Path(spec.output).write_text(f"{os.getpid()} {descendant.pid}")
    send_connection.close()
    os._exit(17)


def _waiting_target_with_descendant(send_connection, spec):
    os.setsid()
    descendant = _spawn_long_lived_descendant()
    Path(spec.output).write_text(f"{os.getpid()} {descendant.pid}")
    try:
        while True:
            signal.pause()
    finally:
        send_connection.close()


def _mask_reporting_target(send_connection, spec):
    os.setsid()
    termination_path = Path(f"{spec.output}.terminated")

    def record_sigterm(signum, _frame):
        termination_path.write_text(str(signum))
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, record_sigterm)
    current_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    Path(spec.output).write_text(f"{os.getpid()} {int(signal.SIGTERM in current_mask)}")
    try:
        while True:
            signal.pause()
    finally:
        send_connection.close()


def _run_sigterm_scheduler(state_path):
    scheduler.process_entries_parallel(
        [_entry(0, 1)],
        config="/tmp/run.yaml",
        output=state_path,
        dataset_workers=1,
        workers=1,
        progress="off",
        progress_interval=1.0,
        _backend=scheduler._SpawnBackend(target=_waiting_target_with_descendant),
    )


def _wait_for_condition(predicate, *, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result:
            return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError("timed out waiting for process condition")
        time.sleep(min(0.02, remaining))


def _read_process_state(path):
    try:
        supervisor_pid, descendant_pid = Path(path).read_text().split()
        return int(supervisor_pid), int(descendant_pid)
    except (FileNotFoundError, ValueError):
        return None


def _pid_is_live(pid):
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        fields = stat_path.read_text().split()
    except FileNotFoundError:
        return False
    if len(fields) >= 3:
        return fields[2] != "Z"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _force_process_cleanup(*, scheduler_process=None, group_pid=None, pids=()):
    if scheduler_process is not None:
        if scheduler_process.is_alive():
            scheduler_process.kill()
        scheduler_process.join(2)
    if group_pid and group_pid != os.getpgrp():
        try:
            os.killpg(group_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _spec(index=9):
    return scheduler.SupervisorSpec(
        entry={"index": index, "total_frames": 30},
        config="/tmp/run.yaml",
        output="/tmp/output",
        workers=8,
        progress="log",
        progress_interval=2.5,
    )


class _RecordingConnection:
    def __init__(self, calls=None):
        self.calls = calls
        self.messages = []
        self.closed = False

    def send(self, value):
        if self.calls is not None:
            self.calls.append("send")
        self.messages.append(value)

    def close(self):
        if self.calls is not None:
            self.calls.append("close")
        self.closed = True


class _FakeProcess:
    def __init__(self, *, pid=4321, alive_after_joins=(), exitcode=0, events=None):
        self.pid = pid
        self._alive_after_joins = iter(alive_after_joins)
        self.alive = True
        self.joins = []
        self.direct_signals = []
        self.closed = False
        self.daemon = None
        self.sentinel = 17
        self.started = False
        self._exitcode = exitcode
        self.events = [] if events is None else events

    @property
    def exitcode(self):
        # Reading the exit code reaps the child, so the ordering against process
        # group signalling is what the tests below assert.
        self.events.append("reap")
        return self._exitcode

    def start(self):
        self.started = True

    def is_alive(self):
        return self.alive

    def join(self, timeout):
        self.joins.append(timeout)
        self.alive = next(self._alive_after_joins, self.alive)

    def terminate(self):
        self.direct_signals.append(signal.SIGTERM)

    def kill(self):
        self.direct_signals.append(signal.SIGKILL)

    def close(self):
        self.closed = True


@dataclass(frozen=True)
class _FakeHandle:
    index: int


class _FakeBackend:
    def __init__(
        self,
        completions=(),
        *,
        start_error_index=None,
        wait_error=None,
    ):
        self._completions = iter(completions)
        self._start_error_index = start_error_index
        self._wait_error = wait_error
        self.started_indices = []
        self.events = []
        self.active_count = 0
        self.peak_concurrency = 0
        self.terminate_calls = []
        self.close_calls = 0

    def start(self, spec):
        index = spec.entry["index"]
        if index == self._start_error_index:
            raise RuntimeError(f"cannot spawn index {index}")
        self.started_indices.append(index)
        self.events.append(("started", index))
        self.active_count += 1
        self.peak_concurrency = max(self.peak_concurrency, self.active_count)
        return _FakeHandle(index)

    def wait_one(self, active):
        if self._wait_error is not None:
            raise self._wait_error
        result = next(self._completions)
        assert result.index in active
        self.events.append(("completed", result.index))
        self.active_count -= 1
        return result

    def terminate_all(self, handles):
        indices = tuple(sorted(handle.index for handle in handles))
        self.terminate_calls.append(indices)
        self.active_count -= len(indices)

    def close(self):
        self.close_calls += 1


class _CleanupFailingBackend(_FakeBackend):
    def terminate_all(self, handles):
        super().terminate_all(handles)
        raise RuntimeError("termination cleanup failed")

    def close(self):
        super().close()
        raise OSError("backend close failed")


class _SignalInspectingBackend(_FakeBackend):
    def __init__(self, completions, *, previous_handler):
        super().__init__(completions)
        self.previous_handler = previous_handler
        self.installed_handler = None

    def wait_one(self, active):
        self.installed_handler = signal.getsignal(signal.SIGTERM)
        assert self.installed_handler is not self.previous_handler
        assert callable(self.installed_handler)
        return super().wait_one(active)


class _CloseFailingConnection(_RecordingConnection):
    def close(self):
        super().close()
        raise OSError("parent send close failed")


class _PostStartFailureContext:
    def __init__(self):
        self.receive_connection = _RecordingConnection()
        self.send_connection = _CloseFailingConnection()
        self.process = _FakeProcess()

    def Pipe(self, *, duplex):
        assert duplex is False
        return self.receive_connection, self.send_connection

    def Process(self, *, target, args):
        assert callable(target)
        assert args[0] is self.send_connection
        return self.process


class _FakeSignalMask:
    def __init__(self):
        self.current = {signal.SIGUSR1}
        self.pending_sigterm = False

    def __call__(self, how, mask):
        previous = set(self.current)
        if how == signal.SIG_BLOCK:
            self.current.update(mask)
        elif how == signal.SIG_SETMASK:
            self.current = set(mask)
        else:
            raise AssertionError(f"unexpected mask operation {how}")
        if self.pending_sigterm and signal.SIGTERM not in self.current:
            self.pending_sigterm = False
            raise SystemExit(128 + signal.SIGTERM)
        return previous


class _InternalStartWindowProcess(_FakeProcess):
    def __init__(self, signal_mask):
        super().__init__(pid=None)
        self.signal_mask = signal_mask
        self.logical_child_alive = False

    def start(self):
        self.started = True
        self.logical_child_alive = True
        self.signal_mask.pending_sigterm = True
        if signal.SIGTERM not in self.signal_mask.current:
            raise SystemExit(128 + signal.SIGTERM)
        self.pid = 5432


class _InternalStartWindowContext:
    def __init__(self, signal_mask):
        self.receive_connection = _RecordingConnection()
        self.send_connection = _RecordingConnection()
        self.process = _InternalStartWindowProcess(signal_mask)

    def Pipe(self, *, duplex):
        assert duplex is False
        return self.receive_connection, self.send_connection

    def Process(self, *, target, args):
        assert callable(target)
        assert self.send_connection in args
        return self.process


class _InterruptingRegistry(set):
    def __init__(self):
        super().__init__()
        self.interrupted = False

    def add(self, value):
        if not self.interrupted:
            self.interrupted = True
            raise SystemExit(128 + signal.SIGTERM)
        super().add(value)


def _entry(index, total_frames):
    return {
        "index": index,
        "total_frames": total_frames,
        "relative_path": f"task_{index}",
        "root_uri": f"mys3:s3://bucket/task_{index}",
    }


def _process_parallel(entries, backend, *, dataset_workers=2):
    return scheduler.process_entries_parallel(
        entries,
        config="/tmp/run.yaml",
        output="/tmp/output",
        dataset_workers=dataset_workers,
        workers=8,
        progress="log",
        progress_interval=2.5,
        _backend=backend,
    )


def test_parallel_order_is_largest_first_with_index_tie_break():
    entries = [
        {"index": 4, "total_frames": 10},
        {"index": 2, "total_frames": 30},
        {"index": 1, "total_frames": 30},
        {"index": 3, "total_frames": 20},
    ]

    ordered = scheduler.order_parallel_entries(entries)

    assert [entry["index"] for entry in ordered] == [1, 2, 3, 4]
    assert [entry["index"] for entry in entries] == [4, 2, 1, 3]


def test_supervisor_publishes_one_success_after_establishing_process_group(
    monkeypatch,
):
    calls = []
    connection = _RecordingConnection(calls)
    monkeypatch.setattr(scheduler.os, "setsid", lambda: calls.append("setsid"))

    scheduler._supervisor_main(
        connection, _spec(), lambda spec: calls.append(("process", spec.entry["index"]))
    )

    assert connection.messages == [
        scheduler.SupervisorResult(index=9, succeeded=True, error=None)
    ]
    assert calls == ["setsid", ("process", 9), "send", "close"]
    assert connection.closed is True


def test_supervisor_publishes_redacted_failure_and_closes_connection(monkeypatch):
    connection = _RecordingConnection()
    monkeypatch.setattr(scheduler.os, "setsid", lambda: None)

    def fail(_spec):
        raise RuntimeError("token=secret-value")

    scheduler._supervisor_main(connection, _spec(), fail)

    assert len(connection.messages) == 1
    result = connection.messages[0]
    assert result.index == 9
    assert result.succeeded is False
    assert result.error is not None
    assert "secret-value" not in result.error
    assert "<redacted>" in result.error
    assert connection.closed is True


def test_supervisor_propagates_keyboard_interrupt_without_publishing(monkeypatch):
    calls = []
    connection = _RecordingConnection(calls)
    monkeypatch.setattr(scheduler.os, "setsid", lambda: calls.append("setsid"))

    def interrupt(_spec):
        calls.append("process")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        scheduler._supervisor_main(connection, _spec(), interrupt)

    assert connection.messages == []
    assert calls == ["setsid", "process", "close"]
    assert connection.closed is True


def test_terminate_group_stops_after_graceful_exit(monkeypatch):
    process = _FakeProcess(alive_after_joins=[False])
    signals = []
    group_alive = True

    def signal_group(pid, sig):
        nonlocal group_alive
        signals.append((pid, sig))
        if sig == signal.SIGTERM:
            group_alive = False
        if sig == 0 and not group_alive:
            raise ProcessLookupError

    monkeypatch.setattr(scheduler.os, "killpg", signal_group)

    scheduler._terminate_group(process, grace_seconds=2.5)

    assert signals == [(4321, signal.SIGTERM), (4321, 0)]
    assert process.joins == [2.5]
    assert process.direct_signals == []


def test_terminate_group_escalates_when_process_remains_alive(monkeypatch):
    process = _FakeProcess(alive_after_joins=[True, False])
    signals = []
    group_alive = True

    def signal_group(pid, sig):
        nonlocal group_alive
        signals.append((pid, sig))
        if sig == 0 and not group_alive:
            raise ProcessLookupError
        if sig == signal.SIGKILL:
            group_alive = False

    monkeypatch.setattr(scheduler.os, "killpg", signal_group)

    scheduler._terminate_group(process, grace_seconds=0)

    assert signals == [
        (4321, signal.SIGTERM),
        (4321, 0),
        (4321, signal.SIGKILL),
        (4321, 0),
    ]
    assert process.joins == [0, 0]
    assert process.direct_signals == []


def test_terminate_group_escalates_when_leader_exits_but_group_survives(
    monkeypatch,
):
    process = _FakeProcess(alive_after_joins=[False, False])
    signals = []
    group_alive = True

    def signal_group(pid, sig):
        nonlocal group_alive
        signals.append((pid, sig))
        if sig == 0 and not group_alive:
            raise ProcessLookupError
        if sig == signal.SIGKILL:
            group_alive = False

    monkeypatch.setattr(scheduler.os, "killpg", signal_group)

    scheduler._terminate_group(process, grace_seconds=0)

    assert signals == [
        (4321, signal.SIGTERM),
        (4321, 0),
        (4321, signal.SIGKILL),
        (4321, 0),
    ]
    assert process.joins == [0, 0]


def test_terminate_group_reports_surviving_group_after_sigkill(monkeypatch):
    process = _FakeProcess(alive_after_joins=[False, False])
    signals = []
    monkeypatch.setattr(
        scheduler.os, "killpg", lambda pid, sig: signals.append((pid, sig))
    )

    with pytest.raises(RuntimeError, match="process group 4321 survived SIGKILL"):
        scheduler._terminate_group(process, grace_seconds=0)

    assert signals == [
        (4321, signal.SIGTERM),
        (4321, 0),
        (4321, signal.SIGKILL),
        (4321, 0),
    ]


def test_direct_termination_reports_process_that_survives_sigkill():
    process = _FakeProcess(alive_after_joins=[True, True])

    with pytest.raises(RuntimeError, match="survived SIGKILL"):
        scheduler._terminate_process(process, grace_seconds=0)

    assert process.direct_signals == [signal.SIGTERM, signal.SIGKILL]


def test_backend_retains_handle_when_process_group_cleanup_fails(monkeypatch):
    backend = scheduler._SpawnBackend(context=object())
    process = _FakeProcess()
    connection = _RecordingConnection()
    handle = scheduler._SupervisorHandle(9, process, connection)
    backend._handles.add(handle)

    def fail_cleanup(_process, grace_seconds):
        assert grace_seconds == scheduler._TERMINATION_GRACE_SECONDS
        raise RuntimeError("group still alive")

    monkeypatch.setattr(scheduler, "_terminate_group", fail_cleanup)

    with pytest.raises(RuntimeError, match="group still alive"):
        backend.terminate_all([handle])

    assert backend._handles == {handle}
    assert process.closed is False


def test_backend_registers_post_start_process_before_parent_pipe_close(
    monkeypatch,
):
    context = _PostStartFailureContext()
    backend = scheduler._SpawnBackend(context=context)

    def fail_cleanup(_process, grace_seconds):
        assert grace_seconds == scheduler._TERMINATION_GRACE_SECONDS
        raise RuntimeError("cannot clean launched supervisor")

    monkeypatch.setattr(scheduler, "_terminate_group", fail_cleanup)

    with pytest.raises(OSError, match="parent send close failed") as caught:
        backend.start(_spec())

    handles = list(backend._handles)
    assert len(handles) == 1
    assert handles[0].process is context.process
    assert context.receive_connection.closed is False
    assert any(
        "cannot clean launched supervisor" in note
        for note in getattr(caught.value, "__notes__", [])
    )


def test_backend_recovers_ownership_if_interrupted_during_registration(
    monkeypatch,
):
    context = _PostStartFailureContext()
    context.send_connection = _RecordingConnection()
    backend = scheduler._SpawnBackend(context=context)
    backend._handles = _InterruptingRegistry()

    monkeypatch.setattr(
        scheduler,
        "_terminate_group",
        lambda _process, grace_seconds: (_ for _ in ()).throw(
            RuntimeError(f"cleanup failed after {grace_seconds}")
        ),
    )

    with pytest.raises(SystemExit, match=str(128 + signal.SIGTERM)) as caught:
        backend.start(_spec())

    handles = list(backend._handles)
    assert len(handles) == 1
    assert handles[0].process is context.process
    expected = f"cleanup failed after {scheduler._TERMINATION_GRACE_SECONDS}"
    assert any(expected in note for note in getattr(caught.value, "__notes__", []))


@pytest.mark.skipif(
    not hasattr(signal, "pthread_sigmask"),
    reason="requires pthread signal masks",
)
def test_backend_defers_sigterm_until_started_child_is_owned(monkeypatch):
    signal_mask = _FakeSignalMask()
    context = _InternalStartWindowContext(signal_mask)
    backend = scheduler._SpawnBackend(context=context)

    def clean_logical_child(process, grace_seconds):
        assert process.pid == 5432
        assert grace_seconds == scheduler._TERMINATION_GRACE_SECONDS
        process.logical_child_alive = False
        process.alive = False

    monkeypatch.setattr(scheduler.signal, "pthread_sigmask", signal_mask)
    monkeypatch.setattr(scheduler, "_terminate_group", clean_logical_child)

    with pytest.raises(SystemExit, match=str(128 + signal.SIGTERM)):
        backend.start(_spec())

    assert context.process.logical_child_alive is False
    assert context.process.closed is True
    assert backend._handles == set()
    assert signal_mask.current == {signal.SIGUSR1}


@pytest.mark.parametrize("pid", [None, 0, -1])
def test_terminate_group_rejects_missing_or_non_positive_pid(monkeypatch, pid):
    process = _FakeProcess(pid=pid)
    signals = []
    monkeypatch.setattr(
        scheduler.os, "killpg", lambda group, sig: signals.append((group, sig))
    )

    with pytest.raises(ValueError, match="positive PID"):
        scheduler._terminate_group(process, grace_seconds=1.0)

    assert signals == []
    assert process.joins == []


def test_terminate_group_falls_back_before_child_establishes_group(monkeypatch):
    process = _FakeProcess(alive_after_joins=[True, False])

    def missing_group(_pid, _signal):
        raise ProcessLookupError

    monkeypatch.setattr(scheduler.os, "killpg", missing_group)

    scheduler._terminate_group(process, grace_seconds=0.25)

    assert process.direct_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.joins == [0.25, 0.25]


def test_parallel_scheduler_is_bounded_and_refills_without_batch_barrier(capsys):
    entries = [
        _entry(3, 10),
        _entry(1, 30),
        _entry(0, 40),
        _entry(2, 20),
    ]
    backend = _FakeBackend(
        [
            scheduler.SupervisorResult(1, True),
            scheduler.SupervisorResult(0, True),
            scheduler.SupervisorResult(2, True),
            scheduler.SupervisorResult(3, True),
        ]
    )

    return_code = _process_parallel(entries, backend)

    assert return_code == 0
    assert backend.started_indices == [0, 1, 2, 3]
    assert backend.peak_concurrency == 2
    assert backend.events[:4] == [
        ("started", 0),
        ("started", 1),
        ("completed", 1),
        ("started", 2),
    ]
    assert backend.terminate_calls == []
    assert backend.close_calls == 1
    assert "succeeded=4 failed=0 total=4 failed_indices=" in capsys.readouterr().out


def test_parallel_scheduler_sorts_failed_indices_and_redacts_errors(capsys):
    entries = [_entry(9, 30), _entry(2, 20), _entry(7, 10)]
    backend = _FakeBackend(
        [
            scheduler.SupervisorResult(9, False, "token=first-secret"),
            scheduler.SupervisorResult(7, True),
            scheduler.SupervisorResult(2, False, "password=second-secret"),
        ]
    )

    return_code = _process_parallel(entries, backend, dataset_workers=3)

    captured = capsys.readouterr()
    assert return_code == 1
    assert "failed_indices=2,9" in captured.out
    assert "first-secret" not in captured.err
    assert "second-secret" not in captured.err
    assert captured.err.count("<redacted>") == 2


def test_parallel_scheduler_fails_only_the_dataset_that_cannot_be_spawned(capsys):
    """Breaks if one failed spawn drops every dataset still queued behind it."""
    entries = [_entry(0, 40), _entry(1, 30), _entry(2, 20)]
    backend = _FakeBackend(
        [scheduler.SupervisorResult(0, True), scheduler.SupervisorResult(2, True)],
        start_error_index=1,
    )

    return_code = _process_parallel(entries, backend)

    captured = capsys.readouterr()
    assert return_code == 1
    assert backend.started_indices == [0, 2]
    assert "collection index=1 failed: cannot spawn index 1" in captured.err
    assert "succeeded=2 failed=1 total=3 failed_indices=1" in captured.out
    assert backend.terminate_calls == []
    assert backend.close_calls == 1


def test_parallel_scheduler_ends_cleanly_when_every_spawn_fails(capsys):
    """Breaks if an empty active set is waited on after the last spawn failure."""
    backend = _FakeBackend(start_error_index=0)

    return_code = _process_parallel([_entry(0, 40)], backend, dataset_workers=1)

    assert return_code == 1
    assert "succeeded=0 failed=1 total=1 failed_indices=0" in capsys.readouterr().out
    assert backend.close_calls == 1


def test_parallel_scheduler_reports_close_failure_without_losing_the_summary(capsys):
    """Breaks if an undead process group costs the operator its resume indices."""

    class _CloseFailingBackend(_FakeBackend):
        def close(self):
            super().close()
            raise RuntimeError("process group 4321 survived SIGKILL")

    backend = _CloseFailingBackend([scheduler.SupervisorResult(0, True)])

    return_code = _process_parallel([_entry(0, 40)], backend, dataset_workers=1)

    captured = capsys.readouterr()
    assert return_code == 1
    assert "survived SIGKILL" in captured.err
    assert "succeeded=1 failed=0 total=1 failed_indices=" in captured.out


def test_parallel_scheduler_cleans_active_handles_when_parent_is_interrupted():
    entries = [_entry(0, 40), _entry(1, 30)]
    backend = _FakeBackend(wait_error=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        _process_parallel(entries, backend)

    assert backend.terminate_calls == [(0, 1)]
    assert backend.close_calls == 1


def test_parallel_scheduler_preserves_abort_and_reports_cleanup_failures():
    entries = [_entry(0, 40), _entry(1, 30)]
    backend = _CleanupFailingBackend(wait_error=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt) as caught:
        _process_parallel(entries, backend)

    notes = getattr(caught.value, "__notes__", [])
    assert any("termination cleanup failed" in note for note in notes)
    assert any("backend close failed" in note for note in notes)


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="requires SIGTERM")
def test_parallel_scheduler_restores_previous_sigterm_handler():
    previous = signal.getsignal(signal.SIGTERM)

    def prior_handler(_signum, _frame):
        return None

    signal.signal(signal.SIGTERM, prior_handler)
    backend = _SignalInspectingBackend(
        [scheduler.SupervisorResult(0, True)],
        previous_handler=prior_handler,
    )
    try:
        assert _process_parallel([_entry(0, 1)], backend, dataset_workers=1) == 0
        assert backend.installed_handler is not None
        assert signal.getsignal(signal.SIGTERM) is prior_handler
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_sigterm_handler_restores_previous_handler_if_signal_arrives_on_install(
    monkeypatch,
):
    previous_handler = object()
    installed_handlers = []

    monkeypatch.setattr(scheduler.signal, "getsignal", lambda _signum: previous_handler)

    def install_and_interrupt(_signum, handler):
        installed_handlers.append(handler)
        if len(installed_handlers) == 1:
            handler(signal.SIGTERM, None)

    monkeypatch.setattr(scheduler.signal, "signal", install_and_interrupt)

    with pytest.raises(SystemExit, match=str(128 + signal.SIGTERM)):
        with scheduler._scoped_sigterm_handler():
            raise AssertionError("handler scope should not be entered")

    assert installed_handlers == [
        scheduler._raise_system_exit_on_sigterm,
        previous_handler,
    ]


class _FakeReceiveConnection:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.closed = False

    def recv(self):
        if not self.messages:
            raise EOFError
        return self.messages.pop(0)

    def poll(self):
        return bool(self.messages)

    def close(self):
        self.closed = True


def _registered_handle(backend, process, connection, index=9):
    handle = scheduler._SupervisorHandle(index, process, connection)
    backend._handles.add(handle)
    return handle


def test_error_notes_are_recorded_without_pep_678_support():
    """Breaks if annotating a cleanup failure raises instead of recording it."""
    error = RuntimeError("original")

    scheduler._annotate_error(error, "cleanup failed")

    assert "cleanup failed" in getattr(error, "__notes__", [])


def test_sigterm_scope_restores_default_when_previous_handler_is_not_python(
    monkeypatch,
):
    """Breaks if a C-installed SIGTERM disposition fails an otherwise clean run."""
    installed = []
    monkeypatch.setattr(scheduler.signal, "getsignal", lambda _signum: None)
    monkeypatch.setattr(
        scheduler.signal, "signal", lambda _signum, handler: installed.append(handler)
    )

    with scheduler._scoped_sigterm_handler():
        pass

    assert installed == [scheduler._raise_system_exit_on_sigterm, signal.SIG_DFL]


def test_wait_one_signals_the_process_group_before_reaping_the_leader(monkeypatch):
    """Breaks if killpg can land on a PID the scheduler already released."""
    events = []
    backend = scheduler._SpawnBackend(context=object())
    process = _FakeProcess(exitcode=17, events=events)
    handle = _registered_handle(backend, process, _FakeReceiveConnection())
    monkeypatch.setattr(
        scheduler, "wait_for_connections", lambda _objects, timeout=None: [17]
    )
    monkeypatch.setattr(
        scheduler,
        "_terminate_group",
        lambda _process, grace_seconds: events.append("signal-group"),
    )

    result = backend.wait_one({9: handle})

    assert events == ["signal-group", "reap"]
    assert result.succeeded is False
    assert "exitcode=17" in result.error
    assert backend._handles == set()


def test_wait_one_reports_undead_process_group_as_a_dataset_failure(monkeypatch):
    """Breaks if one undead process group aborts every other in-flight dataset."""
    backend = scheduler._SpawnBackend(context=object())
    process = _FakeProcess()
    handle = _registered_handle(backend, process, _FakeReceiveConnection())
    monkeypatch.setattr(
        scheduler, "wait_for_connections", lambda _objects, timeout=None: [17]
    )
    monkeypatch.setattr(
        scheduler,
        "_terminate_group",
        lambda _process, grace_seconds: (_ for _ in ()).throw(
            RuntimeError("process group 4321 survived SIGKILL")
        ),
    )

    result = backend.wait_one({9: handle})

    assert result.index == 9
    assert result.succeeded is False
    assert "survived SIGKILL" in result.error
    # The undead group stays owned so close() retries it instead of losing it.
    assert backend._handles == {handle}


def test_wait_one_bounds_the_wait_for_a_supervisor_that_never_exits(monkeypatch):
    """Breaks if one wedged supervisor stalls every remaining dataset forever."""
    backend = scheduler._SpawnBackend(context=object())
    process = _FakeProcess()
    connection = _FakeReceiveConnection([scheduler.SupervisorResult(9, True)])
    handle = _registered_handle(backend, process, connection)
    timeouts = []
    terminated = []

    def fake_wait(_objects, timeout=None):
        timeouts.append(timeout)
        return [] if timeout is not None else [connection]

    monkeypatch.setattr(scheduler, "wait_for_connections", fake_wait)
    monkeypatch.setattr(
        scheduler,
        "_terminate_group",
        lambda proc, grace_seconds: terminated.append(proc),
    )

    result = backend.wait_one({9: handle})

    assert timeouts == [None, scheduler._SUPERVISOR_EXIT_TIMEOUT_SECONDS]
    assert terminated == [process]
    # The dataset published its outcome before wedging, so it is not relabelled.
    assert result == scheduler.SupervisorResult(9, True)
    assert backend._handles == set()


def test_wait_one_keeps_the_published_cause_of_a_wedged_failure(monkeypatch):
    """Breaks if a wedged exit hides the diagnostic the rerun needs to act on."""
    backend = scheduler._SpawnBackend(context=object())
    published = scheduler.SupervisorResult(9, False, "state_left_ee_pose is missing")
    connection = _FakeReceiveConnection([published])
    handle = _registered_handle(backend, _FakeProcess(), connection)
    monkeypatch.setattr(
        scheduler,
        "wait_for_connections",
        lambda _objects, timeout=None: [] if timeout is not None else [connection],
    )
    monkeypatch.setattr(
        scheduler, "_terminate_group", lambda _process, grace_seconds: None
    )

    result = backend.wait_one({9: handle})

    assert result.succeeded is False
    assert "state_left_ee_pose is missing" in result.error
    assert "did not exit within" in result.error


def test_wait_one_fails_a_wedged_supervisor_that_published_nothing(monkeypatch):
    """Breaks if a stalled supervisor without a result is counted as a success."""
    backend = scheduler._SpawnBackend(context=object())
    connection = _FakeReceiveConnection()
    handle = _registered_handle(backend, _FakeProcess(), connection)
    monkeypatch.setattr(
        scheduler,
        "wait_for_connections",
        lambda _objects, timeout=None: [] if timeout is not None else [connection],
    )
    monkeypatch.setattr(
        scheduler, "_terminate_group", lambda _process, grace_seconds: None
    )

    result = backend.wait_one({9: handle})

    assert result.succeeded is False
    assert "did not exit within" in result.error


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="requires POSIX setsid")
def test_spawn_backend_joins_successful_supervisor_and_closes_handle():
    backend = scheduler._SpawnBackend(target=_successful_spawn_target)
    handle = backend.start(_spec())

    result = backend.wait_one({handle.index: handle})

    assert result == scheduler.SupervisorResult(index=9, succeeded=True)
    assert handle.closed is True
    with pytest.raises(ValueError, match="process object is closed"):
        handle.process.is_alive()
    with pytest.raises(ValueError, match="process object is closed"):
        _ = handle.process.sentinel
    backend.close()


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="requires POSIX setsid")
def test_spawn_backend_converts_exit_without_result_to_dataset_failure():
    backend = scheduler._SpawnBackend(target=_no_result_spawn_target)
    handle = backend.start(_spec())

    result = backend.wait_one({handle.index: handle})

    assert result.index == 9
    assert result.succeeded is False
    assert result.error is not None
    assert "without a result" in result.error
    assert handle.closed is True
    with pytest.raises(ValueError, match="process object is closed"):
        handle.process.is_alive()
    backend.close()


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="requires POSIX setsid")
def test_spawn_backend_rejects_invalid_result_type_as_communication_failure():
    backend = scheduler._SpawnBackend(target=_invalid_result_spawn_target)
    handle = backend.start(_spec())

    with pytest.raises(RuntimeError, match="invalid result type"):
        backend.wait_one({handle.index: handle})

    backend.terminate_all([handle])
    backend.close()


@pytest.mark.skipif(
    not hasattr(os, "setsid") or not Path("/proc").is_dir(),
    reason="requires POSIX process groups and procfs",
)
def test_abnormal_supervisor_exit_cleans_real_descendant(tmp_path):
    state_path = tmp_path / "abnormal-processes"
    backend = scheduler._SpawnBackend(target=_abnormal_target_with_descendant)
    spec = _spec()
    spec = scheduler.SupervisorSpec(
        entry=spec.entry,
        config=spec.config,
        output=str(state_path),
        workers=spec.workers,
        progress=spec.progress,
        progress_interval=spec.progress_interval,
    )
    handle = backend.start(spec)
    supervisor_pid = handle.process.pid
    descendant_pid = None
    try:
        recorded_supervisor, descendant_pid = _wait_for_condition(
            lambda: _read_process_state(state_path)
        )
        assert recorded_supervisor == supervisor_pid

        result = backend.wait_one({handle.index: handle})

        assert result.succeeded is False
        assert _wait_for_condition(lambda: not _pid_is_live(supervisor_pid))
        assert _wait_for_condition(lambda: not _pid_is_live(descendant_pid))
    finally:
        try:
            backend.terminate_all([handle])
        except BaseException:
            pass
        try:
            backend.close()
        except BaseException:
            pass
        _force_process_cleanup(
            group_pid=supervisor_pid,
            pids=(() if descendant_pid is None else (descendant_pid,)),
        )


@pytest.mark.skipif(
    not hasattr(os, "setsid") or not Path("/proc").is_dir(),
    reason="requires POSIX process groups and procfs",
)
def test_parent_sigterm_cleans_real_supervisor_and_descendant(tmp_path):
    state_path = tmp_path / "sigterm-processes"
    context = multiprocessing.get_context("spawn")
    parent = context.Process(target=_run_sigterm_scheduler, args=(str(state_path),))
    parent.start()
    supervisor_pid = None
    descendant_pid = None
    try:
        supervisor_pid, descendant_pid = _wait_for_condition(
            lambda: _read_process_state(state_path)
        )

        os.kill(parent.pid, signal.SIGTERM)
        parent.join(10)

        assert parent.is_alive() is False
        assert parent.exitcode == 128 + signal.SIGTERM
        assert _wait_for_condition(lambda: not _pid_is_live(supervisor_pid))
        assert _wait_for_condition(lambda: not _pid_is_live(descendant_pid))
    finally:
        _force_process_cleanup(
            scheduler_process=parent,
            group_pid=supervisor_pid,
            pids=(() if descendant_pid is None else (descendant_pid,)),
        )
        parent.close()


@pytest.mark.skipif(
    not all(
        hasattr(signal, name)
        for name in ("pthread_sigmask", "SIG_BLOCK", "SIG_SETMASK")
    )
    or not hasattr(os, "setsid")
    or not Path("/proc").is_dir(),
    reason="requires POSIX signal masks, process groups, and procfs",
)
def test_spawned_supervisor_restores_sigterm_mask_and_is_cleanable(tmp_path):
    current_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    if signal.SIGTERM in current_mask:
        pytest.skip("caller intentionally blocks SIGTERM")

    state_path = tmp_path / "supervisor-mask"
    termination_path = Path(f"{state_path}.terminated")
    backend = scheduler._SpawnBackend(target=_mask_reporting_target)
    spec = _spec()
    spec = scheduler.SupervisorSpec(
        entry=spec.entry,
        config=spec.config,
        output=str(state_path),
        workers=spec.workers,
        progress=spec.progress,
        progress_interval=spec.progress_interval,
    )
    handle = backend.start(spec)
    supervisor_pid = handle.process.pid
    try:
        recorded_pid, sigterm_blocked = _wait_for_condition(
            lambda: _read_process_state(state_path)
        )
        assert recorded_pid == supervisor_pid
        assert sigterm_blocked == 0

        backend.terminate_all([handle])

        assert _wait_for_condition(termination_path.is_file)
        # ``str`` on an IntEnum renders as "Signals.SIGTERM" before 3.11; the
        # child reports the plain signal number it was handed.
        assert termination_path.read_text() == str(int(signal.SIGTERM))
        assert _wait_for_condition(lambda: not _pid_is_live(supervisor_pid))
    finally:
        try:
            backend.terminate_all([handle])
        except BaseException:
            pass
        try:
            backend.close()
        except BaseException:
            pass
        _force_process_cleanup(group_pid=supervisor_pid)
