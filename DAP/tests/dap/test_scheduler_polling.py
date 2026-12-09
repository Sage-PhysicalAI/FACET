"""Result draining and timeout checks must not throttle independent Ray workers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dap.execution.plan import output_store
from dap.execution.runner import execute_tasks
from dap.storage.objects import ObjectStore
from tests.dap.test_episode_concurrency import concurrent_plan
from tests.dap.test_scheduler import Reference, Scheduler


def test_young_tasks_never_read_shared_activity_files(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory submission ages rule out stalls before any shared filesystem I/O."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    original = ObjectStore._path

    def path(store: ObjectStore, key: str) -> Path:
        """Reject the unnecessary I/O that serialized the 1024-in-flight run."""
        assert not key.startswith('_activity/')
        return original(store, key)

    monkeypatch.setattr(ObjectStore, '_path', path)
    assert execute_tasks(plan, object) == (6, 0)
    assert not scheduler.live


def test_thirty_two_workers_drain_ready_results_in_batches(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backlog of 1024 completions is collected without 1024 driver rounds."""
    scheduler = Scheduler(monkeypatch, gpu_count=32)
    scheduler.hosts[0]['Resources']['CPU'] = 128
    plan = concurrent_plan(run_config)
    node = run_config['nodes'][0]
    node.update(max_workers=32, max_in_flight_per_worker=32)
    node['resources']['num_gpus'] = 1
    run_config['execution']['max_in_flight'] = 1024
    plan['tasks'] = [{**plan['tasks'][0], 'unit_id': f'unit-{i}'} for i in range(2048)]
    requests: list[int] = []
    original = scheduler.wait

    def wait(refs: list[Reference], num_returns: int, **kwargs: Any) -> Any:
        """Count control-plane rounds while returning the requested ready work."""
        requests.append(num_returns)
        return original(refs, num_returns=num_returns, **kwargs)

    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (2048, 0)
    assert max(requests) > 1
    assert len(requests) < 100
    assert len(scheduler.created) == 32
    assert len(set(scheduler.completed)) == 2048
    assert not scheduler.live


@pytest.mark.parametrize('failing_unit', ['unit-0', 'unit-1'])
def test_batched_actor_failure_does_not_consume_removed_sibling_results(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failing_unit: str,
) -> None:
    """A failed actor invalidates sibling references already in the ready batch."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    scheduler.failures[failing_unit] = 1
    assert execute_tasks(plan, object) == (6, 0)
    assert sorted(scheduler.completed) == [f'unit-{i}' for i in range(6)]
    assert len(scheduler.created) == 2
    assert not scheduler.live


def test_ready_peers_refill_while_one_episode_is_still_running(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draining a ready batch must not wait for every task in an actor's window."""
    scheduler = Scheduler(monkeypatch)
    snapshots: list[list[str]] = []

    def wait(refs: list[Reference], num_returns: int, **kwargs: Any) -> Any:
        """Keep the first episode blocked until all five peers have completed."""
        snapshots.append([ref.task['unit_id'] for ref in refs])
        ready = [ref for ref in refs if ref.task['unit_id'] != 'unit-0' or len(scheduler.completed) == 5]
        ready = ready[:num_returns]
        return ready, [ref for ref in refs if ref not in ready]

    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(concurrent_plan(run_config), object) == (6, 0)
    assert any('unit-0' in units and 'unit-3' in units for units in snapshots)
    assert scheduler.completed[-1] == 'unit-0'
    assert not scheduler.live


def test_heartbeat_prevents_stall_timeout_but_not_total_timeout(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live heartbeat protects a running task until its absolute deadline."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    plan['tasks'] = plan['tasks'][:1]
    run_config['execution'].update(progress_timeout_seconds=5, task_timeout_seconds=10, max_attempts=1)
    clock = [0.0]
    monkeypatch.setattr('dap.execution.runner.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('dap.execution.runner.time.time', lambda: 1000.0 + clock[0])
    store = output_store(run_config)
    activity = store._path('_activity/unit-0.json')
    original_stat = Path.stat
    checks: list[float] = []

    def stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        """Report a recent activity marker without modifying the real filesystem."""
        if path == activity:
            checks.append(clock[0])
            return SimpleNamespace(st_mtime=1000.0 + clock[0] - 1)
        return original_stat(path, *args, **kwargs)

    def wait(refs: list[Reference], **kwargs: Any) -> Any:
        """Advance simulated time only during blocking polls."""
        if kwargs.get('timeout'):
            clock[0] = 6.0 if clock[0] == 0.0 else 71.0
        return [], refs

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    with pytest.raises(RuntimeError, match='failed after 1 attempts'):
        execute_tasks(plan, object)
    assert checks and set(checks) == {6.0}
    assert not scheduler.live


def test_heartbeat_inspection_is_bounded_and_reaches_every_pending_task(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long-lived tasks are checked fairly without one full filesystem sweep."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    node = run_config['nodes'][0]
    node['max_in_flight_per_worker'] = 130
    plan['tasks'] = [{**plan['tasks'][0], 'unit_id': f'unit-{i}'} for i in range(130)]
    run_config['execution'].update(max_in_flight=130, progress_timeout_seconds=5, task_timeout_seconds=1000)
    clock = [0.0]
    monkeypatch.setattr('dap.execution.runner.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('dap.execution.runner.time.time', lambda: 1000.0 + clock[0])
    checked: dict[Path, float] = {}
    original_stat = Path.stat

    def stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        """Keep tasks healthy and record each bounded heartbeat read."""
        if path.parent.name == '_activity':
            checked[path] = clock[0]
            return SimpleNamespace(st_mtime=1000.0 + clock[0] - 1)
        return original_stat(path, *args, **kwargs)

    def wait(refs: list[Reference], num_returns: int, **kwargs: Any) -> Any:
        """Complete work after all three heartbeat batches have been inspected."""
        if len(checked) == 130:
            return refs[:num_returns], refs[num_returns:]
        if kwargs.get('timeout'):
            clock[0] = max(6.0, clock[0] + 1)
        return [], refs

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (130, 0)
    per_round = {stamp: sum(value == stamp for value in checked.values()) for stamp in set(checked.values())}
    assert sorted(per_round.values()) == [2, 64, 64]
    assert not scheduler.live


def test_completion_during_heartbeat_check_wins_over_timeout(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newly completed result is collected instead of expiring its worker."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    plan['tasks'] = plan['tasks'][:1]
    run_config['execution'].update(progress_timeout_seconds=5, max_attempts=1)
    clock = [0.0]
    monkeypatch.setattr('dap.execution.runner.time.monotonic', lambda: clock[0])
    is_finished = [False]
    original_stat = Path.stat

    def stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        """The remote invocation completes while the missing marker is inspected."""
        if path.parent.name == '_activity':
            is_finished[0] = True
            raise FileNotFoundError(path)
        return original_stat(path, *args, **kwargs)

    def wait(refs: list[Reference], num_returns: int, **kwargs: Any) -> Any:
        """Expose readiness only after the heartbeat inspection."""
        if is_finished[0]:
            return refs[:num_returns], refs[num_returns:]
        if kwargs.get('timeout'):
            clock[0] = 6.0
        return [], refs

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (1, 0)
    assert not scheduler.live
