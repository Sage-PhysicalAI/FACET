"""Bounded resident multiplexing and scheduler recovery with CPU-only models."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
from typing import Any

import pytest
import yaml

from dap.config import resolve_run
from dap.contracts import ArtifactWriter
from dap.execution.resident import ResidentClient
from dap.execution.runner import execute_tasks
from tests.dap.test_scheduler import Scheduler, task_plan


def wait_file(path: Path) -> None:
    """Wait for explicit subprocess progress instead of relying on model timing."""
    deadline = time.monotonic() + 10
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Fixture did not create {path.name}")
        time.sleep(.01)


class ConcurrentFixture:
    """Expose controlled blocking without importing any GPU backend."""

    supports_concurrent_requests = True

    def setup(self, params: dict[str, Any]) -> None:
        """The fixture has no model initialization."""

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[str]:
        """Signal entry, optionally block, and return the owning episode ID."""
        output.path('started').write_text(str(work['episode']))
        if work.get('block'):
            wait_file(output.path('release'))
        if work.get('fail'):
            raise ValueError('injected episode failure')
        return [str(work['episode'])]

    def close(self) -> None:
        """The fixture has no resources to release."""


@pytest.fixture
def runtime() -> dict[str, Any]:
    """Use this interpreter to exercise the real subprocess wire protocol."""
    return {'python': sys.executable, 'working_dir': str(Path.cwd()), 'env': {}}


def test_resident_routes_out_of_order_results(runtime: dict[str, Any], tmp_path: Path) -> None:
    """Episode B completes while A is blocked, without crossing their replies."""
    client = ResidentClient(runtime, __name__ + ':ConcurrentFixture', {}, 15, max_concurrency=3)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(client.request, 'annotate', work={'episode': 1, 'block': True}, output=str(tmp_path/'a'))
            wait_file(tmp_path/'a/started')
            others = [pool.submit(client.request, 'annotate', work={'episode': i}, output=str(tmp_path/str(i))) for i in [2, 3]]
            assert [future.result(timeout=10) for future in others] == [['2'], ['3']]
            assert not first.done()
            (tmp_path/'a/release').touch()
            assert first.result(timeout=10) == ['1']
    finally:
        client.terminate()


def test_serial_resident_keeps_original_admission(runtime: dict[str, Any], tmp_path: Path) -> None:
    """Omitted concurrency retains one active request, even with two callers."""
    client = ResidentClient(runtime, __name__ + ':ConcurrentFixture', {}, 15)
    entered = threading.Event()

    def second_call() -> Any:
        """Signal the second caller before it tries to enter the resident."""
        entered.set()
        return client.request('annotate', work={'episode': 2}, output=str(tmp_path/'b'))

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.request, 'annotate', work={'episode': 1, 'block': True}, output=str(tmp_path/'a'))
            wait_file(tmp_path/'a/started')
            second = pool.submit(second_call)
            assert entered.wait(5)
            assert not (tmp_path/'b/started').exists()
            (tmp_path/'a/release').touch()
            assert first.result(timeout=10) == ['1']
            assert second.result(timeout=10) == ['2']
    finally:
        client.terminate()


def test_process_death_wakes_all_requests(runtime: dict[str, Any], tmp_path: Path) -> None:
    """No caller waits until its deadline after their shared process exits."""
    client = ResidentClient(runtime, __name__ + ':ConcurrentFixture', {}, 30, max_concurrency=3)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(client.request, 'annotate', work={'episode': i, 'block': True}, output=str(tmp_path/str(i))) for i in range(3)]
            for i in range(3):
                wait_file(tmp_path/str(i)/'started')
            client.process.kill()
            for future in futures:
                with pytest.raises(RuntimeError, match='exited'):
                    future.result(timeout=5)
    finally:
        client.terminate()


def test_unsupported_runtime_rejects_concurrency(runtime: dict[str, Any]) -> None:
    """Old model implementations cannot silently become concurrent."""
    with pytest.raises(RuntimeError, match='does not support concurrent'):
        ResidentClient(runtime, 'tests.dap.fake_models:IdleFixture', {}, 10, max_concurrency=3)


@pytest.mark.parametrize('value', [0, -1, True, 1.5, 3])
def test_other_nodes_cannot_enable_concurrency(run_yaml: Path, value: Any) -> None:
    """Reject invalid values and unsupported concurrent optical-flow execution."""
    node = run_yaml.parent/'flow.yaml'
    config = yaml.safe_load(node.read_text())
    config['max_in_flight_per_worker'] = value
    node.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='max_in_flight_per_worker|native Flora'):
        resolve_run(run_yaml)


def test_node_templates_preserve_defaults_and_require_two_gpus(run_yaml: Path) -> None:
    """Defaults remain serial; the keyframe template overlaps and needs two GPUs per worker."""
    assert resolve_run(run_yaml)['nodes'][0]['max_in_flight_per_worker'] == 1
    node = yaml.safe_load(Path('configs/nodes/keyframe.yaml').read_text())
    node['runtime'] = 'cpu_fixture'
    (run_yaml.parent/'flow.yaml').write_text(yaml.safe_dump(node))
    assert resolve_run(run_yaml)['nodes'][0]['max_in_flight_per_worker'] == 3
    node['resources']['num_gpus'] = 1
    (run_yaml.parent/'flow.yaml').write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match='num_gpus >= 2'):
        resolve_run(run_yaml)


def concurrent_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Admit six independent episodes to one two-GPU actor, three at a time."""
    plan = task_plan(config)
    config['nodes'] = config['nodes'][:1]
    config['nodes'][0].update(max_workers=1, max_in_flight_per_worker=3)
    config['nodes'][0]['resources']['num_gpus'] = 2
    config['execution'].update(node_order=['optical_flow'], max_in_flight=3)
    plan['tasks'] = [{**plan['tasks'][0], 'unit_id': f'unit-{i}'} for i in range(6)]
    return plan


def test_scheduler_refills_one_actor_without_batch_barrier(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Three references share one resource reservation; every completion refills it."""
    scheduler = Scheduler(monkeypatch)
    snapshots = []
    original = scheduler.wait

    def wait(refs: list[Any], *args: Any, **kwargs: Any) -> Any:
        """Finish the newest request first to exercise out-of-order retirement."""
        snapshots.append([ref.task['unit_id'] for ref in refs])
        assert len(refs) <= 3
        kwargs['num_returns'] = 1  # Only one invocation is ready in this scenario.
        return original(list(reversed(refs)), *args, **kwargs)

    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(concurrent_plan(run_config), object) == (6, 0)
    assert snapshots[0] == ['unit-0', 'unit-1', 'unit-2']
    assert snapshots[1] == ['unit-0', 'unit-1', 'unit-3']
    assert len(scheduler.created) == 1
    assert scheduler.created[0].options['max_concurrency'] == 4
    assert not scheduler.live


def test_failed_actor_requeues_all_unaccepted_peers(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A group crash never loses peer episodes or retries them on a dead actor."""
    scheduler = Scheduler(monkeypatch)
    scheduler.failures['unit-0'] = 1
    assert execute_tasks(concurrent_plan(run_config), object) == (6, 0)
    assert sorted(scheduler.completed) == [f'unit-{i}' for i in range(6)]
    assert len(scheduler.created) == 2
    assert not scheduler.live


def test_global_limit_caps_worker_window(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A three-episode worker still respects a smaller global admission limit."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    run_config['execution']['max_in_flight'] = 2
    snapshots: list[int] = []
    original = scheduler.wait

    def wait(refs: list[Any], *args: Any, **kwargs: Any) -> Any:
        """Record every outstanding set before completing one reference."""
        snapshots.append(len(refs))
        return original(refs, *args, **kwargs)

    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (6, 0)
    assert max(snapshots) == 2
    assert len(scheduler.created) == 1
    assert not scheduler.live


def test_failed_group_preserves_accepted_peer(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A durable peer receipt wins even if actor death hides its Ray response."""
    from dataclasses import asdict
    from dap.execution.plan import output_store
    from dap.outputs.publication import accept

    scheduler = Scheduler(monkeypatch)
    scheduler.failures['unit-0'] = 1
    plan = concurrent_plan(run_config)
    store = output_store(run_config)
    original = scheduler.wait
    written = False

    def wait(refs: list[Any], *args: Any, **kwargs: Any) -> Any:
        """Persist peer completion just before observing the first task's failure."""
        nonlocal written
        if not written:
            ref = store.write('peer.json', b'validated-peer')
            accept(store, {'unit_id': 'unit-1', 'signature': 'fixture', 'status': 'accepted',
                           'artifacts': [asdict(ref)]})
            written = True
        return original(refs, *args, **kwargs)

    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (6, 0)
    assert 'unit-1' not in scheduler.completed
    assert len(scheduler.completed) == 5
    assert not scheduler.live


def test_concurrent_worker_initializes_once_and_accepts_separate_outputs(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real staging and receipt storage remain isolated across concurrent calls."""
    from dap.execution.worker import Worker
    from dap.execution.plan import build_plan, output_store
    from dap.outputs.publication import accepted
    import shutil

    run_config['output']['state_uri'] = str(Path(run_config['environment']['scratch']['directory']).parent / 'shared-state')
    run_config['environment']['scratch']['cache_bytes'] = 32 * 1024**2
    node = run_config['nodes'][0]
    node.update(type='keyframe', max_in_flight_per_worker=3, params={'model_revision':'fixture', 'primary_camera':'observation.images.top'})
    plan = build_plan(run_config)
    barrier = threading.Barrier(2)
    constructed = []

    class Model:
        """Synchronize two fake model calls while writing distinct artifacts."""

        hello = {'python': [3, 12, 0]}

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Record model construction, including the negotiated request limit."""
            assert kwargs['max_concurrency'] == 3
            constructed.append(self)

        def request(self, operation: str, **payload: Any) -> list[dict[str, Any]]:
            """Exercise concurrent acceptance without substituting storage behavior."""
            work = payload['work']
            barrier.wait(timeout=10)
            target = Path(payload['output'])/'result.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(work['unit_id'])
            return [{'path':'result.json', 'logical_path':f"keyframe/{work['unit_id']}.json", 'quality_status':'passed'}]

        def terminate(self) -> None:
            """No subprocess was allocated by this fixture."""

    monkeypatch.setattr('dap.execution.worker.ResidentClient', Model)
    worker = Worker(run_config, node)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(worker.execute, plan['tasks']))
        assert len(constructed) == 1
        assert len(results) == 2
        store = output_store(run_config)
        for task in plan['tasks']:
            receipt = accepted(store, task['unit_id'], task['signature'])
            assert receipt is not None
            assert store.read(receipt['artifacts'][0]['key']).decode() == task['unit_id']
        # Cache loss on a replacement host must not invalidate shared receipts.
        scratch = Path(run_config['environment']['scratch']['directory'])
        assert store.root is not None and not store.root.is_relative_to(scratch)
        shutil.rmtree(scratch)
        for task in plan['tasks']:
            assert worker.execute(task)['unit_id'] == task['unit_id']
        assert len(constructed) == 1
    finally:
        worker.close()
