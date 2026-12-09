"""Failure ownership and bounded shutdown for multiplexed model processes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from dap.execution.resident import ResidentClient
from dap.execution.runner import execute_tasks
from dap.runtime.failures import InterruptedModelRequest, ModelRequestError
from tests.dap.test_episode_concurrency import concurrent_plan, wait_file
from tests.dap.test_scheduler import Reference, Scheduler


def test_model_failure_keeps_owner_on_subsequent_requests(tmp_path: Path) -> None:
    """A peer rejected after model failure reports the original episode."""
    import sys

    runtime = {'python': sys.executable, 'working_dir': str(Path.cwd()), 'env': {}}
    client = ResidentClient(runtime, 'tests.dap.test_episode_concurrency:ConcurrentFixture',
                            {}, 10, max_concurrency=2)
    try:
        with pytest.raises(ModelRequestError) as root:
            client.request('annotate', work={'episode': 1, 'unit_id': 'root', 'fail': True},
                           output=str(tmp_path / 'root'))
        assert root.value.owner == 'root'
        with pytest.raises(InterruptedModelRequest) as peer:
            client.request('annotate', work={'episode': 2, 'unit_id': 'peer'},
                           output=str(tmp_path / 'peer'))
        assert peer.value.owner == 'root'
        assert 'injected episode failure' in peer.value.detail
    finally:
        client.terminate()


def test_close_does_not_wait_for_occupied_request_slot(tmp_path: Path) -> None:
    """A hung annotate cannot prevent the parent from terminating its child."""
    import sys

    runtime = {'python': sys.executable, 'working_dir': str(Path.cwd()), 'env': {}}
    client = ResidentClient(runtime, 'tests.dap.test_episode_concurrency:ConcurrentFixture', {}, 30)
    with ThreadPoolExecutor(max_workers=2) as pool:
        request = pool.submit(client.request, 'annotate',
                              work={'episode': 1, 'block': True}, output=str(tmp_path / 'blocked'))
        try:
            wait_file(tmp_path / 'blocked/started')
            pool.submit(client.close).result(timeout=5)
            with pytest.raises(RuntimeError, match='exited|terminated'):
                request.result(timeout=5)
        finally:
            client.terminate()


def test_interrupted_peer_does_not_consume_its_retry_budget(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted peer can arrive before the root's Ray error response."""
    scheduler = Scheduler(monkeypatch)
    plan = concurrent_plan(run_config)
    plan['plan_id'] = 'ownership-regression'
    run_config['execution'].update(max_attempts=1, continue_on_error=True)
    original_get = scheduler.get
    original_wait = scheduler.wait
    injected = False

    def wait(refs: list[Reference], *args: Any, **kwargs: Any) -> Any:
        """Observe the second episode first on the failed actor."""
        if not injected and len(refs) > 1:
            refs = [refs[1], refs[0], *refs[2:]]
        return original_wait(refs, *args, **kwargs)

    def get(ref: Reference, **kwargs: Any) -> None:
        """Report root ownership through the same attribute used by Ray."""
        nonlocal injected
        if ref.task is not None and ref.task['unit_id'] == 'unit-1' and not injected:
            injected = True
            error = scheduler.ray.exceptions.RayError('interrupted peer')
            error.cause = InterruptedModelRequest('shared model failed', 'unit-0', 'root OOM')
            raise error
        return original_get(ref, **kwargs)

    monkeypatch.setattr(scheduler.ray, 'get', get)
    monkeypatch.setattr(scheduler.ray, 'wait', wait)
    assert execute_tasks(plan, object) == (5, 0)
    assert sorted(scheduler.completed) == [f'unit-{index}' for index in range(1, 6)]
    from dap.execution.plan import output_store

    failures = list(output_store(run_config).list('_failures/ownership-regression'))
    assert failures == ['_failures/ownership-regression/unit-0.json']
    assert not scheduler.live


def test_timeout_identifies_root_before_waking_peer(tmp_path: Path) -> None:
    """The first request's deadline must not charge its interrupted peer."""
    import sys

    runtime = {'python': sys.executable, 'working_dir': str(Path.cwd()), 'env': {}}
    client = ResidentClient(runtime, 'tests.dap.test_episode_concurrency:ConcurrentFixture',
                            {}, 10, max_concurrency=2)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            client.timeout = 2
            root = pool.submit(client.request, 'annotate',
                work={'episode': 0, 'unit_id': 'root', 'block': True}, output=str(tmp_path / 'root'))
            wait_file(tmp_path / 'root/started')
            client.timeout = 8
            peer = pool.submit(client.request, 'annotate',
                work={'episode': 1, 'unit_id': 'peer', 'block': True}, output=str(tmp_path / 'peer'))
            wait_file(tmp_path / 'peer/started')
            with pytest.raises(TimeoutError, match='task timeout'):
                root.result(timeout=10)
            with pytest.raises(InterruptedModelRequest) as error:
                peer.result(timeout=10)
            assert error.value.owner == 'root'
            assert 'task timeout' in error.value.detail
    finally:
        client.terminate()
