"""Bound complete worker attempts independently from the model request limit."""

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any

import pytest

from dap.execution.worker import Worker


@pytest.mark.parametrize('limit', [1, 2, 4])
def test_worker_bounds_whole_attempt_and_releases_failed_slot(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, limit: int,
) -> None:
    """Staging through persistence stays bounded, including after an exception."""
    node = run_config['nodes'][0]
    node['max_in_flight_per_worker'] = limit
    worker = Worker(run_config, node)
    lock = threading.Lock()
    release = threading.Event()
    filled = threading.Event()
    active = 0
    peak = 0

    def attempt(task: dict[str, Any]) -> dict[str, Any]:
        """Stand in for the entire staged, inferred and persisted attempt."""
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == limit:
                filled.set()
        try:
            assert release.wait(timeout=10)
            if task['unit_id'] == 'failure':
                raise ValueError('injected persistence failure')
            return {"unit_id": task["unit_id"]}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(worker, '_execute', attempt)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker.execute, {'unit_id': 'failure' if i == 0 else str(i)})
                       for i in range(8)]
            try:
                assert filled.wait(timeout=10)
                with lock:
                    assert active == limit
            finally:
                release.set()
            with pytest.raises(ValueError, match='injected persistence failure'):
                futures[0].result(timeout=10)
            assert all(future.result(timeout=10) for future in futures[1:])
        assert peak == limit
        assert worker.execute({'unit_id': 'recovery'}) == {'unit_id': 'recovery'}
        assert active == 0
    finally:
        worker.close()


def test_peer_model_failure_does_not_hide_independent_storage_error(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed model request's output failure belongs to its own task."""
    worker = Worker(run_config, run_config['nodes'][0])
    worker.resident_failed = True
    worker.failure_owner = 'other-episode'

    def persist(task: dict[str, Any]) -> dict[str, Any]:
        """Simulate an independent output failure after a peer model error."""
        raise OSError('injected output storage failure')

    monkeypatch.setattr(worker, '_execute', persist)
    try:
        with pytest.raises(OSError, match='injected output storage failure'):
            worker.execute({'unit_id': 'this-episode'})
    finally:
        worker.close()
