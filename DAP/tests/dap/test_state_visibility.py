"""Shared-state probes must not deserialize the annotation plan on each host."""
from typing import Any
from unittest.mock import MagicMock

import pytest

from dap.execution.plan import build_plan, output_store
from dap.execution.runner import check_state_visibility, run_plan


def test_run_plan_uses_small_visibility_record(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture the real submitted probe and verify it contains no task payload."""
    import ray
    from dap.execution import runner

    plan = build_plan(run_config)
    state = output_store(run_config)
    observed = []

    def submit(config: dict[str, Any], key: str, plan_id: str) -> str:
        """Run the scheduled probe synchronously and inspect its payload."""
        assert key.startswith('_checks/')
        assert len(state.read(key)) < 256
        assert state.read_json(key) == {'plan_id': plan_id}
        check_state_visibility(config, key, plan_id)
        observed.append(key)
        return key

    remote = MagicMock()
    remote.options.return_value.remote.side_effect = submit
    monkeypatch.setattr(ray, 'is_initialized', lambda: True)
    monkeypatch.setattr(ray, 'remote', lambda **kwargs: lambda function: remote)
    monkeypatch.setattr(ray, 'nodes', lambda: [{'NodeID': '11' * 28, 'Alive': True}, {'NodeID': '22' * 28, 'Alive': True}])
    monkeypatch.setattr(ray, 'get', lambda refs, timeout: None)
    monkeypatch.setattr(runner, 'execute_tasks', lambda *args: (0, 0))
    run_plan(plan)
    assert len(observed) == 2 and len(set(observed)) == 1
    assert not list(state.list('_checks'))


def test_visibility_rejects_missing_or_wrong_state(run_config: dict[str, Any]) -> None:
    """Using a small probe preserves missing-mount and wrong-content failures."""
    state = output_store(run_config)
    with pytest.raises(RuntimeError, match='not shared'):
        check_state_visibility(run_config, '_checks/missing.json', 'expected')
    state.write_json('_checks/wrong.json', {'plan_id': 'other'})
    with pytest.raises(ValueError, match='different execution-state'):
        check_state_visibility(run_config, '_checks/wrong.json', 'expected')
