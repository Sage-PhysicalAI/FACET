"""Keep multi-GPU admission scoped to native Flora keyframe workers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from dap.config import resolve_run
from dap.execution.runner import execute_tasks
from tests.dap.test_scheduler import Scheduler


@pytest.mark.parametrize('gpus', [2, 3, 4, 8])
def test_native_keyframe_accepts_configured_worker_gpu_count(run_yaml: Path, gpus: int) -> None:
    """GPU count is per worker and is not fixed to a two-card deployment."""
    path = run_yaml.parent / 'flow.yaml'
    node = yaml.safe_load(path.read_text())
    node.update(type='keyframe', max_workers=32 // gpus,
        resources={'num_cpus': 4, 'num_gpus': gpus}, params={
            'primary_camera': 'observation.images.top', 'model_revision': 'fixture'})
    path.write_text(yaml.safe_dump(node))

    config = resolve_run(run_yaml)

    assert config['nodes'][0]['resources']['num_gpus'] == gpus
    assert config['nodes'][0]['max_workers'] == 32 // gpus


@pytest.mark.parametrize('gpus', [0, 1])
def test_native_flora_requires_separate_model_allocations(run_yaml: Path, gpus: int) -> None:
    """The two resident roles must not silently share the same GPU."""
    path = run_yaml.parent / 'flow.yaml'
    node = yaml.safe_load(path.read_text())
    node.update(type='keyframe', resources={'num_gpus': gpus}, params={
        'primary_camera': 'observation.images.top', 'model_revision': 'fixture'})
    path.write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match='num_gpus >= 2'):
        resolve_run(run_yaml)


@pytest.mark.parametrize('pipeline', ['optical_flow', 'depth', 'normal', 'edge'])
def test_other_modes_keep_single_gpu_restriction(run_yaml: Path, pipeline: str) -> None:
    """Multi-GPU keyframe cannot relax resource checks for unrelated nodes or API mode."""
    from dap.registry import NODES

    path = run_yaml.parent / 'flow.yaml'
    params = {name: 'fixture' for name in NODES[pipeline].required}
    if pipeline == 'keyframe':
        params['primary_camera'] = 'observation.images.top'
    if pipeline == 'normal':
        params.update(focal=1.)
    node = {'schema_version': 1, 'type': pipeline, 'runtime': 'cpu_fixture',
            'resources': {'num_cpus': 4, 'num_gpus': 2}, 'params': params}
    path.write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match='at most 1 GPUs per worker'):
        resolve_run(run_yaml)


@pytest.mark.parametrize('gpus', [2, 4])
def test_32_gpus_admit_exact_worker_ratio(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, gpus: int,
) -> None:
    """Ray requests honor per-worker GPU counts with bounded concurrency on 32 cards."""
    scheduler = Scheduler(monkeypatch, 32)
    scheduler.hosts[0]['Resources']['CPU'] = 128
    workers = 32 // gpus
    node = {'id': 'keyframe', 'type': 'keyframe', 'runtime': 'cpu_fixture',
            'resources': {'num_cpus': 4, 'num_gpus': gpus}, 'max_workers': workers}
    run_config['nodes'] = [node]
    run_config['execution'].update(node_order=['keyframe'], max_parallel_nodes=1, max_in_flight=32)
    plan = {'config': run_config, 'tasks': [{'node_id': 'keyframe', 'node': 'keyframe',
        'unit_id': f'keyframe-{index}', 'signature': 'fixture'} for index in range(32)]}

    assert execute_tasks(plan, object) == (32, 0)

    assert scheduler.reservations[0]['keyframe'] == workers
    assert all(actor.options['num_gpus'] == gpus for actor in scheduler.created)
    assert not scheduler.live
