"""Episode admission is independent of model batching and file execution."""
from pathlib import Path
from typing import Any

import pytest
import yaml

from dap.config import resolve_run
from dap.registry import NODES


@pytest.mark.parametrize('name', list(NODES))
@pytest.mark.parametrize('limit', [1, 2, 4])
def test_episode_nodes_accept_worker_overlap(run_yaml: Path, name: str, limit: int) -> None:
    """Every registered pipeline has an explicit episode execution path."""
    spec = NODES[name]
    params: dict[str, Any] = {key: 'fixture' for key in spec.required}
    if name == 'keyframe':
        params.update(primary_camera='observation.images.top')
    if name == 'robot_camera_calibration':
        params.update(scene='scene.xml', mesh_dir='meshes', calibration_json='camera.json')
    node = {'schema_version': 1, 'type': name, 'runtime': 'cpu_fixture',
            'resources': {'num_cpus': 1, 'num_gpus': 0}, 'params': params,
            'max_in_flight_per_worker': limit}
    if name == 'keyframe':
        node['resources']['num_gpus'] = 2
    if spec.work_kind == 'video_file':
        node['video_task_granularity'] = 'episode'
    (run_yaml.parent / 'flow.yaml').write_text(yaml.safe_dump(node))
    actual = resolve_run(run_yaml)['nodes'][0]
    assert actual['max_in_flight_per_worker'] == limit
    assert 'max_in_flight_per_worker' not in actual['params']


@pytest.mark.parametrize('name', [name for name, spec in NODES.items() if spec.work_kind == 'video_file'])
@pytest.mark.parametrize('explicit', [False, True])
def test_file_tasks_reject_overlap(run_yaml: Path, name: str, explicit: bool) -> None:
    """A default or explicit file task cannot share episode slots."""
    spec = NODES[name]
    node = {'schema_version': 1, 'type': name, 'runtime': 'cpu_fixture',
            'params': {key: 'fixture' for key in spec.required}, 'max_in_flight_per_worker': 2}
    if explicit:
        node['video_task_granularity'] = 'file'
    (run_yaml.parent / 'flow.yaml').write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match='file|File'):
        resolve_run(run_yaml)


def test_video_granularity_is_not_an_algorithm_parameter(run_yaml: Path) -> None:
    """Only video nodes accept the scheduling selector at the node boundary."""
    node = yaml.safe_load((run_yaml.parent / 'flow.yaml').read_text())
    node.update(type='instance_segmentation', params={'model_revision': 'fixture'}, video_task_granularity='episode')
    (run_yaml.parent / 'flow.yaml').write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match='video_task_granularity'):
        resolve_run(run_yaml)
