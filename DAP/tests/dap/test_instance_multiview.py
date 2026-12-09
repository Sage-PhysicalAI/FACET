"""Episode scheduling retains independent camera recovery and native publication."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pyarrow.parquet as pq
import pytest

from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.execution.progress import plan_progress
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from tests.dap.test_instance_files import configure
from tests.instance_segmentation.file_fixture import InstanceFileFixture


@pytest.mark.parametrize('right_visibility', ['absent', 'uncertain'])
def test_joint_episode_recovers_inventory_and_completed_camera(
    run_config: dict[str, Any], lerobot_root: Path, monkeypatch: pytest.MonkeyPatch,
    right_visibility: str,
) -> None:
    """Retry a failed second camera without repeating VLM or the first camera."""
    config = configure(run_config, lerobot_root)
    config['selection']['episodes'] = [0]
    config['nodes'][0]['params'].update(task_granularity='episode', VLM_NUM_FRAMES=9, VLM_MAX_OBJECTS=4)
    plan = build_plan(config)
    assert len(plan['tasks']) == 1
    task = plan['tasks'][0]
    assert task['kind'] == 'episode' and task['camera'] is None
    assert len(task['camera_tasks']) == 2
    assert set(task['files']) == {key for child in task['camera_tasks'] for key in child['files']}
    cameras = task['cameras']
    calls = []
    should_fail = [True]

    def factory(runtime: dict[str, Any], implementation: str, params: dict[str, Any],
                timeout: int, **kwargs: Any) -> Mock:
        """Run real camera decoding and serialization behind a fake model process."""
        fixture = InstanceFileFixture()
        fixture.setup(params)

        def request(operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
            """Replace VLM generation and model inference while retaining stage storage."""
            if work.get('instance_phase') == 'inventory':
                calls.append('vlm')
                writer = ArtifactWriter(Path(output))
                writer.path('joint_inventory.json').write_text(json.dumps({
                    'schema': 'anno_multiview_inventory', 'cameras': cameras,
                    'objects': [{'name': 'cup', 'visibility': {cameras[0]: 'visible', cameras[1]: right_visibility}}],
                }))
                return [{'path': 'joint_inventory.json', 'quality_status': 'passed'}]
            calls.append(work['camera'])
            if work['camera'] == cameras[1] and should_fail[0]:
                should_fail[0] = False
                raise RuntimeError('synthetic second camera failure')
            return fixture.annotate(work, ArtifactWriter(Path(output)))

        client = Mock()
        client.request.side_effect = request
        client.hello = {'python': 'fixture'}
        return client

    monkeypatch.setattr('dap.execution.worker.ResidentClient', factory)
    instance = Worker(config, config['nodes'][0])
    with pytest.raises(RuntimeError, match='second camera failure'):
        instance.execute(task)
    assert calls == ['vlm', *cameras]
    assert plan_progress(plan)['accepted'] == 0
    receipt = instance.execute(task)
    assert receipt['camera'] is None and receipt['cameras'] == cameras
    assert calls == ['vlm', *cameras, cameras[1]]
    assert plan_progress(plan)['accepted'] == 1
    with patch('dap.annotations.instance_segmentation.file_output.prepare_episode', side_effect=RuntimeError('CPU failed')), \
            patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
                  side_effect=lambda **kwargs: ThreadPoolExecutor(max_workers=1)):
        with pytest.raises(RuntimeError, match='CPU failed'):
            assemble_catalog(config, plan['catalogs'][0])
    result = assemble_catalog(config, plan['catalogs'][0])
    assert result['status'] == 'published'
    progress = plan_progress(plan)
    assert progress['published'] == progress['total'] == progress['completed_episodes'] == 1
    output = Path(config['output']['root_uri']) / 'instance_segmentation/task/schema=one'
    table = pq.ParquetFile(output / task['data_paths'][0]).read()
    first = table[cameras[0].replace('.images.', '.instance_segmentation.')].to_pylist()
    second = table[cameras[1].replace('.images.', '.instance_segmentation.')].to_pylist()
    assert any(first)
    assert bool(second[0]) is (right_visibility != 'absent')
    payload = json.loads((output / f'tasks/{cameras[0]}/episode_000000.json').read_text())
    assert payload['joint_inventory']['objects'][0]['visibility'][cameras[1]] == right_visibility
    assert instance.execute(task) == receipt
    assert calls == ['vlm', *cameras, cameras[1]]
    instance.close()


def test_joint_plan_schedules_episodes_and_keeps_file_dependencies(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Multi-episode plans schedule independent GPU tasks while publishing complete files."""
    config = configure(run_config, lerobot_root)
    config['nodes'][0]['params']['task_granularity'] = 'episode'
    plan = build_plan(config)
    assert len(plan['tasks']) == 2
    assert all(task['kind'] == 'episode' and len(task['camera_tasks']) == 2 for task in plan['tasks'])
    group = plan['catalogs'][0]['file_groups'][0]
    assert set(group['episode_units']) == {task['unit_id'] for task in plan['tasks']}
    assert set(group['members']) == {camera['unit_id'] for task in plan['tasks'] for camera in task['camera_tasks']}
    assert len(group['members']) == 4
    assert set(plan['catalogs'][0]['publication_groups'][0]) == set(group['episode_units'])


def test_domain_prompt_keeps_independent_camera_tasks(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """A configured inventory prompt changes identities but keeps camera tasks and no joint parent."""
    config = configure(run_config, lerobot_root)
    config['nodes'][0]['params'].update(inventory_prompt='List the visible, movable objects.', VLM_MAX_OBJECTS=5)
    config['selection']['episodes'] = [0]
    plan = build_plan(config)
    assert len(plan['tasks']) == 2
    assert all(task['kind'] == 'episode_camera' and task['camera'] for task in plan['tasks'])
    assert all('camera_tasks' not in task for task in plan['tasks'])
    assert all(task['params']['VLM_NUM_FRAMES'] == 12 for task in plan['tasks'])
    assert all(task['params']['VLM_MAX_OBJECTS'] == 5 for task in plan['tasks'])
    assert all(task['params']['inventory_prompt'] for task in plan['tasks'])
