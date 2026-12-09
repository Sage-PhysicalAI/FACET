"""Require an explicit keyframe view without narrowing other annotation nodes."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from dap.config import resolve_run
from dap.execution.plan import build_plan
from dap.execution.progress import plan_progress
from dap.registry import NODES
from tests.dap.test_feature_publication import add_camera


@pytest.fixture
def keyframe_run(run_yaml: Path, lerobot_root: Path) -> Path:
    """Configure a two-camera source and a primary-view keyframe node."""
    add_camera(lerobot_root)
    node_path = run_yaml.parent / 'flow.yaml'
    node = yaml.safe_load(node_path.read_text())
    node.update(type='keyframe', resources={'num_cpus': 1, 'num_gpus': 2},
                params={'primary_camera': 'observation.images.top', 'model_revision': 'fixture-v1'})
    node_path.write_text(yaml.safe_dump(node))
    return run_yaml


@pytest.mark.parametrize('camera', ['observation.images.top', 'observation.images.wrist'])
def test_keyframe_plans_only_configured_primary_camera(keyframe_run: Path, camera: str) -> None:
    """Both episodes use only the requested view, including its pinned video."""
    node_path = keyframe_run.parent / 'flow.yaml'
    node = yaml.safe_load(node_path.read_text())
    node['params']['primary_camera'] = camera
    node_path.write_text(yaml.safe_dump(node))

    plan = build_plan(resolve_run(keyframe_run))

    assert len(plan['tasks']) == 2
    assert {task['camera'] for task in plan['tasks']} == {camera}
    assert {task['episodes'][0]['episode_index'] for task in plan['tasks']} == {0, 1}
    for task in plan['tasks']:
        assert task['params']['primary_camera'] == camera
        videos = [path for path in task['files'] if path.startswith('videos/')]
        assert videos and all(path.startswith('videos/' + camera + '/') for path in videos)


def test_keyframe_requires_explicit_primary_camera(keyframe_run: Path) -> None:
    """Legacy configuration must fail instead of silently selecting every view."""
    node_path = keyframe_run.parent / 'flow.yaml'
    node = yaml.safe_load(node_path.read_text())
    del node['params']['primary_camera']
    node_path.write_text(yaml.safe_dump(node))

    with pytest.raises(ValueError, match='primary_camera'):
        resolve_run(keyframe_run)


@pytest.mark.parametrize('camera', [None, 1, ['observation.images.top'], '', 'top',
                                   'observation.images.', 'observation.images.top.extra'])
def test_keyframe_rejects_invalid_primary_camera(
    keyframe_run: Path, camera: str | int | list[str] | None,
) -> None:
    """The external parameter must identify one complete RGB feature key."""
    node_path = keyframe_run.parent / 'flow.yaml'
    node = yaml.safe_load(node_path.read_text())
    node['params']['primary_camera'] = camera
    node_path.write_text(yaml.safe_dump(node))

    with pytest.raises(ValueError, match='primary_camera'):
        resolve_run(keyframe_run)


def test_keyframe_rejects_missing_primary_view(keyframe_run: Path) -> None:
    """A validly named but absent camera must fail during planning."""
    config = resolve_run(keyframe_run)
    config['nodes'][0]['params']['primary_camera'] = 'observation.images.missing'

    with pytest.raises(ValueError, match='primary_camera.*missing'):
        build_plan(config)


def test_keyframe_rejects_excluded_primary_view(keyframe_run: Path) -> None:
    """Run camera selection cannot silently replace the configured main view."""
    config = resolve_run(keyframe_run)
    config['selection']['cameras'] = ['observation.images.wrist']

    with pytest.raises(ValueError, match='primary_camera.*top'):
        build_plan(config)


def test_primary_camera_does_not_filter_other_nodes(keyframe_run: Path) -> None:
    """A mixed run keeps both optical-flow views alongside one keyframe view."""
    config = resolve_run(keyframe_run)
    flow = copy.deepcopy(config['nodes'][0])
    flow.update(id='optical_flow', type='optical_flow',
                params={'model': 'fixture-model', 'model_revision': 'fixture-v1'})
    config['nodes'].append(flow)
    config['execution']['node_order'].append('optical_flow')

    plan = build_plan(config)

    assert {task['camera'] for task in plan['tasks'] if task['node'] == 'keyframe'} == {'observation.images.top'}
    assert {task['camera'] for task in plan['tasks'] if task['node'] == 'optical_flow'} == {
        'observation.images.top', 'observation.images.wrist'}


def test_keyframe_template_declares_primary_camera() -> None:
    """The shipped template names a valid primary view and reserves two GPUs per worker."""
    root = Path(__file__).resolve().parents[2]
    node = yaml.safe_load((root / 'configs/nodes/keyframe.yaml').read_text())

    NODES['keyframe'].validate(node['params'])

    assert node['params']['primary_camera'] == 'observation.images.top'
    assert node['params']['camera_keys'] == []
    assert node['resources']['num_gpus'] >= 2





@pytest.mark.parametrize('camera', ['observation.images.top', 'observation.images.wrist'])
def test_primary_view_completes_episode_without_other_views(
    keyframe_run: Path, tmp_path: Path, camera: str,
) -> None:
    """Completion audits only the configured view, even for multi-camera data."""
    config = resolve_run(keyframe_run)
    config['nodes'][0]['params']['primary_camera'] = camera
    plan = build_plan(config)
    published = {task['unit_id'] for task in plan['tasks'] if task['episodes'][0]['episode_index'] == 0}
    episode_output = tmp_path / 'episode-progress.jsonl'
    progress = plan_progress(plan, episode_output=episode_output, published=published)

    assert progress['total_episodes'] == 2
    assert progress['completed_episodes'] == 1
    assert progress['pending_episodes'] == 1
    records = [json.loads(line) for line in episode_output.read_text().splitlines()]
    assert all(record['cameras'] == [camera] for record in records)
    assert {record['episode_index']: record['status'] for record in records} == {0: 'complete', 1: 'pending'}
