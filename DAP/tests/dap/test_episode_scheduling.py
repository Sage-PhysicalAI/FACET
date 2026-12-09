"""Unified local execution and episode delivery, using real codecs and tables."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
from typing import Any
from unittest.mock import patch

import pytest

from dap.execution.plan import build_plan, output_store
from dap.execution.progress import plan_progress
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.storage.objects import ObjectStore
from tests.dap.fake_models import FixtureWorker
from tests.dap.test_feature_publication import add_camera
from tests.feature_helpers import feature_layout


def feature_config(config: dict[str, Any], root: Path, node: str) -> dict[str, Any]:
    """Configure real two-camera feature processing with deterministic inference."""
    feature_layout(root)
    add_camera(root)
    result = copy.deepcopy(config)
    result['nodes'][0].update(type=node, params={
        'model': 'fixture-model', 'patch_vq_model': 'fixture-vq',
        'model_revision': 'fixture-v1', 'patch_vq_revision': 'vq-v1',
        'input_size': 224, 'sample_fps': 2.0, 'sample_all_frames': True, 'batch_size': 1,
        'rows_per_part': 1, 'prefetch_batches': 1} if node == 'dinov2' else {
        'model': 'fixture-model', 'patch_vq_model': 'fixture-vq',
        'model_revision': 'fixture-v1', 'patch_vq_revision': 'vq-v1',
        'input_size': 224, 'sample_fps': 10.0, 'batch_size': 1, 'rows_per_part': 1, 'prefetch_batches': 1})
    return result


@pytest.mark.parametrize('node', ['dinov2', 'clip'])
def test_feature_episode_camera_publication_and_cache_loss(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """Independent cameras wait for a complete shard and recover from native rows."""
    config = feature_config(run_config, lerobot_root, node)
    plan = build_plan(config)
    assert len(plan['tasks']) == 4
    assert all(task['kind'] == 'episode_camera' and len(task['episodes']) == 1
               and task['cameras'] == [task['camera']] for task in plan['tasks'])
    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
        'tests.feature_helpers:' + ('FeatureFixture' if node == 'dinov2' else 'ClipFixture'),
        plan['tasks'][0]['params'], 60)
    try:
        for index, task in enumerate(plan['tasks']):
            worker.execute(task)
            if index < 3:
                assert assemble_catalog(config, plan['catalogs'][0])['published_units'] == 0
        assert plan_progress(plan)['completed_episodes'] == 0
        assert assemble_catalog(config, plan['catalogs'][0])['published_units'] == 4
    finally:
        worker.close()
    assert plan_progress(plan)['completed_episodes'] == 2
    results = Path(config['output']['root_uri'])
    assert {path.name for path in results.glob('_dap*')} == {'_dap_delivery'}
    shutil.rmtree(output_store(config).root)
    assert plan_progress(plan)['completed_episodes'] == 2


@pytest.mark.parametrize('node', ['optical_flow', 'depth'])
def test_video_episode_tasks_assemble_before_native_completion(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """Real encoding/concatenation preserves episode spans across shared video files."""
    add_camera(lerobot_root)
    config = copy.deepcopy(run_config)
    if node == 'depth':
        config['nodes'][0].update(type='depth', params={'model_revision': 'fixture'})
    plan = build_plan(config)
    assert len(plan['tasks']) == 2
    worker = FixtureWorker(config, config['nodes'][0])
    try:
        for index, task in enumerate(plan['tasks']):
            worker.execute(task)
            assert assemble_catalog(config, plan['catalogs'][0])['published_units'] == index + 1
        assemble_catalog(config, plan['catalogs'][0])
    finally:
        worker.close()
    assert plan_progress(plan)['completed_episodes'] == 2
    from dap.outputs.coverage import task_outputs

    results = ObjectStore(config['output']['root_uri'])
    logical = task_outputs(plan['tasks'][0])[0]
    results.delete(logical, expected=results.stat(logical).etag)
    progress = plan_progress(plan)
    assert progress['completed_episodes'] == 0
    assert progress['published'] == 1
    assert progress['accepted'] == 1
    assert progress['pending_inference'] == 1


def test_local_metadata_lookup_never_reads_remote(run_config: dict[str, Any]) -> None:
    """Looking up delivered metadata never reads the remote destination."""
    store = output_store(run_config)
    with patch.object(store.destination, 'read', side_effect=AssertionError('remote read')):
        assert store.metadata_delivery('missing', 'native/meta/info.json') is None


@pytest.mark.parametrize('node', ['normal', 'edge'])
def test_normal_edge_episode_fragments_and_missing_camera(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """Real source-file concatenation preserves every selected camera episode."""
    from dap.registry import NODES
    from dap.outputs.coverage import task_outputs
    from dap.media.video import probe

    add_camera(lerobot_root)
    config = copy.deepcopy(run_config)
    spec = NODES[node]
    config['nodes'][0].update(type=node, params={**spec.defaults, **{key: 'fixture' for key in spec.required}})
    plan = build_plan(config)
    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
        f'tests.dap.fake_models:{node.title()}Fixture', plan['tasks'][0]['params'], 60)
    try:
        for task in plan['tasks']:
            worker.execute(task)
        assemble_catalog(config, plan['catalogs'][0])
    finally:
        worker.close()
    assert plan_progress(plan)['completed_episodes'] == 2
    logical = task_outputs(plan['tasks'][0])[0]
    public = Path(config['output']['root_uri'])
    assert probe(public / logical)['frames'] == 6
    shutil.rmtree(output_store(config).root)
    assert plan_progress(plan)['completed_episodes'] == 2
    (public / logical).unlink()
    assert plan_progress(plan)['completed_episodes'] == 0


def test_progress_writes_selected_episode_manifest(run_config: dict[str, Any], tmp_path: Path) -> None:
    """The report contains the exact selection and does not overwrite an old audit."""
    import json

    run_config['selection']['episodes'] = [1]
    plan = build_plan(run_config)
    target = tmp_path / 'audit/episodes.jsonl'
    progress = plan_progress(plan, episode_output=target)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert progress['total_episodes'] == 2
    assert rows == [{'node_id': plan['tasks'][0]['node_id'], 'dataset_key': 'task/schema=one',
                     'episode_index': index, 'source_dataset': plan['tasks'][0]['dataset_uri'],
                     'cameras': ['observation.images.top'], 'status': 'pending'} for index in [0, 1]]
    with pytest.raises(FileExistsError):
        plan_progress(plan, episode_output=target)
