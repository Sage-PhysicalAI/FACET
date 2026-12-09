"""All episode tasks use typed metadata captured during planning, without rereads."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, BinaryIO
from unittest.mock import patch

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from dap.contracts import ObjectRef
from dap.execution.plan import build_plan, source_store
from dap.execution.serialization import compact_plan, expand_plan
from dap.registry import NODES, definition
from dap.storage.episode import prepare_episode_inputs


def episode_config(config: dict[str, Any], dataset: Path, node_type: str) -> dict[str, Any]:
    """Select episode execution for each public node with synthetic source metadata."""
    if node_type == 'robot_camera_calibration':
        from tests.dap.test_calibration_files import configure

        return configure(config, dataset, 'yam_json')
    result = copy.deepcopy(config)
    spec = definition(node_type)
    params = dict(spec.defaults)
    if node_type == 'keyframe':
        params.update(primary_camera='observation.images.top', camera_keys=[])
    result['nodes'][0].update(type=node_type, params=params)
    if node_type in {'depth', 'normal', 'edge', 'optical_flow'}:
        result['nodes'][0]['video_task_granularity'] = 'episode'
    if node_type in {'clip', 'dinov2'}:
        pq.write_table(pa.table({'task_index': [0], 'task': ['move cup']}), dataset / 'meta/tasks.parquet')
    return result


@pytest.mark.parametrize('node_type', list(NODES))
def test_all_episode_nodes_prepare_metadata_without_source_reads(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path, node_type: str,
) -> None:
    """The common boundary preserves original types while skipping source episode files."""
    config = episode_config(run_config, lerobot_root, node_type)
    path = next((lerobot_root / 'meta/episodes').rglob('*.parquet'))
    table = pq.ParquetFile(path).read()
    table = table.append_column('nullable_label', pa.array([None] * len(table), type=pa.string()))
    table = table.append_column('small_integer', pa.array(range(len(table)), type=pa.int32()))
    table = table.append_column('stats/action/mean', pa.array([[1.0, 2.0]] * len(table)))
    table = table.replace_schema_metadata({b'custom': b'preserved'})
    pq.write_table(table, path)
    plan = build_plan(config)
    work = plan['tasks'][0]
    assert work['kind'] in {'episode', 'episode_camera'}
    assert 'episode_metadata' in work
    store = source_store(config, work['dataset_uri'])
    download, open_reader = store.download, store.open_reader

    def no_metadata_download(reference: ObjectRef, destination: Path) -> None:
        """Reject the full-object fallback as well as ordinary metadata staging."""
        assert not reference.key.startswith('meta/episodes/')
        download(reference, destination)

    def no_metadata_read(reference: ObjectRef) -> BinaryIO:
        """Permit data and sidecar range reads but forbid repeated metadata decoding."""
        assert not reference.key.startswith('meta/episodes/')
        return open_reader(reference)

    with patch.object(store, 'download', side_effect=no_metadata_download), \
            patch.object(store, 'open_reader', side_effect=no_metadata_read):
        with prepare_episode_inputs(store, work, tmp_path / 'prepared'):
            actual = pq.ParquetFile(tmp_path / 'prepared' / work['episodes'][0]['metadata_file']).read()
    expected = table.drop(['stats/action/mean']).filter(pc.equal(table['episode_index'], work['episodes'][0]['episode_index']))
    assert actual.equals(expected, check_metadata=True)
    assert work['files'][work['episodes'][0]['metadata_file']]['key'] == work['episodes'][0]['metadata_file']


def test_file_tasks_do_not_receive_episode_metadata_snapshots(run_config: dict[str, Any]) -> None:
    """The existing whole-file path and compact schema remain unchanged."""
    plan = build_plan(run_config)
    assert all(task['kind'] == 'video_file' and 'episode_metadata' not in task for task in plan['tasks'])
    assert all('episode_metadata' not in catalog for catalog in plan['catalogs'])
    assert compact_plan(plan)['schema_version'] == 1


def test_snapshot_schema_is_deduplicated_and_survives_plan_roundtrip(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Typed metadata is stored once per file, including nested camera task payloads."""
    from tests.dap.test_instance_files import configure

    config = configure(run_config, lerobot_root)
    config['nodes'][0]['params']['task_granularity'] = 'episode'
    plan = build_plan(config)
    frozen = compact_plan(plan)
    assert frozen['schema_version'] == 1
    assert len(frozen['shared']['episode_metadata']) == 1
    restored = expand_plan(json.loads(json.dumps(frozen)))
    assert restored['tasks'] == plan['tasks']
    first = restored['tasks'][0]
    key = first['episodes'][0]['metadata_file']
    assert first['episode_metadata'][key] is first['camera_tasks'][0]['episode_metadata'][key]
    assert first['episode_metadata'][key] is restored['catalogs'][0]['episode_metadata'][key]


def test_missing_snapshot_requires_a_new_plan_instead_of_remote_fallback(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Legacy payloads cannot silently restore costly per-task metadata downloads."""
    config = episode_config(run_config, lerobot_root, 'depth')
    work = build_plan(config)['tasks'][0]
    work.pop('episode_metadata', None)
    with pytest.raises(ValueError, match='[Rr]egenerate|[Rr]eplan'):
        with prepare_episode_inputs(source_store(config, work['dataset_uri']), work, tmp_path / 'prepared'):
            pytest.fail('A schema-less legacy plan cannot execute')


def test_planning_projects_metadata_with_pinned_s3_ranges(lerobot_root: Path, tmp_path: Path) -> None:
    """Statistics bytes need not be downloaded while preparing typed episode inputs."""
    import numpy as np

    from dap.lerobot.reader import read_dataset
    from tests.dap.test_episode_inputs import remote_store

    key = 'meta/episodes/chunk-000/file-000.parquet'
    table = pq.ParquetFile(lerobot_root / key).read()
    generator = np.random.default_rng(7)
    table = table.append_column('stats/unused', pa.array([generator.bytes(512 * 1024) for _ in range(len(table))]))
    path = tmp_path / 'large.parquet'
    pq.write_table(table, path, compression=None)
    payload = path.read_bytes()
    store = remote_store(payload)
    reference = ObjectRef(key, 'version', len(payload))
    info = json.loads((lerobot_root / 'meta/info.json').read_text())
    with patch.object(store, 'list', return_value=iter([key])), patch.object(store, 'stat', return_value=reference):
        layout = read_dataset(store, info, include_statistics=False, should_capture_episode_schemas=True)
    assert layout['episode_metadata'][key]['source']['etag'] == 'version'
    assert 'stats/unused' not in layout['episodes'][0]['metadata_row']
    received = sum(int(call.kwargs['Range'].split('-')[1]) - int(call.kwargs['Range'].split('=')[1].split('-')[0]) + 1
                   for call in store.client.get_object.call_args_list)
    assert received < len(payload) / 4


def test_snapshot_version_mismatch_is_rejected(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """A typed metadata row cannot be paired with another source file version."""
    config = episode_config(run_config, lerobot_root, 'depth')
    work = build_plan(config)['tasks'][0]
    key = work['episodes'][0]['metadata_file']
    work['episode_metadata'][key]['source']['etag'] = 'another-version'
    with pytest.raises(ValueError, match='source version differs'):
        with prepare_episode_inputs(source_store(config, work['dataset_uri']), work, tmp_path / 'prepared'):
            pytest.fail('Mismatched metadata cannot reach inference')


def test_mixed_plan_snapshots_do_not_modify_file_task_payloads(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """A mixed run keeps whole-file task identities and mappings separate."""
    config = copy.deepcopy(run_config)
    feature = copy.deepcopy(config['nodes'][0])
    feature.update(id='feature', type='clip', params=definition('clip').defaults)
    config['nodes'].append(feature)
    config['execution']['node_order'].append('feature')
    pq.write_table(pa.table({'task_index': [0], 'task': ['move cup']}), lerobot_root / 'meta/tasks.parquet')
    # Include the same optional task sidecar in both plans before comparing identities.
    baseline = build_plan(run_config)['tasks']
    mixed = build_plan(config)
    actual = [task for task in mixed['tasks'] if task['kind'] == 'video_file']
    assert actual == baseline
    assert all('episode_metadata' not in task for task in actual)
    assert all('episode_metadata' in task for task in mixed['tasks'] if task['kind'] == 'episode_camera')


def test_instance_cpu_reid_uses_snapshot_from_persisted_camera_receipt(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """GPU acceptance and subsequent CPU preparation work without source episode files."""
    from dap.annotations.instance_segmentation.camera_publication import _prepare_camera
    from tests.dap.test_instance_cameras import execute_camera
    from tests.dap.test_instance_files import configure

    config = configure(run_config, lerobot_root, is_reid=False)
    plan = build_plan(config)
    task = plan['tasks'][0]
    for key in task['episode_metadata']:
        (lerobot_root / key).unlink()
    receipt = execute_camera(config, task)
    # Round trip through JSON as the spawned CPU preparation stage does.
    receipt = json.loads(json.dumps(receipt))
    assert receipt['episode_metadata'] == task['episode_metadata']
    scratch = tmp_path / 'cpu-prepare'
    scratch.mkdir()
    prepared = _prepare_camera(config, plan['catalogs'][0], receipt, scratch)
    assert prepared['status'] == 'accepted'
    assert prepared['episode_metadata'] == receipt['episode_metadata']


def test_compact_snapshot_checksum_covers_source_and_schema(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Schema descriptors are immutable parts of the frozen plan checksum."""
    config = episode_config(run_config, lerobot_root, 'depth')
    frozen = compact_plan(build_plan(config))
    frozen['shared']['episode_metadata'][0]['arrow_schema'] = 'changed'
    with pytest.raises(ValueError, match='checksum mismatch'):
        expand_plan(frozen)
