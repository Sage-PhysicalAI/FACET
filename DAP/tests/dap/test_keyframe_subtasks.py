"""Native Flora pins all views and aggregates episode parts into one leaf file."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.keyframe.native_input import NativeEpisodeInput
from dap.annotations.keyframe.subtasks import write_subtasks
from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.registry import NODES


@pytest.fixture(params=[0, 1000])
def native_plan(run_config: dict[str, Any], lerobot_root: Path, request: pytest.FixtureRequest) -> dict[str, Any]:
    """Create three independently indexed videos sharing two short episodes."""
    cameras = ['observation.images.top', 'observation.images.left', 'observation.images.right']
    info_path = lerobot_root / 'meta/info.json'
    info = json.loads(info_path.read_text())
    metadata_path = lerobot_root / 'meta/episodes/chunk-000/file-000.parquet'
    metadata = pq.ParquetFile(metadata_path).read().to_pylist()
    for camera in cameras:
        info['features'][camera] = copy.deepcopy(info['features'][cameras[0]])
        video = lerobot_root / f'videos/{camera}/chunk-001/file-007.mp4'
        if camera != cameras[0]:
            video.parent.mkdir(parents=True)
            video.write_bytes((lerobot_root / f'videos/{cameras[0]}/chunk-001/file-007.mp4').read_bytes())
            for row in metadata:
                row.update({key.replace(cameras[0], camera): value for key, value in list(row.items()) if cameras[0] in key})
        rows = [{'episode_index': i // 3, 'video_frame_index': i, 'video_timestamp': i / 10,
                 'source_timestamp_nanosecond': i * 100_000_000,
                 'mapping_status': 'confirmed_content'} for i in range(6)]
        pq.write_table(pa.Table.from_pylist(rows), video.with_suffix('.parquet'))
    info_path.write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist(metadata), metadata_path)
    data_path = lerobot_root / 'data/chunk-000/file-003.parquet'
    table = pq.ParquetFile(data_path).read().append_column('source_timestamp', pa.array([i * 100_000_000 for i in range(6)]))
    pq.write_table(table, data_path)
    if request.param == 1000:
        target = lerobot_root / 'data/chunk-1000/file-003.parquet'
        target.parent.mkdir(parents=True)
        data_path.rename(target)
        for row in metadata:
            row['data/chunk_index'] = 1000
        pq.write_table(pa.Table.from_pylist(metadata), metadata_path)
    node = run_config['nodes'][0]
    node.update(type='keyframe', params={**NODES['keyframe'].defaults, 'primary_camera': cameras[0],
        'camera_keys': cameras, 'model_revision': 'fixture'})
    node['resources']['num_gpus'] = 2
    # Rows carry a nanosecond source clock; the primary view's sidecar names the frame clocks.
    run_config['source']['time_policy'] = {'numeric_key': 'source_timestamp', 'video_key': 'source_timestamp_nanosecond',
                                           'unit': 'ns', 'tolerance_ns': 20_000_000, 'statuses': ['confirmed_content']}
    plan = build_plan(run_config)
    for task in plan['tasks']:
        task['local_source'] = str(lerobot_root)
    return plan


def test_native_plan_pins_views_and_sidecars_once(native_plan: dict[str, Any]) -> None:
    """Episodes remain independent tasks but share one leaf publication group."""
    assert len(native_plan['tasks']) == 2
    for task in native_plan['tasks']:
        assert len(task['cameras']) == 3
        assert len([key for key in task['files'] if key.startswith('videos/')]) == 4
        assert task['time_policy'] == native_plan['config']['source']['time_policy']
    assert sorted(map(len, native_plan['catalogs'][0]['publication_groups'])) == [2]


def test_native_decoding_and_numeric_shard(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Decode the second episode from shared MP4s and serialize only its numeric IDs."""
    task = native_plan['tasks'][1]
    source = NativeEpisodeInput.from_work(task)
    with source.frame_source(None) as frames:
        assert len(frames) == 3
        image = frames[0]
        assert image.shape == (72, 64, 3)
        assert image.mean() > 180  # second episode; no accidental first-episode decode
    output = ArtifactWriter(tmp_path / 'attempt')
    artifacts = write_subtasks(task, output, {'subtasks': [{'start_frame': 0, 'end_frame': 2, 'name': 'Lift cup'}]})
    artifact = artifacts[0]
    table = pq.ParquetFile(output.root / artifact['path']).read()
    assert table['episode_index'].to_pylist() == [1]
    assert table['start_frame'].to_pylist() == [0]
    assert table['end_frame'].to_pylist() == [3]
    assert '/meta/subtasks_flora/' in artifact['logical_path']
    audit = json.loads((output.root / 'flora/numeric-mapping.json').read_text())
    assert audit['numeric_matches'][0]['video_frame_index'] == 3


def test_missing_auxiliary_sidecar_does_not_block_planning(native_plan: dict[str, Any]) -> None:
    """Auxiliary capture clocks are not inputs to video inference or inversion."""
    task = native_plan['tasks'][0]
    span = task['episodes'][0]['videos']['observation.images.left'][0]
    (Path(task['local_source']) / Path(span['path']).with_suffix('.parquet')).unlink()
    assert len(build_plan(native_plan['config'])['tasks']) == 2


def test_sidecar_is_pinned_only_for_a_declared_time_policy(native_plan: dict[str, Any]) -> None:
    """Aligned rows need no source clock sidecar; declared ones pin the primary view's sidecar."""
    config = native_plan['config']
    del config['source']['time_policy']
    plan = build_plan(config)
    assert all(task['time_policy'] is None for task in plan['tasks'])
    assert all(not key.endswith('.parquet') for key in plan['tasks'][0]['files'] if key.startswith('videos/'))
    (Path(native_plan['tasks'][0]['local_source']) / Path(native_plan['tasks'][0]['video_path'])).with_suffix('.parquet').unlink()
    assert len(build_plan(config)['tasks']) == 2
    config['source']['time_policy'] = native_plan['tasks'][0]['time_policy']
    with pytest.raises(FileNotFoundError):
        build_plan(config)


def drop_one_row_of_episode_zero(native_plan: dict[str, Any]) -> None:
    """Leave the first episode with two numeric rows for its three video frames."""
    root = Path(native_plan['tasks'][0]['local_source'])
    data_path = root / native_plan['tasks'][0]['episodes'][0]['data_spans'][0]['path']
    rows = pq.ParquetFile(data_path).read().to_pylist()
    rows.pop(2)
    for index, row in enumerate(rows):
        row['index'] = index
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    metadata_path = root / 'meta/episodes/chunk-000/file-000.parquet'
    metadata = pq.ParquetFile(metadata_path).read().to_pylist()
    metadata[0].update(length=2, dataset_to_index=2)
    metadata[1].update(dataset_from_index=2, dataset_to_index=5)
    pq.write_table(pa.Table.from_pylist(metadata), metadata_path)


def test_undeclared_time_policy_requires_aligned_rows(native_plan: dict[str, Any]) -> None:
    """Rows that differ from video frames must declare how labels reach numeric frames."""
    drop_one_row_of_episode_zero(native_plan)
    del native_plan['config']['source']['time_policy']
    with pytest.raises(ValueError, match='declare source.time_policy'):
        build_plan(native_plan['config'])


@pytest.mark.parametrize('is_partial_selection', [False, True])
def test_native_publication_and_recovery(
    native_plan: dict[str, Any], tmp_path: Path, is_partial_selection: bool,
) -> None:
    """Real worker staging and publication retain sparse shards and audit evidence."""
    from types import SimpleNamespace
    from dap.execution.worker import Worker
    from dap.outputs.assembly import assemble_catalog
    from dap.execution.progress import completed_native_units
    from dap.annotations.keyframe.annotator import KeyframeAnnotator

    source_root = native_plan['tasks'][0]['local_source']
    config = native_plan['config']
    native_plan = build_plan(config)
    for task in native_plan['tasks']:
        task['local_source'] = source_root
    catalog = native_plan['catalogs'][0]
    if is_partial_selection:
        catalog['publication_groups'] = [[native_plan['tasks'][0]['unit_id']]]
    worker = Worker(config, config['nodes'][0])
    annotator = KeyframeAnnotator()
    annotator.params = native_plan['tasks'][0]['params']
    annotator.args = SimpleNamespace(**annotator.params)
    annotator.native_pipeline = SimpleNamespace(annotate=lambda work, root: {
        'subtasks': [{'start_frame': 0, 'end_frame': 2, 'name': 'Lift cup'}]})

    def request(operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
        """Substitute only model generation; execute real output adaptation."""
        return annotator.annotate(work, ArtifactWriter(Path(output)))

    worker.resident = SimpleNamespace(request=request, hello={'python': 'fixture'})
    worker.execute(native_plan['tasks'][0])
    result = assemble_catalog(config, native_plan['catalogs'][0])
    assert result['published_units'] == (1 if is_partial_selection else 0)
    root = Path(config['output']['root_uri'])
    assert len(list(root.glob('keyframe/**/subtasks_flora/**/*.parquet'))) == int(is_partial_selection)
    assert not list(root.glob('keyframe/**/data/**/*.parquet'))
    delivered = completed_native_units(native_plan)
    assert (native_plan['tasks'][0]['unit_id'] in delivered) is is_partial_selection
    assert native_plan['tasks'][1]['unit_id'] not in delivered
    worker.execute(native_plan['tasks'][1])
    if is_partial_selection:
        from dap.storage.objects import ConflictError

        existing = next(root.glob('keyframe/**/subtasks_flora/**/*.parquet'))
        original = existing.read_bytes()
        catalog['publication_groups'] = [[t['unit_id'] for t in native_plan['tasks']]]
        with pytest.raises(ConflictError, match='new output version'):
            assemble_catalog(config, catalog)
        assert existing.read_bytes() == original
        return
    result = assemble_catalog(config, native_plan['catalogs'][0])
    assert result['published_units'] == 2
    assert completed_native_units(native_plan) == {task['unit_id'] for task in native_plan['tasks']}
    paths = list(root.glob('keyframe/**/subtasks_flora/**/*.parquet'))
    assert len(paths) == 1 and paths[0].name == 'file-000.parquet'
    table = pq.read_table(paths[0])
    assert table['episode_index'].to_pylist() == [0, 1]
    original = paths[0].read_bytes()
    assert assemble_catalog(config, catalog)['published_units'] == 2
    assert paths[0].read_bytes() == original
    # A changed shared file invalidates the delivery of every episode it covers.
    pq.write_table(table.slice(0, 1), paths[0])
    assert completed_native_units(native_plan) == set()


def test_multiview_input_ignores_capture_clocks(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Regression: 33 ms offsets and untrusted source clocks cannot reject video."""
    task = native_plan['tasks'][1]
    root = Path(task['local_source'])
    for camera in task['cameras']:
        span = task['episodes'][0]['videos'][camera][0]
        path = root / Path(span['path']).with_suffix('.parquet')
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row['source_timestamp_nanosecond'] = None if camera == task['camera'] else 33_400_000
            row['mapping_status'] = 'untrusted'
        pq.write_table(pa.Table.from_pylist(rows), path)
    with patch('dap.annotations.keyframe.native_input.read_episode_index', side_effect=AssertionError('input read numeric clock')):
        source = NativeEpisodeInput.from_work(task)
        with source.frame_source(None) as frames:
            assert len(frames) == 3
            image = frames[0]
            assert image.mean() > 180
            assert abs(image[60, 16].mean() - image[16, 16].mean()) < 2
            assert not frames.has_missing_views
            frames.write_alignment_audit(tmp_path / 'alignment.json')
    assert json.loads((tmp_path / 'alignment.json').read_text())['policy'] == 'episode_clip_cfr'


def test_output_mapping_preserves_holes_without_affecting_input(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Untrusted primary capture evidence leaves a numeric hole after inference."""
    task = native_plan['tasks'][1]
    path = Path(task['local_source']) / Path(task['video_path']).with_suffix('.parquet')
    rows = pq.read_table(path).to_pylist()
    rows[4]['mapping_status'] = 'untrusted'
    pq.write_table(pa.Table.from_pylist(rows), path)
    source = NativeEpisodeInput.from_work(task)
    with source.frame_source(None) as frames:
        assert frames[1].mean() > 180
    output = ArtifactWriter(tmp_path / 'holes')
    artifact = write_subtasks(task, output, {'subtasks': [{'start_frame': 0, 'end_frame': 2, 'name': 'Lift'}]})[0]
    labels = pq.read_table(output.root / artifact['path']).to_pylist()
    assert [(row['start_frame'], row['end_frame']) for row in labels] == [(0, 1), (2, 3)]
    assert artifact['metadata']['quality']['uncovered_frames'] == 1


@pytest.mark.parametrize('cameras', [[], ['observation.images.top', 'observation.images.left'],
    ['observation.images.top', 'observation.images.left', 'observation.images.left'],
    ['observation.images.left', 'observation.images.top', 'observation.images.right']])
def test_invalid_multiview_configuration(cameras: list[str]) -> None:
    """Only one or three distinct views with primary first are supported."""
    params = {'primary_camera': 'observation.images.top', 'model_revision': 'fixture', 'camera_keys': cameras}
    if not cameras:
        NODES['keyframe'].validate(params)  # empty means the explicit primary view
    else:
        with pytest.raises(ValueError, match='camera_keys'):
            NODES['keyframe'].validate(params)


def test_numeric_length_does_not_define_video_length(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Independent video spans survive planning when numerical rows are fewer."""
    drop_one_row_of_episode_zero(native_plan)
    root = Path(native_plan['tasks'][0]['local_source'])
    plan = build_plan(native_plan['config'])
    task = {**plan['tasks'][0], 'local_source': str(root)}
    source = NativeEpisodeInput.from_work(task)
    assert source.episode['length'] == 2 and source.video_length == 3
    output = ArtifactWriter(tmp_path / 'different-lengths')
    artifact = write_subtasks(task, output, {'subtasks': [{'start_frame': 0, 'end_frame': 2, 'name': 'Lift'}]})[0]
    assert pq.ParquetFile(output.root / artifact['path']).read()['end_frame'].to_pylist() == [2]
    assert artifact['metadata']['episode_length'] == 2


def test_native_sidecar_rejects_float_frame_identifiers(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Physical frame identifiers must have integer Arrow types at the boundary."""
    task = native_plan['tasks'][0]
    path = Path(task['local_source']) / Path(task['video_path']).with_suffix('.parquet')
    table = pq.ParquetFile(path).read()
    position = table.schema.get_field_index('video_frame_index')
    table = table.set_column(position, 'video_frame_index', table['video_frame_index'].cast(pa.float64()))
    pq.write_table(table, path)
    source = NativeEpisodeInput.from_work(task)
    with source.frame_source(None) as frames:
        assert frames[0].size > 0
    with pytest.raises(ValueError, match='identifiers must be integers'):
        write_subtasks(task, ArtifactWriter(tmp_path / 'invalid'), {'subtasks': []})


def test_incomplete_coverage_fails_only_when_required(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """A numeric hole is published as such unless the node requires complete coverage."""
    task = native_plan['tasks'][1]
    path = Path(task['local_source']) / Path(task['video_path']).with_suffix('.parquet')
    rows = pq.read_table(path).to_pylist()
    rows[4]['mapping_status'] = 'untrusted'
    pq.write_table(pa.Table.from_pylist(rows), path)
    segments = {'subtasks': [{'start_frame': 0, 'end_frame': 2, 'name': 'Lift'}]}
    artifact = write_subtasks(task, ArtifactWriter(tmp_path / 'holes'), segments)[0]
    assert artifact['metadata']['quality']['uncovered_frames'] == 1
    task['params']['require_complete_coverage'] = True
    with pytest.raises(ValueError, match='complete numeric coverage'):
        write_subtasks(task, ArtifactWriter(tmp_path / 'strict'), segments)


def test_short_auxiliary_clip_uses_placeholder(native_plan: dict[str, Any], tmp_path: Path) -> None:
    """Only an actual missing video frame creates an unavailable panel."""
    task = native_plan['tasks'][1]
    task['episodes'][0]['videos']['observation.images.left'][0]['stop'] -= 1
    source = NativeEpisodeInput.from_work(task)
    with source.frame_source(None) as frames:
        assert frames.has_missing_views
        assert frames[2][:48].mean() > 180
        assert frames[2][48:, :32].mean() < 100
        frames.write_alignment_audit(tmp_path / 'short.json')
    audit = json.loads((tmp_path / 'short.json').read_text())
    assert audit['unavailable_frames_by_camera']['observation.images.left'] == 1
