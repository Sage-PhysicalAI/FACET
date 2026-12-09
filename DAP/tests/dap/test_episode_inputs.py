"""Episode inputs preserve complete rows and exact pixels without full staging."""
from __future__ import annotations

from io import BytesIO
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.contracts import ObjectRef
from dap.execution.plan import build_plan, source_store
from dap.media.input import open_capture, video_input
from dap.media.video import frames
from dap.storage._video_proxy import VideoBytes, VideoProxy
from dap.storage.episode import episode_table, prepare_episode_inputs
from dap.storage.objects import ObjectStore


def remote_store(payload: bytes) -> ObjectStore:
    """Build a fake S3 object supporting real pinned byte-range responses."""
    store = ObjectStore("s3://fixture/source")
    store.client = Mock()

    def get_object(**request: Any) -> dict[str, BytesIO]:
        """Return precisely the requested range, rejecting unpinned full GETs."""
        assert request["IfMatch"] == "version"
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request["Range"])
        assert match is not None
        return {"Body": BytesIO(payload[int(match[1]):int(match[2]) + 1])}

    store.client.get_object.side_effect = get_object
    return store


@pytest.mark.parametrize("has_statistics", [False, True])
@pytest.mark.parametrize("is_remote", [False, True])
def test_episode_rows_keep_all_columns_and_prune_payloads(
    tmp_path: Path, has_statistics: bool, is_remote: bool,
) -> None:
    """Read all target-row fields while avoiding other episodes' large columns."""
    rng = np.random.default_rng(2)
    table = pa.table({"episode_index": [0, 0, 1, 1, 2, 2],
                      "index": [100, 101, 102, 103, 104, 105],
                      "frame_index": [0, 1, 0, 1, 0, 1],
                      "payload": [rng.bytes(512 * 1024) for _ in range(6)],
                      "nested": [[1, 2], None, [], [3], [4], [5]]})
    table = table.replace_schema_metadata({b"sync_version": b"fixture", b"custom": b"retained"})
    path = tmp_path / "data.parquet"
    pq.write_table(table, path, row_group_size=2,
                   write_statistics=['episode_index'] if has_statistics else False, compression=None)
    store = remote_store(path.read_bytes()) if is_remote else ObjectStore(str(tmp_path))
    reference = ObjectRef("data.parquet", "version", path.stat().st_size) if is_remote else store.stat("data.parquet")
    actual = episode_table(store, reference, {1})
    assert actual.equals(pq.read_table(path).slice(2, 2), check_metadata=True)
    if is_remote:
        received = sum(int(call.kwargs['Range'].split('-')[1]) - int(call.kwargs['Range'].split('=')[1].split('-')[0]) + 1
                       for call in store.client.get_object.call_args_list)
        assert received < path.stat().st_size * .6


def test_local_episode_preparation_never_copies_video_or_full_parquet(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """The local path returns exact episode rows/pixels and rejects other frames."""
    run_config['selection']['episodes'] = [1]
    run_config['nodes'][0]['video_task_granularity'] = 'episode'
    task = build_plan(run_config)['tasks'][0]
    store = source_store(run_config, task['dataset_uri'])
    video = task['episodes'][0]['videos'][task['camera']][0]
    expected = list(frames(lerobot_root, [video]))
    destination = tmp_path / 'prepared'
    downloaded = []
    original = store.download

    def download(reference: ObjectRef, path: Path) -> None:
        """Permit small assets but forbid complete source-video/data downloads."""
        assert not reference.key.endswith('.mp4')
        assert not reference.key.startswith('data/')
        downloaded.append(reference.key)
        original(reference, path)

    with patch.object(store, 'download', side_effect=download):
        with prepare_episode_inputs(store, task, destination):
            data = pq.read_table(destination / task['episodes'][0]['data_spans'][0]['path'])
            source = pq.read_table(lerobot_root / task['episodes'][0]['data_spans'][0]['path'])
            assert data.equals(source.filter(pa.compute.equal(source['episode_index'], 1)), check_metadata=True)
            assert (destination / video['path']).stat().st_size == 0
            assert video_input(destination / video['path'])['uri'] == str(lerobot_root / video['path'])
            actual = list(frames(destination, [video]))
            assert len(actual) == len(expected) == 3
            for before, after in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(before, after)
            capture = open_capture(destination / video['path'])
            try:
                with pytest.raises(ValueError, match='outside planned episode'):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                assert all(capture.read()[0] for _ in range(3))
                assert capture.read() == (False, None)
            finally:
                capture.release()


def test_range_block_cache_reuses_pinned_reads() -> None:
    """Repeated index reads reuse blocks without imposing a transfer threshold."""
    payload = bytes(3 * 1024 * 1024)
    store = remote_store(payload)
    source = VideoBytes(store, ObjectRef('video.mp4', 'version', len(payload)))
    assert source.read(20, 10) == bytes(10)
    assert source.read(40, 10) == bytes(10)
    assert store.client.get_object.call_count == 1
    assert source.read(1024 * 1024, 10) == bytes(10)
    assert store.client.get_object.call_count == 2



def test_episode_tables_read_pinned_ranges_and_keep_all_columns(tmp_path: Path) -> None:
    """Separate tasks read pinned ranges and materialize only their episode rows."""
    table = pa.table({'episode_index': [0, 0, 1, 1], 'index': [10, 11, 12, 13],
                      'nested': [[1], None, [], [2, 3]]}).replace_schema_metadata({b'custom': b'kept'})
    source = tmp_path / 'source.parquet'
    pq.write_table(table, source, row_group_size=4)
    payload = source.read_bytes()
    store = remote_store(payload)
    reference = ObjectRef('data/file-000.parquet', 'version', len(payload))
    for episode in [0, 1]:
        root = tmp_path / f'attempt-{episode}'
        work = {'episodes': [{'episode_index': episode, 'videos': {},
                             'data_spans': [{'path': reference.key}]}],
                'files': {reference.key: asdict(reference)}}
        with prepare_episode_inputs(store, work, root):
            actual = pq.read_table(root / reference.key)
            assert actual.equals(pq.read_table(source).slice(episode * 2, 2), check_metadata=True)
        assert not list(root.rglob('*.source'))
    assert store.client.get_object.call_count >= 2
    assert all('Range' in call.kwargs for call in store.client.get_object.call_args_list)
    assert not (tmp_path / 'cache').exists()


def test_invalid_episode_table_never_reaches_inference(tmp_path: Path) -> None:
    """A rejected schema does not create a cache or a complete source copy."""
    source = ObjectStore(str(tmp_path / 'source'))
    path = tmp_path / 'invalid.parquet'
    pq.write_table(pa.table({'index': [1]}), path)
    reference = source.write('data/file.parquet', path.read_bytes())
    work = {'episodes': [{'episode_index': 0, 'videos': {},
                         'data_spans': [{'path': reference.key}]}],
            'files': {reference.key: asdict(reference)}}
    root = tmp_path / 'attempt'
    with pytest.raises(ValueError, match='lacks episode_index'):
        with prepare_episode_inputs(source, work, root):
            pytest.fail('Invalid input cannot reach inference')
    assert not list(root.rglob('*.source'))
    assert not (root / reference.key).exists()
    assert not (tmp_path / 'cache').exists()


def test_robotwin_episode_metadata_is_materialized_without_source_reads(tmp_path: Path) -> None:
    """Episode Parquet is not part of RoboTwin's original-byte JSON hash contract."""
    import base64

    source = ObjectStore(str(tmp_path / 'source'))
    table = pa.table({'episode_index': [0, 1], 'payload': ['a', 'b']})
    path = tmp_path / 'metadata.parquet'
    pq.write_table(table, path)
    reference = source.write('meta/episodes/file.parquet', path.read_bytes())
    work = {'episodes': [{'episode_index': 0, 'videos': {}, 'data_spans': [],
                         'metadata_file': reference.key, 'metadata_row': table.to_pylist()[0]}],
            'files': {reference.key: asdict(reference)}, 'params': {'dataset_kind': 'robotwin'},
            'episode_metadata': {reference.key: {'source': asdict(reference),
                'arrow_schema': base64.b64encode(table.schema.serialize().to_pybytes()).decode('ascii')}}}
    with patch.object(source, 'download', side_effect=AssertionError('source metadata reread')):
        for number in range(2):
            root = tmp_path / f'attempt-{number}'
            with prepare_episode_inputs(source, work, root):
                assert pq.ParquetFile(root / reference.key).read().equals(table.slice(0, 1))
    assert not (tmp_path / 'cache').exists()


def test_range_reader_rejects_full_body_response_without_consuming_it() -> None:
    """An endpoint ignoring Range must not silently turn into a full download."""
    from dap.storage._reader import ObjectReader

    store = remote_store(bytes(100))
    body = Mock()
    body.__enter__ = Mock(return_value=body)
    body.__exit__ = Mock(return_value=False)
    store.client.get_object.side_effect = None
    store.client.get_object.return_value = {'Body': body, 'ResponseMetadata': {'HTTPStatusCode': 200}}
    reader = ObjectReader(store, ObjectRef('video.mp4', 'version', 100))
    with pytest.raises(ValueError, match='did not honor Range'):
        reader.readinto(bytearray(2))
    body.read.assert_not_called()


def test_long_video_index_blocks_are_reused_across_decoder_opens() -> None:
    """A multi-megabyte MP4 index stays cached between native reader opens."""
    payload = bytes(9 * 1024 * 1024)
    store = remote_store(payload)
    source = VideoBytes(store, ObjectRef('video.mp4', 'version', len(payload)))
    for _ in range(2):
        for index in range(9):
            assert source.read(index * 1024 * 1024, 10) == bytes(10)
    assert store.client.get_object.call_count == 9


def test_native_connection_has_no_extra_model_consumption_timeout() -> None:
    """A slow model consumer must not acquire an unrelated transport deadline."""
    from http.client import HTTPConnection

    store = remote_store(bytes(1024))
    original = store.client.get_object.side_effect
    entered, release = Event(), Event()

    def wait_for_consumer(**request: Any) -> dict[str, BytesIO]:
        """Keep a source read active while inspecting the accepted connection."""
        entered.set()
        assert release.wait(10)
        return original(**request)

    store.client.get_object.side_effect = wait_for_consumer
    proxy = VideoProxy()
    uri, _ = proxy.add(store, ObjectRef('video.mp4', 'version', 1024))
    connection = HTTPConnection('127.0.0.1', proxy.server.server_port, timeout=5)
    try:
        connection.request('GET', uri.split(str(proxy.server.server_port))[1], headers={'Range': 'bytes=0-15'})
        response = connection.getresponse()
        assert entered.wait(5)
        with proxy.connections_lock:
            assert all(item.gettimeout() is None for item in proxy.connections)
        release.set()
        assert len(response.read()) == 16
    finally:
        release.set()
        connection.close()
        proxy.close()


def test_edge_reads_disjoint_episode_spans_without_gap_frames(
    lerobot_root: Path, tmp_path: Path,
) -> None:
    """Multiple physical spans do not stop at the first end or expose gaps."""
    from dap.media.input import descriptor_path
    from dap.annotations.edge.frame_source import VideoMeta, iter_frames

    video = next((lerobot_root / 'videos').rglob('*.mp4'))
    path = tmp_path / 'source.mp4'
    path.touch()
    descriptor_path(path).write_text(json.dumps({'version': 1, 'uri': str(video),
                                               'spans': [[1, 3], [4, 6]]}))
    decoded = list(iter_frames(path, VideoMeta(str(path), 6, 10, 32, 24),
                               start_frame=1, max_frames=6))
    assert [index for index, _, _ in decoded] == [1, 2, 4, 5]


def test_declared_multiview_inputs_include_auxiliary_cameras(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """A primary camera does not hide additional views explicitly pinned by a task."""
    from tests.dap.test_instance_files import configure
    from dap.media.input import descriptor_path

    config = configure(run_config, lerobot_root)
    config['nodes'][0]['params']['task_granularity'] = 'episode'
    task = build_plan(config)['tasks'][0]
    task = {**task, 'camera': task['cameras'][0]}
    root = tmp_path / 'views'
    with prepare_episode_inputs(source_store(config, task['dataset_uri']), task, root):
        for camera in task['cameras']:
            for span in task['episodes'][0]['videos'][camera]:
                assert descriptor_path(root / span['path']).exists()
                assert len(list(frames(root, [span]))) == span['stop'] - span['start']


def test_prepared_sidecar_keeps_absolute_physical_indices(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """A mapped episode retains row identity after sidecar pruning."""
    from dap.registry import NODES
    from dap.annotations.visual_features.planning import build_work_plans
    from dap.annotations.visual_features.decoder import decode_plan
    from tests.feature_helpers import feature_layout
    from tests.test_row_mapping import resample

    feature_layout(lerobot_root)
    config = resample(run_config, lerobot_root)
    params = {**NODES['clip'].defaults, **{key: 'fixture' for key in NODES['clip'].required}}
    config['nodes'][0].update(type='clip', params=params)
    config['selection'].update(episodes=[1], cameras=['observation.images.top'])
    task = build_plan(config)['tasks'][0]
    root = tmp_path / 'mapped'
    with prepare_episode_inputs(source_store(config, task['dataset_uri']), task, root):
        plan = build_work_plans({**task, 'local_source': str(root)}, dataset_id='fixture', sample_fps=10)[0]
        decoded = list(decode_plan(plan, source_fps=10))
        assert [frame.video_frame_index for frame in decoded] == [3, 4, 5]
        assert [frame.request.context.index for frame in decoded] == [4, 5, 7]


def test_prepared_remote_episode_keeps_pixels_and_full_row_schema(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Exercise the complete input boundary using real codecs and a fake S3 API."""
    run_config['selection']['episodes'] = [1]
    run_config['nodes'][0]['video_task_granularity'] = 'episode'
    task = build_plan(run_config)['tasks'][0]
    payloads = {key: (lerobot_root / key).read_bytes() for key in task['files']}
    task['files'] = {key: {**reference, 'etag': 'version'} for key, reference in task['files'].items()}
    for key, snapshot in task['episode_metadata'].items():
        snapshot['source'] = task['files'][key]
    store = remote_store(b'')

    def get_object(**request: Any) -> dict[str, BytesIO]:
        """Require pinned ranges for numeric tables and video data."""
        key = request['Key'].removeprefix('source/')
        payload = payloads[key]
        assert request['IfMatch'] == 'version'
        if key.startswith(('data/', 'videos/')):
            assert 'Range' in request
        if 'Range' in request:
            match = re.fullmatch(r'bytes=(\d+)-(\d+)', request['Range'])
            assert match is not None
            payload = payload[int(match[1]):int(match[2]) + 1]
        return {'Body': BytesIO(payload)}

    store.client.get_object.side_effect = get_object
    video = task['episodes'][0]['videos'][task['camera']][0]
    expected = list(frames(lerobot_root, [video]))
    root = tmp_path / 'remote-episode'
    with prepare_episode_inputs(store, task, root):
        data = pq.read_table(root / task['episodes'][0]['data_spans'][0]['path'])
        assert data['episode_index'].to_pylist() == [1, 1, 1]
        assert data['index'].to_pylist() == [3, 4, 5]
        actual = list(frames(root, [video]))
        assert len(actual) == len(expected)
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after)


def test_native_decoder_reads_pinned_remote_video(
    lerobot_root: Path, tmp_path: Path,
) -> None:
    """OpenCV and its seeks work through range access with exact source pixels."""
    path = next((lerobot_root / 'videos').rglob('*.mp4'))
    payload = path.read_bytes()
    store = remote_store(payload)
    proxy = VideoProxy()
    try:
        uri, source = proxy.add(store, ObjectRef('video.mp4', 'version', len(payload)))
        with patch.dict(os.environ, {'no_proxy': '127.0.0.1,localhost'}):
            remote = cv2.VideoCapture(uri)
        local = cv2.VideoCapture(str(path))
        try:
            assert remote.isOpened()
            assert remote.set(cv2.CAP_PROP_POS_FRAMES, 3)
            assert local.set(cv2.CAP_PROP_POS_FRAMES, 3)
            for _ in range(3):
                ok, actual = remote.read()
                success, expected = local.read()
                assert ok and success
                np.testing.assert_array_equal(expected, actual)
        finally:
            remote.release()
            local.release()
        proxy.check()
        assert source.transferred <= len(payload) * 2
    finally:
        proxy.close()
