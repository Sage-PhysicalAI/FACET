"""Container-bounded clips keep tail-index gaps as holes in numeric labels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.keyframe import native_input
from dap.annotations.keyframe.native_input import NativeEpisodeInput, container_video_lengths, read_source_mapping
from dap.annotations.keyframe.timeline import numeric_subtasks
from dap.media.time_policy import TimePolicy
from dap.registry import NODES

POLICY = TimePolicy('timestamp', 'episode_timestamp', 5_000_000, unit='s', statuses=('stream_copy_verified',))
CAMERA = 'observation.images.top'


@pytest.fixture
def mapping_source(tmp_path: Path) -> NativeEpisodeInput:
    """Create a numeric episode whose video starts inside a shared MP4."""
    table = pa.table({'timestamp': [i / 30 for i in range(3)],
                      'frame_index': [0, 1, 2], 'episode_index': [7] * 3,
                      'index': [100, 101, 102], 'task_index': [0] * 3})
    pq.write_table(table, tmp_path / 'data.parquet')
    episode: dict[str, Any] = {
        'episode_index': 7, 'length': 3,
        'data_spans': [{'path': 'data.parquet', 'start': 100, 'stop': 103, 'episode_start': 0}],
        'videos': {CAMERA: [{'path': 'video.mp4', 'start': 60, 'stop': 63}]}}
    return NativeEpisodeInput(tmp_path, CAMERA, 30., episode, 'Lift cup', {}, [CAMERA], POLICY, 'container', 'opencv')


def write_sidecar(source: NativeEpisodeInput, frames: list[int]) -> None:
    """Persist real index rows plus a neighboring episode in the same file."""
    rows = [{'episode_index': 7, 'video_frame_index': frame, 'video_timestamp': frame / 30,
             'episode_timestamp': (frame - 60) / 30, 'mapping_status': 'stream_copy_verified'}
            for frame in frames]
    rows.append({'episode_index': 8, 'video_frame_index': 63, 'video_timestamp': 63 / 30,
                 'episode_timestamp': 0., 'mapping_status': 'stream_copy_verified'})
    pq.write_table(pa.Table.from_pylist(rows), source.root / 'video.parquet')


def test_missing_tail_index_preserves_unmatched_numeric_row(mapping_source: NativeEpisodeInput) -> None:
    """A missing final index neither borrows the next episode nor extends labels."""
    write_sidecar(mapping_source, [60, 61])
    numeric, video = read_source_mapping(mapping_source)
    rows, audit = numeric_subtasks(numeric, video, [
        {'start_frame': 0, 'end_frame': 2, 'name': 'Lift cup'}], POLICY, 7, 60)
    assert [(r['start_frame'], r['end_frame']) for r in rows] == [(0, 2)]
    assert audit[-1]['status'] == 'unmatched'
    assert audit[-1]['video_frame_index'] is None
    assert mapping_source.video_length == 3


@pytest.mark.parametrize('frames', [[60, 61, 62], [60, 61]])
def test_complete_and_short_tail_indices(mapping_source: NativeEpisodeInput, frames: list[int]) -> None:
    """Exact spans and a single missing tail frame preserve physical indices."""
    write_sidecar(mapping_source, frames)
    _, video = read_source_mapping(mapping_source)
    assert [row['video_frame_index'] for row in video] == frames


@pytest.mark.parametrize('frames', [[60, 62], [61, 62], [60, 60, 61], [60], [60, 61, 62, 63]])
def test_other_span_errors_still_fail(mapping_source: NativeEpisodeInput, frames: list[int]) -> None:
    """Internal gaps, shifted starts, duplicates and out-of-span rows stay errors."""
    write_sidecar(mapping_source, frames)
    with pytest.raises(ValueError, match='does not match episode span'):
        read_source_mapping(mapping_source)


def test_tail_tolerance_requires_container_bounded_clips(mapping_source: NativeEpisodeInput) -> None:
    """Only clips bounded by their container may lack the final sidecar index."""
    write_sidecar(mapping_source, [60, 61])
    mapping_source.frame_count_source = 'spans'
    with pytest.raises(ValueError, match='does not match episode span'):
        read_source_mapping(mapping_source)


def test_work_supplies_the_mapping_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Node parameters and the dataset's time policy reach the episode input."""
    class Reader:
        """Record the constructor arguments of the selected decoder."""

        def __init__(self, path: Path, length: int, start: int) -> None:
            self.arguments = (path, length, start)
            self.length = length

        def __len__(self) -> int:
            return self.length

        def __enter__(self) -> Reader:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    monkeypatch.setitem(native_input.READERS, 'pyav', Reader)
    monkeypatch.setattr(native_input, 'container_video_lengths', lambda source, cameras: {CAMERA: 2})
    episode = {'episode_index': 0, 'length': 3, 'first_index': 0, 'metadata_row': {},
               'data_spans': [{'path': 'data.parquet'}],
               'videos': {CAMERA: [{'path': 'video.mp4', 'start': 0, 'stop': 3}]}}
    work = {'params': {**NODES['keyframe'].defaults, 'frame_count_source': 'container', 'video_decoder': 'pyav'},
            'time_policy': {'numeric_key': 'timestamp', 'video_key': 'episode_timestamp', 'unit': 's',
                            'tolerance_ns': 5_000_000, 'statuses': ['stream_copy_verified']},
            'local_source': str(tmp_path), 'camera': CAMERA, 'episodes': [episode], 'info': {'fps': 30.}}
    source = NativeEpisodeInput.from_work(work)
    assert (source.time_policy, source.video_lengths) == (POLICY, {CAMERA: 2})
    with source.frame_source(None) as frames:
        assert frames.videos[CAMERA].arguments == (tmp_path / 'video.mp4', 2, 0)
    del work['time_policy']
    work['params'].update(frame_count_source='spans', video_decoder='opencv')
    aligned = NativeEpisodeInput.from_work(work)
    assert (aligned.time_policy, aligned.video_lengths, aligned.video_decoder) == (None, {}, 'opencv')


@pytest.mark.parametrize('is_prepared', [False, True])
def test_container_bounds_model_clip_to_physical_eof(
    mapping_source: NativeEpisodeInput, is_prepared: bool,
) -> None:
    """Real MP4 counts bound model clips while planned/numeric spans stay intact."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(mapping_source.root / 'video.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'), 30., (16, 16))
    for _ in range(62):
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.release()
    if is_prepared:
        import json
        from dap.media.input import descriptor_path

        path = mapping_source.root / 'video.mp4'
        actual = mapping_source.root / 'original.mp4'
        path.rename(actual)
        path.touch()
        descriptor_path(path).write_text(json.dumps({
            'version': 1, 'uri': str(actual), 'spans': [[60, 63]]}))
    mapping_source.video_lengths = container_video_lengths(mapping_source, mapping_source.camera_keys)
    assert mapping_source.video_length == 2
    assert mapping_source.episode['videos'][CAMERA][0]['stop'] == 63
    with mapping_source.frame_source(None) as frames:
        assert len(frames) == 2
        assert frames[1].shape == (16, 16, 3)
        with pytest.raises(IndexError):
            frames[2]
    mapping_source.episode['videos'][CAMERA][0]['stop'] = 64
    with pytest.raises(ValueError, match='ends before its planned episode span'):
        container_video_lengths(mapping_source, mapping_source.camera_keys)


def test_tail_label_inference_keeps_video_unmatched(mapping_source: NativeEpisodeInput) -> None:
    """An explicit EOF-only policy fills a label without fabricating an image."""
    from dap.annotations.keyframe.subtasks import _extend_tail_label

    write_sidecar(mapping_source, [60, 61])
    mapping_source.video_lengths = {CAMERA: 2}
    numeric, video = read_source_mapping(mapping_source)
    rows, audit = numeric_subtasks(numeric, video, [
        {'start_frame': 0, 'end_frame': 1, 'name': 'Lift cup'}], POLICY, 7, 60)
    assert _extend_tail_label(mapping_source, numeric, video, rows, audit) == 1
    assert rows[-1]['end_frame'] == 3
    assert audit[-1]['status'] == 'inferred_tail_label'
    assert audit[-1]['video_frame_index'] is None
    assert audit[-1]['label_source_frame_index'] == 1
    assert audit[-1]['label'] == 'Lift cup'


@pytest.mark.parametrize('case', ['unverified_eof', 'internal_hole', 'timestamp_gap', 'not_captioned'])
def test_tail_label_policy_does_not_hide_other_failures(
    mapping_source: NativeEpisodeInput, case: str,
) -> None:
    """Only a regular single tail row following strict captioned matches is filled."""
    from dap.annotations.keyframe.subtasks import _extend_tail_label

    write_sidecar(mapping_source, [60, 61])
    mapping_source.video_lengths = {CAMERA: 2}
    numeric, video = read_source_mapping(mapping_source)
    rows, audit = numeric_subtasks(numeric, video, [
        {'start_frame': 0, 'end_frame': 1, 'name': 'Lift cup'}], POLICY, 7, 60)
    if case == 'unverified_eof':
        mapping_source.video_lengths = {}
    elif case == 'internal_hole':
        audit[0]['status'] = 'unmatched'
    elif case == 'timestamp_gap':
        numeric[-1]['timestamp'] += .1
    else:
        audit[-1]['video_frame_index'] = 62
    assert _extend_tail_label(mapping_source, numeric, video, rows, audit) == 0
    assert rows[-1]['end_frame'] == 2
    assert audit[-1]['status'] == 'unmatched'


def test_tail_policy_is_opt_in_and_requires_verified_eof() -> None:
    """Node validation isolates inferred-label semantics from existing callers."""
    spec = NODES['keyframe']
    params = {'primary_camera': CAMERA, 'model_revision': 'fixture',
              'frame_count_source': 'container', 'tail_label_policy': 'extend_last'}
    spec.validate(params)
    assert spec.defaults['tail_label_policy'] == 'unmatched'
    for update in [{'frame_count_source': 'spans'}, {'tail_label_policy': 'ignore'},
                   {'frame_count_source': 'video'}, {'video_decoder': 'cuda'}, {'flora_profile': ''}]:
        with pytest.raises(ValueError):
            spec.validate({**params, **update})


def test_write_subtasks_reports_strict_and_inferred_coverage(
    mapping_source: NativeEpisodeInput, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real output Parquet retains its schema while its audit distinguishes inference."""
    import json
    from dap.contracts import ArtifactWriter
    from dap.annotations.keyframe.subtasks import SCHEMA, SCHEMA_ID, write_subtasks

    write_sidecar(mapping_source, [60, 61])
    mapping_source.video_lengths = {CAMERA: 2}
    monkeypatch.setattr(NativeEpisodeInput, 'from_work', lambda work: mapping_source)
    work = {'params': {**NODES['keyframe'].defaults, 'tail_label_policy': 'extend_last'},
            'dataset_uri': 's3://fixture/dataset', 'dataset_key': 'main'}
    output = ArtifactWriter(mapping_source.root / 'output')
    artifacts = write_subtasks(work, output, {'subtasks': [
        {'start_frame': 0, 'end_frame': 1, 'name': 'Lift cup'}]})
    table = pq.read_table(output.root / artifacts[0]['path'])
    assert table.schema.equals(SCHEMA)
    assert table['end_frame'].to_pylist() == [3]
    audit = json.loads((output.root / 'flora/numeric-mapping.json').read_text())
    assert audit['schema'] == SCHEMA_ID
    assert audit['quality']['covered_frames'] == 3
    assert audit['quality']['strictly_matched_frames'] == 2
    assert audit['quality']['inferred_frames'] == 1
    assert audit['numeric_matches'][-1]['video_frame_index'] is None


def test_pyav_decoder_seeks_and_cache_are_episode_bounded(tmp_path: Path) -> None:
    """Keyframe seeks retain frame identities through backward requests."""
    import cv2
    import numpy as np
    from dap.annotations.keyframe.video import PyavEpisodeVideo

    path = tmp_path / 'video.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30., (16, 16))
    for value in range(10):
        writer.write(np.full((16, 16, 3), value * 20, dtype=np.uint8))
    writer.release()
    with PyavEpisodeVideo(path, length=3, start_frame=4) as video:
        video._cache_limit_bytes = 16 * 16 * 3
        for index in [2, 0, 1, 2, 2]:
            frame = video[index]
            assert abs(float(frame.mean()) - (index + 4) * 20) < 8
            frame[:] = 0
            assert video.cache_bytes <= video._cache_limit_bytes
        assert video[2].mean() > 100
        with pytest.raises(IndexError):
            video[-1]
        with pytest.raises(IndexError):
            video[3]
    assert video.container is None and not video.cache
