"""Regress numeric/video inversion, sparse intervals and typed storage."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.keyframe.timeline import numeric_subtasks
from dap.annotations.keyframe.subtasks import SCHEMA, validate_subtasks
from dap.annotations.keyframe.flora_pipeline import merge_short_segments
from dap.media.time_policy import TimePolicy, VideoMatcher

NANOSECOND = TimePolicy('source_timestamp', 'source_timestamp_nanosecond', 20_000_000,
                        statuses=('confirmed_by_rule', 'confirmed_content', 'resolved_by_time'))


def test_inversion_preserves_holes_shared_video_and_episode_offset(tmp_path: Path) -> None:
    """Multiple numeric rows may share an image, while unmatched rows stay holes."""
    epoch = 1_700_000_000_000_000_000
    video = [{'video_frame_index': 150 + i, 'video_timestamp': 5 + i / 30,
              'source_timestamp_nanosecond': epoch + i * 40_000_000,
              'mapping_status': 'confirmed_content'} for i in range(3)]
    numeric = [{'frame_index': i, 'source_timestamp': epoch + offset}
               for i, offset in enumerate([0, 1, 20_000_000, 40_000_000, 80_000_000])]
    segments = [{'start_frame': 0, 'end_frame': 1, 'name': 'Lift cup'},
                {'start_frame': 2, 'end_frame': 2, 'name': 'Place cup'}]
    rows, audit = numeric_subtasks(numeric, video, segments, NANOSECOND, 7, 150)
    assert [(row['start_frame'], row['end_frame']) for row in rows] == [(0, 2), (3, 4), (4, 5)]
    assert [row['subtask_index'] for row in rows] == [0, 1, 2]
    assert audit[2]['status'] == 'unmatched'
    assert audit[0]['video_frame_index'] == audit[1]['video_frame_index'] == 150
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    validate_subtasks(table, 7, 5)
    path = tmp_path / 'subtasks.parquet'
    pq.write_table(table, path)
    actual = pq.ParquetFile(path).read()
    assert actual.equals(table)
    assert actual.column_names == ['episode_index', 'label', 'start_frame', 'subtask_index', 'end_frame']


def test_matcher_reordering_ties_status_and_integer_precision() -> None:
    """Nanosecond clocks retain precision; equal-error matches prefer earlier time."""
    epoch = 1_700_000_000_000_000_000
    rows = [{'source_timestamp_nanosecond': epoch + delta, 'video_frame_index': frame,
             'mapping_status': status} for delta, frame, status in
            [(2, 10, 'confirmed_content'), (0, 8, 'confirmed_content'),
             (0, 7, 'confirmed_content'), (1, 6, 'unconfirmed')]]
    match, error = VideoMatcher(rows, NANOSECOND).match([epoch + 1])
    assert match['video_frame_index'] == 7 and error == 1


def test_fallback_requires_all_clocks() -> None:
    """A missing or distant fallback component cannot be replaced by an average."""
    policy = TimePolicy('average_source_timestamp', 'source_timestamp_nanosecond', 20_000_000,
                        statuses=('confirmed_nearest', 'confirmed_reordered', 'resolved_by_time'),
                        fallback_keys=tuple(f'source_{side}_{kind}_{part}_timestamp'
                            for kind in ('action', 'state') for part in ('joint', 'gripper')
                            for side in ('left', 'right')))
    row = {key: 0 for key in policy.fallback_keys}
    row['average_source_timestamp'] = None
    matcher = VideoMatcher([{'source_timestamp_nanosecond': 0, 'video_frame_index': 0,
                             'mapping_status': 'confirmed_nearest'}], policy)
    assert matcher.match(policy.queries(row))[0] is not None
    row[policy.fallback_keys[-1]] = 20_000_000
    assert matcher.match(policy.queries(row))[0] is None
    row[policy.fallback_keys[-1]] = None
    assert policy.queries(row) is None
    row['average_source_timestamp'] = 0
    assert policy.queries(row) == [0]


@pytest.mark.parametrize('policy,key,inclusive', [
    (NANOSECOND, 'source_timestamp_nanosecond', False),
    (TimePolicy(None, 'source_timestamp_nanosecond', 30_000_000, inclusive=True), 'source_timestamp_nanosecond', True),
    (TimePolicy('timestamp', 'episode_timestamp', 5_000_000, unit='s', statuses=('stream_copy_verified',)),
     'episode_timestamp', False),
    (TimePolicy('timestamp', 'source_episode_timestamp', 1_000_000, unit='s'), 'source_episode_timestamp', False),
])
def test_tolerance_boundaries(policy: TimePolicy, key: str, inclusive: bool) -> None:
    """Strict and inclusive tolerance edges follow the declared contract."""
    row = {key: 0, 'video_frame_index': 0}
    if policy.statuses:
        row['mapping_status'] = policy.statuses[0]
    matcher = VideoMatcher([row], policy)
    assert (matcher.match([policy.tolerance_ns])[0] is not None) == inclusive
    assert matcher.match([policy.tolerance_ns - 1])[0] is not None


@pytest.mark.parametrize('declaration, message', [
    ({'video_key': 'clock'}, 'tolerance_ns'),
    ({'video_key': 'clock', 'tolerance_ns': 0}, 'positive integer'),
    ({'video_key': 'clock', 'tolerance_ns': 5, 'unit': 'ms'}, 'unit'),
    ({'video_key': 'clock', 'tolerance_ns': 5, 'statuses': 'ok'}, 'statuses must list'),
    ({'video_key': 'clock', 'tolerance_ns': 5, 'tolerance': 5}, 'allowed fields'),
])
def test_incomplete_time_policy_is_rejected(declaration: dict[str, object], message: str) -> None:
    """A half-declared clock contract fails while the configuration is resolved."""
    with pytest.raises(ValueError, match=message):
        TimePolicy.from_declaration(declaration)


def test_short_merging_uses_seconds_and_keeps_exact_half_second() -> None:
    """Merge first/last short intervals, but retain intervals exactly 0.5 seconds."""
    events = [{'start_frame': start, 'end_frame': end} for start, end in [(0, 2), (3, 17), (18, 32), (33, 34)]]
    result, audit = merge_short_segments(events, 30.)
    assert [(item['start_frame'], item['end_frame']) for item in result] == [(0, 17), (18, 34)]
    assert [item['direction'] for item in audit] == ['next', 'previous']
    assert events[0]['end_frame'] == 2


def test_output_rejects_overlap_even_after_model_processing() -> None:
    """The persisted artifact boundary enforces mutual exclusion independently."""
    rows = [{'episode_index': 0, 'subtask_index': i, 'label': 'Lift',
             'start_frame': start, 'end_frame': end} for i, (start, end) in enumerate([(0, 10), (9, 20)])]
    with pytest.raises(ValueError, match='overlapping'):
        validate_subtasks(pa.Table.from_pylist(rows, schema=SCHEMA), 0, 20)
