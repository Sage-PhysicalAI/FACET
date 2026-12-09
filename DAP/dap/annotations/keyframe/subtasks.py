"""Native Flora subtask publication with separate mapping evidence."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from dap.annotations.keyframe.native_input import ALIGNED
from dap.contracts import ArtifactWriter
from dap.outputs.parquet import verify_table

if TYPE_CHECKING:
    from dap.annotations.keyframe.native_input import NativeEpisodeInput

SCHEMA = pa.schema([
    ('episode_index', pa.int64()), ('label', pa.string()), ('start_frame', pa.int64()),
    ('subtask_index', pa.int64()), ('end_frame', pa.int64()),
])
SCHEMA_ID = 'keyframe_subtasks_flora'
SUBTASK_PATH = 'meta/subtasks_flora/chunk-000/file-000.parquet'
TAIL_LABEL_POLICY = 'physical_eof_last_label'


def merge_subtasks(parts: list[tuple[Path, int, int]], output: Path) -> None:
    """Validate independent episode parts and assemble one sorted leaf file.

    Args:
        parts: Local parquet path, episode index and numeric episode length.
        output: Destination for the complete selected-episode table.
    """
    tables = []
    episodes = set()
    for path, episode_index, length in sorted(parts, key=lambda part: part[1]):
        if episode_index in episodes:
            raise ValueError(f'Duplicate subtask episode: {episode_index}')
        table = pq.ParquetFile(path).read()
        validate_subtasks(table, episode_index, length)
        tables.append(table)
        episodes.add(episode_index)
    if not tables:
        raise ValueError('Cannot publish an empty subtask leaf')
    merged = pa.concat_tables(tables)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(merged, output, compression='zstd')
    verify_table(output, merged)


def validate_subtasks(table: pa.Table, episode_index: int, length: int) -> None:
    """Reject invalid schemas, overlap, empty labels and numeric bounds."""
    if not table.schema.equals(SCHEMA, check_metadata=False) or not table.num_rows:
        raise ValueError('Flora subtasks require the typed columns and nonempty rows')
    previous_end = 0
    for index, row in enumerate(table.to_pylist()):
        if (any(row[name] is None for name in SCHEMA.names) or row['episode_index'] != episode_index or
                row['subtask_index'] != index or not row['label'].strip() or
                not previous_end <= row['start_frame'] < row['end_frame'] <= length):
            raise ValueError('Invalid or overlapping numeric subtask interval')
        previous_end = row['end_frame']


def write_subtasks(work: dict[str, Any], output: ArtifactWriter, result: dict[str, Any]) -> list[dict[str, Any]]:
    """Publish labels in episode-local numeric frame coordinates, with mapping evidence."""
    from dap.annotations.keyframe.native_input import NativeEpisodeInput, read_source_mapping
    from dap.annotations.keyframe.timeline import numeric_subtasks

    source = NativeEpisodeInput.from_work(work)
    episode = source.episode
    params = work['params']
    policy = source.time_policy or ALIGNED
    # Compatibility for datasets whose resampled videos and action/state rows
    # have different clocks. This inversion is output-only, after both models.
    numeric_rows, video_rows = read_source_mapping(source)
    rows, matches = numeric_subtasks(numeric_rows, video_rows, result['subtasks'], policy,
                                     episode['episode_index'], episode['videos'][source.camera_key][0]['start'])
    inferred = 0
    if params['tail_label_policy'] == 'extend_last':
        inferred = _extend_tail_label(source, numeric_rows, video_rows, rows, matches)
    length = episode['length']
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    validate_subtasks(table, episode['episode_index'], length)
    covered = sum(row['end_frame'] - row['start_frame'] for row in rows)
    if params['require_complete_coverage'] and covered != length:
        raise ValueError('Publication requires complete numeric coverage; source-time mapping has holes')
    relative = f"parts/episode-{episode['episode_index']:06d}.parquet"
    path = output.path(relative)
    pq.write_table(table, path, compression='zstd')
    verify_table(path, table)
    audit = {'schema': SCHEMA_ID, 'source_dataset': work['dataset_uri'],
             'episode_index': episode['episode_index'], 'primary_camera': source.camera_key,
             'camera_keys': source.camera_keys,
             'time_policy': asdict(source.time_policy) if source.time_policy else 'aligned',
             'time_basis': 'primary episode clip, seconds; CFR video metadata FPS',
             'clip_start_output_pts': episode['videos'][source.camera_key][0]['start'] / source.fps,
             'videos': episode['videos'], 'interval_convention': 'numeric frame_index [start,end)',
             'segments': result['subtasks'], 'numeric_matches': matches,
             'source_versions': work.get('files', {}), 'params': params,
             'code_revision': work.get('code_revision'),
             'quality': {'source_frames': length, 'covered_frames': covered,
                         'uncovered_frames': length - covered, 'human_validated': False}}
    if params['tail_label_policy'] == 'extend_last':
        audit['label_inference_policy'] = TAIL_LABEL_POLICY
        audit['quality'].update(inferred_frames=inferred, strictly_matched_frames=covered - inferred)
    output.path('flora/numeric-mapping.json').write_text(json.dumps(audit, ensure_ascii=False, allow_nan=False))
    return [{'path': relative, 'logical_path': f"keyframe/{work['dataset_key']}/{SUBTASK_PATH}",
             'quality_status': 'passed', 'metadata': {'kind': 'subtasks', 'schema': SCHEMA_ID,
                                                     'episode_index': episode['episode_index'],
                                                     'episode_length': length,
                                                     'quality': audit['quality']}}]


def _extend_tail_label(source: NativeEpisodeInput, numeric: list[dict[str, Any]],
                       video: list[dict[str, Any]], rows: list[dict[str, Any]],
                       matches: list[dict[str, Any]]) -> int:
    """Infer only a single terminal label after a verified physical EOF.

    Every earlier numeric row must already have a strict, captioned match. The
    missing row stays without a video match; its label provenance is explicit.

    Returns:
        Number of inferred numeric rows, either zero or one.
    """
    span = source.episode['videos'][source.camera_key][0]
    length = source.episode['length']
    if (length < 2 or len(matches) != length or not rows or not video
            or source.video_lengths.get(source.camera_key) != span['stop'] - span['start'] - 1
            or len(video) != source.video_length
            or matches[-1]['status'] != 'unmatched'
            or matches[-1]['video_frame_index'] is not None
            or any(match['status'] != 'matched' for match in matches[:-1])
            or matches[-2]['video_frame_index'] != video[-1]['video_frame_index']
            or video[-1]['video_frame_index'] != span['stop'] - 2
            or rows[-1]['end_frame'] != length - 1):
        return 0
    delta = numeric[-1]['timestamp'] - numeric[-2]['timestamp']
    if abs(delta - 1 / source.fps) > .0001:
        return 0
    rows[-1]['end_frame'] = length
    matches[-1].update(status='inferred_tail_label', label=rows[-1]['label'],
                       label_source_frame_index=numeric[-2]['frame_index'],
                       label_inference_policy=TAIL_LABEL_POLICY)
    return 1
