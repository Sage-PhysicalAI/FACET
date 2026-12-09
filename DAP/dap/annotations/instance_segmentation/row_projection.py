"""Infer on physical video frames and project masks onto the dataset's rows."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

from dap.contracts import ArtifactWriter
from dap.lerobot.reader import INDEX_COLUMNS, read_episode_index

from dap.media.row_mapping import row_mapping
from dap.registry import camera_feature_key


def physical_index(work: dict[str, Any], count: int) -> Any:
    """Construct an internal contiguous index for physical-frame ReID only."""
    import pyarrow as pa

    episode = work['episodes'][0]
    source = read_episode_index(Path(work['local_source']), episode)
    first = episode['first_index']
    tasks = set(source['task_index'].to_pylist())
    if len(tasks) != 1:
        raise ValueError('Physical-frame ReID requires one task identity per episode')
    values = {'timestamp': [frame / float(work['info']['fps']) for frame in range(count)],
              'frame_index': list(range(count)), 'episode_index': [episode['episode_index']] * count,
              'index': list(range(first, first + count)), 'task_index': [next(iter(tasks))] * count}
    return pa.table({name: pa.array(values[name], type=source[name].type) for name in INDEX_COLUMNS})


def prepare_episode(work: dict[str, Any], output: ArtifactWriter,
                    artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run ReID on physical frames, then expand exact masks onto the dataset's rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dap.annotations.instance_segmentation.file_output import prepare_episode as prepare_physical

    source, mapping = row_mapping(work)
    episode = work['episodes'][0]
    physical = sum(span['stop'] - span['start'] for span in episode['videos'][work['camera']])
    parts = [item for item in artifacts if item['metadata']['kind'] == 'parquet_part']
    tasks = [item for item in artifacts if item['metadata']['kind'] == 'task']
    if len(parts) != 1 or len(tasks) != 1 or not parts[0]['metadata'].get('physical_timeline'):
        raise ValueError('Row projection needs one physical inference part and prompt metadata')
    table = pq.ParquetFile(output.root / parts[0]['path']).read()
    expected = physical_index(work, physical)
    if not table.select(list(INDEX_COLUMNS)).equals(expected):
        raise ValueError('Physical inference coverage differs from its video spans')
    internal = ArtifactWriter(output.path('physical-stage/placeholder').parent)
    for name in ('frames', 'algorithm'):
        internal.path(name + '/placeholder').parent.mkdir(exist_ok=True)
    physical_parts = []
    for item in [*parts, *tasks]:
        path = internal.path(item['path'])
        shutil.copyfile(output.root / item['path'], path)
        physical_parts.append(item)
    synthetic = {**episode, 'length': physical, 'data_spans': [{
        'path': parts[0]['metadata']['source_data'], 'start': episode['first_index'],
        'stop': episode['first_index'] + physical, 'episode_start': 0}]}
    staged = prepare_physical({**work, 'episodes': [synthetic],
        'row_mapping': None}, internal, physical_parts)
    result = []
    feature = camera_feature_key(work['camera'], 'instance_segmentation')
    for namespace in ('instance_segmentation', 'instance_segmentation_reid'):
        selected = [item for item in staged if item['metadata']['kind'] == 'parquet_part'
                    and item['metadata']['namespace'] == namespace]
        if not selected:
            continue
        values = pa.concat_tables([pq.ParquetFile(internal.root / item['path']).read() for item in selected])[feature]
        projected = source.select(list(INDEX_COLUMNS)).append_column(feature, values.take(pa.array(mapping, type=pa.int64())))
        for span in episode['data_spans']:
            part = projected.slice(span['episode_start'], span['stop'] - span['start'])
            for batch in part.to_batches(max_chunksize=512):
                path = f'bounded/{namespace}/{len(result):06d}.parquet'
                pq.write_table(pa.Table.from_batches([batch]), output.path(path), compression='zstd')
                result.append({'path': path, 'logical_path': f"{namespace}/{work['dataset_key']}/{span['path']}",
                    'quality_status': 'passed', 'metadata': {'kind': 'parquet_part', 'namespace': namespace,
                        'source_data': span['path'], 'camera': work['camera'], 'dense': True}})
    for item in staged:
        if item['metadata']['kind'] == 'parquet_part':
            continue
        payload = json.loads((internal.root / item['path']).read_text())
        payload.update(data_spans=episode['data_spans'], row_mapping=work['row_mapping']['version'],
                       physical_frames=physical, target_rows=len(source),
                       usable_rows=sum(all(row[name] for name in work['row_mapping']['row']['valid']) for row in source.to_pylist()),
                       validity="payload retained on invalid rows; usable only where every declared validity flag is true")
        path = f"sync/{item['path']}"
        output.path(path).write_text(json.dumps(payload, ensure_ascii=False))
        result.append({**item, 'path': path})
    for item in artifacts:
        (output.root / item['path']).unlink()
    for name in ('physical-stage', 'frames', 'algorithm'):
        shutil.rmtree(output.root / name)
    return result
