"""Assemble episode-camera video fragments into native source-file layouts."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.media.row_mapping import sidecar_path
from dap.registry import definition
from dap.media.video import concat_segments
from dap.storage.objects import ConflictError, ObjectStore


def source_video_sidecars(source: ObjectStore, store: ObjectStore,
                          receipts: list[dict[str, Any]], scratch: Path) -> dict[str, dict[str, Any]]:
    """Deliver pinned source row-to-video mappings beside derived videos."""
    result = {}
    for receipt in receipts:
        if receipt.get('kind') != 'video_file' or not receipt.get('row_mapping'):
            continue
        key = sidecar_path(receipt['video_path'])
        if key not in receipt['source_versions']:
            continue
        camera = receipt['camera']
        feature = definition(receipt['node']).feature_key(camera)
        logical = f"{receipt['node']}/{receipt['dataset_key']}/{key.replace(camera, feature, 1)}"
        if logical in result:
            continue
        path = scratch / 'source-video-sidecars' / key
        source.download(ObjectRef(**receipt['source_versions'][key]), path)
        uploaded = store.upload_unique(f'_objects/{uuid4().hex}/video.parquet', path)
        result[logical] = {**uploaded, 'logical_path': logical,
                           'metadata': {'kind': 'metadata', 'source_video': receipt['video_path']}}
    return result


def finalize_physical_videos(store: ObjectStore, receipts: list[dict[str, Any]],
                             videos: dict[str, dict[str, Any]], scratch: Path) -> dict[str, dict[str, Any]]:
    """Bind full-file recovery evidence to public sidecars before delivery."""
    from dap.execution.video_tasks import VIDEO_WORK_CONTRACT
    from dap.media.selection import video_frame_mapping

    result = dict(videos)
    for receipt in receipts:
        if receipt.get('kind') != 'video_file':
            continue
        camera = receipt['camera']
        feature = definition(receipt['node']).feature_key(camera)
        logical = f"{receipt['node']}/{receipt['dataset_key']}/{receipt['video_path'].replace(camera, feature, 1)}"
        suffix = definition(receipt['node']).report_suffix
        artifact = result[logical + suffix]
        reference = ObjectRef(**{key: artifact.get(key) for key in ('key', 'etag', 'size', 'version_id')})
        payload = json.loads(store.read(reference.key, reference))
        mapping = video_frame_mapping(receipt['video_episode_mappings'], camera, receipt['video_path'])
        if (any(span['source_start'] != span['output_start'] or span['source_stop'] != span['output_stop'] for span in mapping)
                or mapping[-1]['output_stop'] != receipt['video_frames']
                or payload['frames'] != receipt['video_frames']
                or payload.get('frame_mapping') != mapping
                or result[logical]['metadata']['frame_mapping'] != mapping):
            raise ValueError('Physical video output has missing, repeated or compacted frame ranges')
        payload.update(work_contract=VIDEO_WORK_CONTRACT, video_timeline='physical_source_video',
                       source_video=payload.get('source_video', payload.get('input')),
                       frame_mapping=mapping, source_versions=receipt['source_versions'],
                       params=receipt['params'], code_revision=payload.get('code_revision')
                       if receipt.get('origin', {}).get('source') == 'native_outputs' else receipt['code_revision'],
                       video_bytes=result[logical]['size'])
        path = scratch / 'physical-reports' / f'{uuid4().hex}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        uploaded = store.upload_unique(f'_objects/{uuid4().hex}/report.json', path)
        result[logical + suffix] = {**uploaded, 'logical_path': logical + suffix, 'metadata': artifact['metadata']}
    return result


def assemble_videos(store: ObjectStore, receipts: list[dict[str, Any]],
                    scratch: Path, published: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Concatenate complete selected ranges and persist their compact mappings.

    Callers admit only complete publication groups. The codec is copied without
    re-encoding, and source intervals remain explicit even when gaps are removed.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for receipt in receipts:
        for artifact in receipt['artifacts']:
            if artifact['metadata']['kind'] == 'video':
                grouped[artifact['logical_path']].append(artifact)

    def assemble(item: tuple[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        """Assemble one independent final video without publishing shared metadata."""
        logical, artifacts = item
        result = {}
        if logical in published:
            previous = published[logical]['metadata']['frame_mapping']
            identity = lambda span: tuple(span[key] for key in
                ('episode_index', 'episode_start', 'source_start', 'source_stop'))
            existing = {identity(span) for span in previous}
            if any(identity(span) not in existing for artifact in artifacts
                   for span in artifact['metadata']['frame_mapping']):
                raise ConflictError(f"Different selections target the same file; use a new output version: {logical}")
            return result
        artifacts.sort(key=lambda item: item['metadata']['frame_mapping'][0]['source_start'])
        segments = []
        mapping = []
        cursor = 0
        for artifact in artifacts:
            local = scratch / 'segments' / f'{uuid4().hex}.mp4'
            store.download(ObjectRef(**{key: artifact.get(key) for key in ('key', 'etag', 'size', 'version_id')}), local)
            spans = artifact['metadata']['frame_mapping']
            count = sum(span['output_stop'] - span['output_start'] for span in spans)
            segments.append((cursor, cursor + count, local))
            for span in spans:
                mapping.append({**span, 'output_start': cursor + span['output_start'],
                                'output_stop': cursor + span['output_stop']})
            cursor += count
        path = scratch / 'assembled' / logical
        details = concat_segments(segments, path, cursor, decode_threads=4, validation_executor=validation_pool)
        metadata = {**artifacts[0]['metadata'], 'frame_mapping': mapping, 'video_info': details, 'frames': cursor}
        uploaded = store.upload_unique(f'_objects/{uuid4().hex}/video.mp4', path)
        result[logical] = {**uploaded, 'logical_path': logical, 'metadata': metadata}
        node = receipts[0]['node']
        spec = definition(node)
        suffix = spec.report_suffix
        report_logical = logical + suffix
        # Retain model-specific report fields, replacing only aggregate coverage.
        reports = [item for receipt in receipts for item in receipt['artifacts']
                   if item['logical_path'] == report_logical]
        if not reports:
            raise ValueError(f'Video fragment lacks its public mapping: {logical}')
        payloads = []
        for item in reports:
            reference = ObjectRef(**{key: item.get(key) for key in ('key', 'etag', 'size', 'version_id')})
            payloads.append(json.loads(store.read(reference.key, reference)))
        report = dict(payloads[0])
        report.update(frame_mapping=mapping, frames=cursor)
        report_metadata = dict(reports[0]['metadata'])
        if spec.report_merge:
            from dap.registry import load

            load(spec.report_merge)(report, reports, payloads, details, path)
            for key in ('started_unix', 'finished_unix', 'model_load_seconds', 'acceleration_setup_seconds'):
                report_metadata[key] = report[key]
        report_path = scratch / 'reports' / (uuid4().hex + '.json')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))
        uploaded = store.upload_unique(f'_objects/{uuid4().hex}/report.json', report_path)
        result[report_logical] = {**uploaded, 'logical_path': report_logical,
                                'metadata': report_metadata}
        return result

    result = {}
    if store.root is None:
        store._s3()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix='video-validation') as validation_pool, \
            ThreadPoolExecutor(max_workers=4, thread_name_prefix='video-assembly') as assembly_pool:
        for videos in assembly_pool.map(assemble, grouped.items()):
            result.update(videos)
    return result
