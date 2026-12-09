"""Small native delivery receipts, independent of local inference caches."""

from __future__ import annotations

from dataclasses import asdict
import os
from typing import Any

from loguru import logger

from dap.contracts import ObjectRef, fingerprint
from dap.execution.plan import output_store, result_store
from dap.outputs.coverage import list_outputs, task_outputs
from dap.outputs.paths import catalog_prefix
from dap.registry import definition
from dap.media.row_mapping import sidecar_path
from dap.storage.objects import ConflictError, ObjectStore


def delivery_key(node: str, dataset: str, mapping: dict[str, str]) -> str:
    """Locate one catalog's delivery record without binding its execution job."""
    return f"_dap_delivery/{fingerprint([node, dataset, mapping])}.json"


def commit_delivery(store: ObjectStore, key: str, signature: str, units: list[str],
                    files: dict[str, dict[str, Any]], revision: str) -> None:
    """Commit coverage after all required file uploads have succeeded.

    ``files`` contains upload responses, not a second content audit. Conditional
    writes reject concurrent or incompatible writers in the same namespace.
    """
    try:
        previous = store.stat(key)
        record = store.read_json(key)
        if record.get('signature') != signature:
            raise ConflictError('Delivery belongs to different computation; use a new output version')
        units = sorted(set(units) | set(record['units']))
        files = {**record['files'], **files}
    except FileNotFoundError:
        previous = None
    record = {'schema_version': 1, 'signature': signature, 'revision': revision,
              'units': sorted(set(units)), 'files': files}
    store.write_json(key, record, expected=previous.etag if previous else None, create=previous is None)


def delivered_file(reference: ObjectRef, store: ObjectStore) -> dict[str, Any]:
    """Describe a successful upload without re-reading its bytes."""
    result: dict[str, Any] = {'reference': asdict(reference)}
    if store.root is not None:
        result['local_identity'] = local_identity(store._path(reference.key).stat())
    return result


def local_identity(info: os.stat_result) -> list[int]:
    """Return the filesystem identity recorded beside a delivered local file."""
    return [info.st_size, info.st_mtime_ns, info.st_ino]


def published_snapshot(store: ObjectStore, prefix: str) -> tuple[dict[str, Any], dict[str, Any], ObjectRef] | None:
    """Read a catalog's current manifest, its pointer and the pointer's reference.

    Returns:
        ``(manifest, pointer, pointer_reference)``, or ``None`` before the first publication.
        The manifest checksum is not verified here; callers decide how a mismatch is handled.
    """
    try:
        pointer_ref = store.stat(f'{prefix}/CURRENT')
        pointer = store.read_json(f'{prefix}/CURRENT')
        manifest = store.read_json(pointer['manifest'])
    except FileNotFoundError:
        return None
    return manifest, pointer, pointer_ref


def _delivered_unchanged(store: ObjectStore, available: dict[str, ObjectRef],
                         item: dict[str, Any]) -> bool:
    """Compare a delivered file with its recorded identity without reading it."""
    reference = ObjectRef(**item['reference'])
    if store.root is None:
        current = available.get(reference.key)
        return current is not None and (current.etag, current.size) == (reference.etag, reference.size)
    try:
        info = store._path(reference.key).stat()
    except FileNotFoundError:
        return False
    return item.get('local_identity') == local_identity(info)


def delivery_state(plan: dict[str, Any]) -> set[str]:
    """Return units whose recorded delivery is complete and unchanged.

    S3 uses batched object listings; local results use recorded file attributes.
    Delivery records are the only proof of publication: outputs without a record
    for this computation's signature are never adopted.
    """
    store = result_store(plan['config'])
    mapping = plan['config']['output'].get('prefix_mapping', {})
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for catalog in plan['catalogs']:
        key = delivery_key(catalog['node'], catalog['dataset_key'], mapping)
        try:
            record = store.read_json(key)
        except FileNotFoundError:
            continue
        if record.get('schema_version') != 1:
            raise ValueError(f'Unsupported delivery record: {key}')
        if record.get('signature') != catalog['signature']:
            logger.info('Ignoring delivery record of a different computation: {}', key)
            continue
        records[catalog['node'], catalog['dataset_key']] = {**record, 'units': set(record['units'])}
    if not records:
        return set()
    available = list_outputs(plan) if store.root is None else {}
    completed = set()
    for task in plan['tasks']:
        record = records.get((task['node'], task['dataset_key']))
        if record is None or task['unit_id'] not in record['units']:
            continue
        required = set(task_outputs(task))
        # Shared metadata must have reached the destination before any unit counts.
        required.update(path for path in record['files'] if '/meta/' in path or not path.endswith(('.mp4', '.parquet')))
        if task.get('kind') == 'video_file':
            logical = next(iter(task_outputs(task)))
            required.add(logical + definition(task['node']).report_suffix)
            if sidecar_path(task['video_path']) in task['files']:
                required.add(sidecar_path(logical))
        if all(path in record['files'] and _delivered_unchanged(store, available, record['files'][path])
               for path in required):
            completed.add(task['unit_id'])
    return completed


def committed_units(plan: dict[str, Any]) -> set[str]:
    """Read this run's committed coverage without querying native payloads."""
    state = output_store(plan['config'])
    mapping = plan['config']['output'].get('prefix_mapping', {})
    completed: set[str] = set()
    for catalog in plan['catalogs']:
        prefix = catalog_prefix(catalog['node'], catalog['dataset_key'], mapping)
        try:
            delivered = state.read_json(f'{prefix}/DELIVERED')
        except FileNotFoundError:
            continue
        snapshot = published_snapshot(state, prefix)
        if snapshot is None:
            continue
        manifest, pointer, _ = snapshot
        if (delivered['revision'] == manifest['revision']
                and manifest['signature'] == catalog['signature']
                and fingerprint(manifest) == pointer['sha256']):
            completed.update(manifest['units'])
    return completed & {task['unit_id'] for task in plan['tasks']}


def invalidate_missing_deliveries(plan: dict[str, Any], completed: set[str]) -> None:
    """Reopen local publication when native verification found missing outputs."""
    state = output_store(plan['config'])
    mapping = plan['config']['output'].get('prefix_mapping', {})
    selected = {task['unit_id'] for task in plan['tasks']}
    for catalog in plan['catalogs']:
        prefix = catalog_prefix(catalog['node'], catalog['dataset_key'], mapping)
        snapshot = published_snapshot(state, prefix)
        if snapshot is None:
            continue
        try:
            delivered = state.stat(f'{prefix}/DELIVERED')
        except FileNotFoundError:
            continue
        if set(snapshot[0]['units']) & selected - completed:
            state.delete(f'{prefix}/DELIVERED', expected=delivered.etag)
