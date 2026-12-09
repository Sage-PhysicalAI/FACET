"""Rebuild publication state from verified native delivery without copying media."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any
from uuid import uuid4

from loguru import logger

from dap.contracts import ObjectRef, fingerprint
from dap.execution.plan import output_store, result_store
from dap.outputs.coverage import list_outputs, task_outputs
from dap.outputs.delivery import delivery_key, published_snapshot
from dap.outputs.paths import catalog_prefix


def restore_native_baseline(plan: dict[str, Any], completed: set[str]) -> None:
    """Restore small metadata and references for compatible, delivered units.

    Native results keep their original provenance. Synthetic receipts describe
    delivered native coverage, never new inference. Large payloads remain in the
    destination; the local artifact store retrieves them only if assembly needs them.
    """
    state, native = output_store(plan['config']), result_store(plan['config'])
    mapping = plan['config']['output'].get('prefix_mapping', {})
    for catalog in plan['catalogs']:
        catalog_tasks = [task for task in plan['tasks']
                         if (task['node'], task['dataset_key']) == (catalog['node'], catalog['dataset_key'])]
        tasks = [task for task in catalog_tasks if task['unit_id'] in completed]
        prefix = catalog_prefix(catalog['node'], catalog['dataset_key'], mapping)
        key = delivery_key(catalog['node'], catalog['dataset_key'], mapping)
        try:
            record_ref = native.stat(key)
            record = native.read_json(key)
        except FileNotFoundError:
            if tasks:
                raise ValueError('Verified native coverage is missing its delivery record')
            record_ref = None
            record = {'files': {}, 'revision': 'empty-native-baseline'}
        else:
            if record.get('signature') != catalog['signature']:
                raise ValueError('Output root already holds results of a different computation; '
                                 'select a new output version')
        snapshot = published_snapshot(state, prefix)
        pointer_ref = None if snapshot is None else snapshot[2]
        has_missing_delivery = False
        if snapshot is not None:
            previous = snapshot[0]
            if previous['signature'] == catalog['signature']:
                try:
                    delivered = state.read_json(f'{prefix}/DELIVERED')
                except FileNotFoundError:
                    continue  # An unfinished upload still owns its local snapshot.
                has_missing_delivery = (delivered['revision'] == previous['revision']
                                        and not set(previous['units']) <= completed)
                if not has_missing_delivery:
                    continue
        if not tasks:
            if pointer_ref is None:
                continue
            if not has_missing_delivery and list_outputs({**plan, 'tasks': catalog_tasks}):
                raise ValueError('Existing native files are incompatible or incomplete; '
                                 'repair them or select a new output version')
        revision = uuid4().hex
        files = {}
        available = list_outputs({**plan, 'tasks': tasks}) if native.root is None else None
        for logical, item in record['files'].items():
            reference = ObjectRef(**item['reference'])
            if (native.root is not None and not native._path(reference.key).exists()
                    or available is not None and reference.key not in available):
                continue
            digest = item['sha256']
            local_key = f'_objects/native-baseline/{fingerprint([reference.key, digest])}'
            if logical.endswith('.json') or '/meta/' in logical:
                raw = native.read(reference.key, reference)
                local = state.write(local_key, raw)
                if local.etag != digest:
                    raise ValueError(f'Native metadata checksum changed: {logical}')
            else:
                local = state.reference_native(local_key, reference, digest)
            files[logical] = {**asdict(local), 'sha256': digest, 'logical_path': logical,
                              'metadata': item.get('metadata', {})}
            state.write_json(f'{prefix}/delivered/{fingerprint(logical)}.json', {
                'reference': asdict(reference), 'sha256': digest, 'revision': revision,
            })
        units = [task['unit_id'] for task in tasks]
        for task in tasks:
            receipt_key = f"_accepted/{task['unit_id']}.json"
            try:
                state.read_json(receipt_key)
            except FileNotFoundError:
                state.write_json(receipt_key, {
                    'schema_version': 1, 'status': 'accepted', 'unit_id': task['unit_id'],
                    'signature': task['signature'], 'node': task['node'],
                    'dataset_key': task['dataset_key'], 'camera': task['camera'],
                    'episodes': [episode['episode_index'] for episode in task['episodes']],
                    'episode_mappings': task['episodes'], 'params': task['params'],
                    'source_versions': task['files'], 'code_revision': None,
                    'origin': {'source': 'native_outputs', 'delivery_revision': record['revision']},
                    'artifacts': [files[path] for path in task_outputs(task)],
                }, create=True)
        manifest = {'schema_version': 1, 'revision': revision, 'parent': None,
                    'signature': catalog['signature'], 'units': units, 'files': files}
        manifest_key = f'{prefix}/revisions/{revision}/manifest.json'
        state.write_json(manifest_key, manifest, create=True)
        state.write_json(f'{prefix}/CURRENT', {
            'manifest': manifest_key, 'revision': revision, 'sha256': fingerprint(manifest),
        }, expected=pointer_ref.etag if pointer_ref else None, create=pointer_ref is None)
        # This record indexes compatible native coverage; output provenance is unchanged.
        restored_files = {logical: {**record['files'][logical], 'sha256': artifact['sha256'],
                                    'metadata': artifact['metadata']} for logical, artifact in files.items()}
        if record_ref is not None:
            native.write_json(key, {**record, 'signature': catalog['signature'], 'units': units,
                                   'files': restored_files}, expected=record_ref.etag)
        state.write_json(f'{prefix}/DELIVERED', {'revision': revision})
        logger.info('Restored native publication baseline node={} dataset={} units={}',
                    catalog['node'], catalog['dataset_key'], len(units))
