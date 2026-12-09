"""Release delivered payloads while keeping unpublished work on local disk."""

from __future__ import annotations

import shutil
from typing import Any

from filelock import FileLock

from loguru import logger

from dap.contracts import ObjectRef, fingerprint
from dap.registry import NodeDefinition, declared, load
from dap.storage.local_artifacts import LocalArtifactStore


def release_delivered_file(store: LocalArtifactStore, logical: str,
                           artifact: dict[str, Any], native: ObjectRef) -> None:
    """Delete a delivered payload using its upload acknowledgement.

    Small JSON and catalog metadata stay local for incremental assembly. No
    intermediate payload is uploaded to a second remote recovery location.
    """
    if '/meta/' in logical or logical.endswith('.json'):
        return
    if not store._path(artifact['key']).exists():
        return
    store.acknowledge_publication(native)
    store.release(artifact, [native], native=native)


def release_published_units(store: LocalArtifactStore, prefix: str,
                            manifest: dict[str, Any], unit_ids: list[str] | None = None) -> None:
    """Drop inference inputs only after every native file has been delivered.

    Instance camera/prepared fragments remain owned by their file-group cleanup,
    which knows the paired native and ReID dependencies.
    """
    payloads = {logical: artifact for logical, artifact in manifest['files'].items()
                if '/meta/' not in logical and not logical.endswith('.json')}
    if not payloads:
        return
    native: dict[str, ObjectRef] = {}

    def delivered(logical: str) -> ObjectRef:
        """Read each needed upload acknowledgement once, without querying S3."""
        if logical not in native:
            journal = store.read_json(f'{prefix}/delivered/{fingerprint(logical)}.json')
            native[logical] = ObjectRef(**journal['reference'])
            store.acknowledge_publication(native[logical])
        return native[logical]

    if unit_ids is None:
        for logical, artifact in payloads.items():
            if store._path(artifact['key']).exists():
                release_delivered_file(store, logical, artifact, delivered(logical))
    released_bytes = 0
    final_keys = {item['key'] for item in manifest['files'].values()}
    for unit in manifest['units'] if unit_ids is None else unit_ids:
        try:
            receipt = store.read_json(f'_accepted/{unit}.json')
        except FileNotFoundError:
            continue
        if receipt['signature'] != manifest['signature']:
            continue
        discard_video_checkpoints(store, receipt)
        if (declared(receipt.get('node')) or NodeDefinition).publishes_partial_groups:
            continue
        fragments = [artifact for artifact in receipt['artifacts']
                     if artifact['key'] not in final_keys and not artifact['key'].endswith('.json')
                     and store._path(artifact['key']).exists()]
        if not fragments:
            continue
        paths = {item['logical_path'] for item in receipt['artifacts']
                 if item.get('logical_path') in payloads} or set(payloads)
        references = [delivered(path) for path in sorted(paths)]
        for artifact in fragments:
            released_bytes += artifact['size']
            store.release(artifact, references)
        store._path(f'_activity/{unit}.json').unlink(missing_ok=True)
    if released_bytes:
        logger.info('Released published inference cache catalog={} bytes={}', prefix, released_bytes)


def discard_video_checkpoints(store: LocalArtifactStore, receipt: dict[str, Any]) -> None:
    """Remove duplicate episode checkpoints once a complete file is accepted."""
    if receipt.get('kind') != 'video_file':
        return
    assert store.root is not None
    for episode in receipt['video_episode_mappings']:
        fragment = fingerprint({'contract': 'video-fragment',
                                'file_unit': receipt['unit_id'], 'episode': episode})
        checkpoint = store._path(f'_video_fragments/{fragment}.json')
        if not checkpoint.exists():
            continue
        locks = store.root / '.video-fragment-locks'
        locks.mkdir(parents=True, exist_ok=True)
        with FileLock(str(locks / fragment)):
            directory = store._path(f'_units/{fragment}')
            if directory.exists():
                shutil.rmtree(directory)
            checkpoint.unlink(missing_ok=True)


def release_completed_catalogs(plan: dict[str, Any], completed: set[str]) -> None:
    """Release local payloads of catalogs whose delivery records prove completion."""
    from dap.execution.plan import output_store
    from dap.outputs.paths import catalog_prefix

    store = output_store(plan['config'])
    mapping = plan['config']['output'].get('prefix_mapping', {})
    for catalog in plan['catalogs']:
        prefix = catalog_prefix(catalog['node'], catalog['dataset_key'], mapping)
        if not store._path(f'{prefix}/CURRENT').is_file():
            continue
        with FileLock(str(store._path(f'{prefix}/.delivery.lock'))):
            try:
                pointer = store.read_json(f'{prefix}/CURRENT')
                delivered = store.read_json(f'{prefix}/DELIVERED')
                manifest = store.read_json(pointer['manifest'])
            except FileNotFoundError:
                continue
            if fingerprint(manifest) != pointer['sha256']:
                raise ValueError('Published manifest checksum mismatch')
            if (delivered['revision'] != manifest['revision']
                    or manifest['signature'] != catalog['signature']
                    or not set(manifest['units']) <= completed):
                continue
            release_published_units(store, prefix, manifest)
            cleanup = declared(catalog['node']).group_cleanup
            if cleanup:
                from dap.outputs.publication import Publisher

                cleanup = load(cleanup)
                publisher = Publisher(store, catalog['node'], catalog['dataset_key'], catalog['signature'],
                                      destination=store.destination, prefix_mapping=mapping)
                for group in catalog.get('file_groups', []):
                    if not set(group['members']) <= set(manifest['units']):
                        continue
                    try:
                        result = store.read_json(f"_accepted/{group['unit_id']}.json")
                    except FileNotFoundError:
                        continue
                    if result['signature'] == catalog['signature']:
                        cleanup(store, publisher, group, result)
