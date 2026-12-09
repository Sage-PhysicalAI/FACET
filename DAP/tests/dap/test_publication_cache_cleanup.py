"""Publication releases local payloads while unfinished inference stays reusable."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from dap.contracts import ObjectRef
from dap.execution.plan import output_store
from dap.outputs.publication import Publisher, accept, accepted
from dap.storage.local_artifacts import LocalArtifactStore
from dap.storage.objects import ConflictError, ObjectStore


def test_assembled_payload_and_input_fragments_are_released(
    run_config: dict[str, Any], tmp_path: Path,
) -> None:
    """A published group needs neither assembled bytes nor inference fragments."""
    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'native'))
    path = tmp_path / 'payload'
    path.write_bytes(b'fragment')
    fragment = store.upload_unique('_units/one/attempt/fragment.parquet', path)
    accept(store, {'unit_id': 'one', 'signature': 'sig', 'status': 'accepted', 'artifacts': [fragment]})
    path.write_bytes(b'assembled')
    final = store.upload_unique('_objects/assembled/data.parquet', path)
    publisher = Publisher(store, 'clip', 'dataset', 'sig', destination=public)
    publisher.publish(['one'], lambda _: {'clip/dataset/data/file.parquet': final})
    assert not store._path(fragment['key']).exists()
    assert not store._path(final['key']).exists()
    restarted = LocalArtifactStore(store.uri, public)
    assert accepted(restarted, 'one', 'sig') is not None
    reference = ObjectRef(**{key: final.get(key) for key in ('key', 'etag', 'size', 'version_id')})
    restored = tmp_path / 'restored'
    restarted.download(reference, restored)
    assert restored.read_bytes() == b'assembled'
    assert not list(public.list('_dap_recovery'))
    public.write('clip/dataset/data/file.parquet', b'foreign')
    with pytest.raises(ConflictError, match='changed after cache cleanup'):
        accepted(LocalArtifactStore(store.uri, public), 'one', 'sig')


def test_partial_upload_releases_only_delivered_final_bytes(
    run_config: dict[str, Any], tmp_path: Path,
) -> None:
    """Failure of a later file retains unfinished assembly inputs for retry."""
    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'native'))
    path = tmp_path / 'payload'
    path.write_bytes(b'fragment')
    fragment = store.upload_unique('_units/one/attempt/part.parquet', path)
    accept(store, {'unit_id': 'one', 'signature': 'sig', 'status': 'accepted', 'artifacts': [fragment]})
    path.write_bytes(b'first')
    first = store.upload_unique('_objects/first/data.parquet', path)
    path.write_bytes(b'second')
    second = store.upload_unique('_objects/second/data.parquet', path)
    publish = public.publish_file

    def interrupt(key: str, local: Path, *, expected: str | None, sha256: str | None = None) -> ObjectRef:
        """Fail after the first successful upload has already freed its cache."""
        if key.endswith('z.parquet'):
            assert not store._path(first['key']).exists()
            raise OSError('second upload interrupted')
        return publish(key, local, expected=expected, sha256=sha256)

    publisher = Publisher(store, 'clip', 'dataset', 'sig', destination=public)
    with patch.object(public, 'publish_file', interrupt):
        with pytest.raises(OSError, match='second upload interrupted'):
            publisher.publish(['one'], lambda _: {
                'clip/dataset/data/a.parquet': first, 'clip/dataset/data/z.parquet': second,
            })
    assert store._path(fragment['key']).exists()
    assert store._path(second['key']).exists()
    publisher.publish(['one'], lambda _: pytest.fail('reuse committed assembly'))
    assert not store._path(fragment['key']).exists()
    assert not store._path(second['key']).exists()


def test_cleanup_preserves_unpublished_units(
    run_config: dict[str, Any], tmp_path: Path,
) -> None:
    """A catalog cannot remove another unit's unpublished cache."""
    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'native'))
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    artifacts = {}
    for unit in ('complete', 'pending'):
        artifact = store.upload_unique(f'_units/{unit}/attempt/part.parquet', path)
        accept(store, {'unit_id': unit, 'signature': 'sig', 'status': 'accepted', 'artifacts': [artifact]})
        artifacts[unit] = artifact
    Publisher(store, 'clip', 'dataset', 'sig', destination=public).publish(
        ['complete'], lambda _: {'clip/dataset/data/file.parquet': artifacts['complete']})
    assert not store._path(artifacts['complete']['key']).exists()
    assert store._path(artifacts['pending']['key']).exists()


def test_video_acceptance_removes_duplicate_fragment_checkpoints(
    run_config: dict[str, Any],
) -> None:
    """Accepted full-file receipts already own every fragment needed for retry."""
    from dap.execution.plan import build_plan
    from dap.execution.resident import ResidentClient
    from dap.execution.worker import Worker
    from tests.dap.test_video_file_scheduling import video_config

    config = video_config(run_config, 'optical_flow')
    task = build_plan(config)['tasks'][0]
    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
                                    'tests.dap.fake_models:FlowFixture', task['params'], 60)
    try:
        receipt = worker.execute(task)
    finally:
        worker.close()
    store = output_store(config)
    assert not list(store.list('_video_fragments'))
    assert all(store._path(artifact['key']).is_file() for artifact in receipt['artifacts'])
    referenced = {artifact['key'] for artifact in receipt['artifacts']}
    assert set(store.list('_units')) == referenced


def test_delivery_and_cleanup_reuse_the_accepted_checksum(
    run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploading and deleting accepted bytes never hash the same payload again."""
    import dap.storage.objects as objects

    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'native'))
    path = tmp_path / 'payload'
    path.write_bytes(b'validated once')
    artifact = store.upload_unique('_objects/result.parquet', path)
    cached = store._path(artifact['key'])
    original = objects.file_hash

    def hash_control_files(local: Path) -> str:
        """Allow small control hashes but reject a second payload scan."""
        assert local != cached, 'accepted payload hashed twice'
        return original(local)

    monkeypatch.setattr(objects, 'file_hash', hash_control_files)
    monkeypatch.setattr('dap.outputs.publication.file_hash', hash_control_files)
    Publisher(store, 'clip', 'dataset', 'sig', destination=public).publish(
        ['one'], lambda _: {'clip/dataset/data/file.parquet': artifact})
    assert not cached.exists()


def test_incremental_delivery_does_not_recheck_previous_payloads(
    run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second increment only queries the newly introduced native path."""
    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'native'))
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    first = store.upload_unique('_objects/first.parquet', path)
    publisher = Publisher(store, 'clip', 'dataset', 'sig', destination=public)
    logical = 'clip/dataset/data/first.parquet'
    publisher.publish(['one'], lambda _: {logical: first})
    second = store.upload_unique('_objects/second.parquet', path)
    original = public.stat

    def stat_new_files(key: str) -> ObjectRef:
        """Reject a repeated HEAD/hash for the already delivered first file."""
        assert key != logical, 'previous output checked again'
        return original(key)

    monkeypatch.setattr(public, 'stat', stat_new_files)
    publisher.publish(['two'], lambda _: {'clip/dataset/data/second.parquet': second})
    assert not store._path(second['key']).exists()


def test_recovery_cleans_old_completed_payloads_without_another_native_audit(
    run_config: dict[str, Any], tmp_path: Path,
) -> None:
    """A verified native result is sufficient to delete an old retained cache."""
    from dap.contracts import fingerprint
    from dap.outputs.cache import release_completed_catalogs

    store = output_store(run_config)
    public = store.destination
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    artifact = store.upload_unique('_objects/result.parquet', path)
    Publisher(store, 'clip', 'dataset', 'sig', destination=public).publish(
        ['one'], lambda _: {'clip/dataset/data/file.parquet': artifact})
    store._path(artifact['key']).write_bytes(path.read_bytes())
    store._path(f"_released/{fingerprint(artifact['key'])}.json").unlink()
    plan = {'config': run_config, 'catalogs': [{'node': 'clip', 'dataset_key': 'dataset', 'signature': 'sig'}]}
    with patch.object(ObjectStore, 'stat', side_effect=AssertionError('second native audit')):
        release_completed_catalogs(plan, {'one'})
    assert not store._path(artifact['key']).exists()


def test_missing_cache_receipt_is_replaced_after_recomputation(
    run_config: dict[str, Any], tmp_path: Path,
) -> None:
    """An unusable old receipt cannot defeat a newly computed valid attempt."""
    store = output_store(run_config)
    path = tmp_path / 'payload'
    path.write_bytes(b'old')
    first = store.upload_unique('_units/one/first/data.parquet', path)
    receipt = {'unit_id': 'one', 'signature': 'sig', 'status': 'accepted', 'artifacts': [first]}
    accept(store, receipt)
    store._path(first['key']).unlink()
    assert accepted(store, 'one', 'sig') is None
    path.write_bytes(b'new')
    second = store.upload_unique('_units/one/second/data.parquet', path)
    replacement = {**receipt, 'artifacts': [second]}
    assert accept(store, replacement) == replacement
    assert accepted(store, 'one', 'sig') == replacement


def test_missing_native_and_released_cache_can_be_recomputed(
    run_config: dict[str, Any],
) -> None:
    """Recovery reopens a delivered snapshot when both durable copies are gone."""
    from dap.execution.plan import build_plan
    from dap.execution.progress import completed_native_units
    from dap.execution.resident import ResidentClient
    from dap.execution.worker import Worker
    from dap.outputs.assembly import assemble_catalog
    from dap.outputs.native_baseline import restore_native_baseline
    from dap.outputs.coverage import task_outputs
    from tests.dap.test_video_file_scheduling import video_config

    config = video_config(run_config, 'optical_flow')
    plan = build_plan(config)
    task = plan['tasks'][0]
    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
                                    'tests.dap.fake_models:FlowFixture', task['params'], 60)
    try:
        worker.execute(task)
        assemble_catalog(config, plan['catalogs'][0])
        store = output_store(config)
        store.destination._path(task_outputs(task)[0]).unlink()
        completed = completed_native_units(plan)
        assert completed == set()
        restore_native_baseline(plan, completed)
        worker.execute(task)
        assemble_catalog(config, plan['catalogs'][0])
    finally:
        worker.close()
    assert completed_native_units(plan) == {task['unit_id']}


def test_recovery_finishes_instance_fragment_cleanup(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Native completion still triggers cleanup interrupted before raw deletion."""
    from dap.execution.plan import build_plan
    from dap.execution.progress import completed_native_units
    from dap.outputs.assembly import assemble_catalog
    from dap.outputs.cache import release_completed_catalogs
    from tests.dap.test_instance_cameras import execute_camera
    from tests.dap.test_instance_local_cache import local_config

    config = local_config(run_config, lerobot_root, tmp_path)
    plan = build_plan(config)
    receipts = [execute_camera(config, task) for task in plan['tasks']]
    original = LocalArtifactStore.release

    def interrupt(store: LocalArtifactStore, artifact: dict[str, Any], published: list[ObjectRef], *,
                  native: ObjectRef | None = None) -> None:
        """Fail raw-fragment cleanup after successful native file delivery."""
        if native is None:
            raise OSError('raw cleanup interrupted')
        original(store, artifact, published, native=native)

    with patch.object(LocalArtifactStore, 'release', interrupt):
        with pytest.raises(OSError, match='raw cleanup interrupted'):
            assemble_catalog(config, plan['catalogs'][0])
    completed = completed_native_units(plan)
    assert completed == {task['unit_id'] for task in plan['tasks']}
    release_completed_catalogs(plan, completed)
    store = output_store(config)
    assert not any(store._path(artifact['key']).exists() for receipt in receipts
                   for artifact in receipt['artifacts'] if artifact['metadata']['kind'] == 'parquet_part')
