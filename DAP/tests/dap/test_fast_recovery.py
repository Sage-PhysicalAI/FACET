"""Regression coverage for metadata-only planning and durable delivery recovery."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from dap.contracts import ObjectRef
from dap.execution.plan import build_plan, source_store
from dap.provenance import computation_revision
from dap.storage.objects import ConflictError, ObjectStore


@pytest.fixture
def delivered_plan(run_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Publish a small real file group without model inference."""
    from dap.execution.plan import output_store, result_store
    from dap.outputs.publication import Publisher
    from dap.outputs.coverage import task_outputs

    plan = build_plan(run_config)
    catalog = plan['catalogs'][0]
    task = plan['tasks'][0]
    logical = task_outputs(task)[0]
    local = tmp_path / 'payload'
    local.write_bytes(b'fixture')
    state = output_store(run_config)
    artifact = state.upload_unique('_objects/payload', local)
    files = {path: artifact for path in (logical, logical + '.selection.json',
             f"{task['node']}/{task['dataset_key']}/meta/info.json")}
    Publisher(state, catalog['node'], catalog['dataset_key'], catalog['signature'],
              destination=result_store(run_config)).publish([task['unit_id']], lambda _: files)
    return plan


def test_delivery_survives_lost_local_state_without_content_reads(delivered_plan: dict[str, Any],
                                                                  tmp_path: Path) -> None:
    """Remote/native delivery alone is sufficient for a new execution directory."""
    from dap.outputs.delivery import delivery_state

    delivered_plan['config']['output']['state_uri'] = str(tmp_path / 'new-state')
    with patch('dap.storage.objects.file_hash', side_effect=AssertionError('content hash')):
        done = delivery_state(delivered_plan)
    assert done == {task['unit_id'] for task in delivered_plan['tasks']}


def test_missing_video_is_not_completed_by_delivery_record(delivered_plan: dict[str, Any]) -> None:
    """An incomplete physical video never contributes delivered episode coverage."""
    from dap.execution.plan import result_store
    from dap.execution.progress import plan_progress
    from dap.outputs.coverage import task_outputs

    result_store(delivered_plan['config'])._path(task_outputs(delivered_plan['tasks'][0])[0]).unlink()
    result = plan_progress(delivered_plan)
    assert result['completed_episodes'] == 0
    assert result['published'] == 0


def test_finishing_uses_acknowledgements_not_audit(delivered_plan: dict[str, Any]) -> None:
    """Final status performs no content audit or native object listing."""
    from dap.execution.runner import _run_result

    with patch('dap.outputs.delivery.delivery_state', side_effect=AssertionError('remote scan')):
        result = _run_result(delivered_plan, len(delivered_plan['tasks']), 0, [], set())
    assert result['status'] == 'complete'


def test_failed_upload_never_commits_remote_delivery(tmp_path: Path) -> None:
    """Partial data cannot produce a success receipt even when CURRENT exists."""
    from dap.outputs.publication import Publisher
    from dap.outputs.delivery import delivery_key

    state, output = ObjectStore(str(tmp_path / 'state')), ObjectStore(str(tmp_path / 'output'))
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    artifact = state.upload_unique('_objects/one', path)
    publisher = Publisher(state, 'clip', 'ds', 'signature', destination=output)
    with patch.object(output, 'publish_file', side_effect=OSError('upload interrupted')):
        with pytest.raises(OSError):
            publisher.publish(['one'], lambda _: {'clip/ds/data/one.parquet': artifact})
    assert not output._path(delivery_key('clip', 'ds', {})).exists()
    publisher.publish(['one'], lambda _: pytest.fail('must reuse assembled bytes'))
    assert output.read_json(delivery_key('clip', 'ds', {}))['units'] == ['one']


def test_new_accepted_artifacts_do_not_rehash(tmp_path: Path) -> None:
    """Durable artifact attributes avoid repeated hashing without hiding truncation."""
    from dap.outputs.publication import accept, accepted

    store = ObjectStore(str(tmp_path / 'state'))
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    artifact = store.upload_unique('_units/one/file', path)
    receipt = {'unit_id': 'one', 'signature': 'sig', 'status': 'accepted', 'artifacts': [artifact]}
    accept(store, receipt)
    with patch('dap.storage.objects.file_hash', side_effect=AssertionError('rehash')):
        assert accepted(store, 'one', 'sig') == receipt
        store._path(artifact['key']).write_bytes(b'x')
        with pytest.raises(ConflictError):
            accepted(store, 'one', 'sig')


def test_accepted_artifact_attribute_change_checks_content(tmp_path: Path) -> None:
    """Timestamp drift preserves identical cache bytes but never hides changed content."""
    import os
    from dap.outputs.publication import accept, accepted

    store = ObjectStore(str(tmp_path / 'state'))
    path = tmp_path / 'payload'
    path.write_bytes(b'payload')
    artifact = store.upload_unique('_units/one/file', path)
    receipt = {'unit_id': 'one', 'signature': 'sig', 'status': 'accepted', 'artifacts': [artifact]}
    accept(store, receipt)
    cached = store._path(artifact['key'])
    timestamp = cached.stat().st_mtime_ns + 1_000_000_000
    os.utime(cached, ns=(timestamp, timestamp))
    assert accepted(store, 'one', 'sig') == receipt
    cached.write_bytes(b'changed')
    with pytest.raises(ConflictError, match='Accepted artifact changed'):
        accepted(store, 'one', 'sig')


def test_video_planning_never_hashes_media(run_config: dict[str, Any]) -> None:
    """Planning may read metadata but must not scan immutable source videos."""
    from dap.storage.objects import file_hash

    def metadata_hash(path: Path) -> str:
        """Reject accidental full video reads in the planning path."""
        assert path.suffix != '.mp4'
        return file_hash(path)

    with patch('dap.storage.objects.file_hash', side_effect=metadata_hash):
        plan = build_plan(run_config)
    videos = [ref for task in plan['tasks'] for key, ref in task['files'].items() if key.endswith('.mp4')]
    assert videos and all(ref['etag'].startswith('local-video:') for ref in videos)


def test_video_copy_checks_attributes_without_hashing(run_config: dict[str, Any], tmp_path: Path) -> None:
    """A lightweight reference still rejects changed inputs before copying."""
    store = source_store(run_config, str(tmp_path / 'source'))
    store.root.mkdir()
    video = store.root / 'video.mp4'
    video.write_bytes(b'video')
    with patch('dap.storage.objects.file_hash', side_effect=AssertionError('media hash')):
        ref = store.stat('video.mp4')
        store.download(ref, tmp_path / 'copy.mp4')
        video.write_bytes(b'changed')
        with pytest.raises(ConflictError):
            store.download(ref, tmp_path / 'changed.mp4')
    assert (tmp_path / 'copy.mp4').read_bytes() == b'video'


def test_legacy_video_reference_keeps_content_validation(tmp_path: Path) -> None:
    """Old SHA references remain readable without relabelling historical plans."""
    store = ObjectStore(str(tmp_path / 'source'), {'immutable_videos': True})
    store.root.mkdir()
    path = store.root / 'video.mp4'
    path.write_bytes(b'old')
    from dap.storage.objects import file_hash

    ref = ObjectRef('video.mp4', file_hash(path), 3)
    store.download(ref, tmp_path / 'copy')
    path.write_bytes(b'new')
    with pytest.raises(ConflictError):
        store.download(ref, tmp_path / 'bad')


def test_computation_identity_excludes_controller_changes(tmp_path: Path) -> None:
    """Uploading/logging changes preserve caches; algorithm changes invalidate them."""
    for name in ('annotations/clip/model.py', 'annotations/visual_features/sampling.py',
                 'execution/runner.py', 'storage/objects.py'):
        path = tmp_path / 'dap' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original = 1\n')
    before = computation_revision('clip', tmp_path)
    (tmp_path / 'dap/execution/runner.py').write_text('new_runner = 1\n')
    (tmp_path / 'dap/storage/objects.py').write_text('new_upload = 1\n')
    assert computation_revision('clip', tmp_path) == before
    (tmp_path / 'dap/annotations/visual_features/sampling.py').write_text('new_sampling = 1\n')
    assert computation_revision('clip', tmp_path) != before


def test_distinct_cached_inputs_download_concurrently(tmp_path: Path) -> None:
    """An unrelated slow download cannot hold the cache-wide eviction lock."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from dap.storage.cache import stage_input

    store = ObjectStore(str(tmp_path / 'source'))
    store.root.mkdir()
    references = []
    for name in ('one', 'two'):
        (store.root / name).write_bytes(name.encode())
        references.append(store.stat(name))
    download = store.download
    barrier = Barrier(2)

    def concurrent_download(reference: ObjectRef, destination: Path) -> None:
        """Both downloads must enter before either can finish."""
        barrier.wait(timeout=5)
        download(reference, destination)

    with patch.object(store, 'download', side_effect=concurrent_download), ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(stage_input, store, ref, tmp_path / ref.key,
                               tmp_path / 'cache', 100) for ref in references]
        for future in futures:
            future.result(timeout=10)
    with patch.object(store, 'download', side_effect=AssertionError('cache miss')):
        stage_input(store, references[0], tmp_path / 'again', tmp_path / 'cache', 100)
    assert (tmp_path / 'again').read_bytes() == b'one'


def test_delivered_run_does_not_start_ray(delivered_plan: dict[str, Any]) -> None:
    """A fully delivered rerun needs neither GPU capacity nor model processes."""
    from dap.execution.runner import run_plan

    with patch('ray.init', side_effect=AssertionError('allocated Ray')), \
         patch('dap.execution.worker.Worker.execute', side_effect=AssertionError('inference')):
        result = run_plan(delivered_plan, publication_only=True)
    assert result['status'] == 'complete'
    assert result['reused'] == len(delivered_plan['tasks'])


def test_publication_waits_only_for_remaining_group_members(tmp_path: Path) -> None:
    """Already delivered dependencies do not block a resumed publication group."""
    from dap.execution.publication import IncrementalPublisher

    catalog = {'node_id': 'clip', 'node': 'clip', 'dataset_key': 'ds',
               'publication_groups': [['old', 'new']]}
    with patch('dap.execution.publication.assemble_catalog',
               return_value={'status': 'published', 'published_units': 2}) as assemble:
        publisher = IncrementalPublisher({}, [catalog], {'old'})
        publisher.schedule({'node_id': 'clip', 'dataset_key': 'ds', 'unit_id': 'new'})
        publisher.finish()
    assemble.assert_called_once()


def test_s3_recovery_lists_identities_without_reading_payloads(delivered_plan: dict[str, Any]) -> None:
    """A remote recovery reads its receipt and LIST responses, never media bodies."""
    import io
    import json
    from unittest.mock import Mock
    from dap.outputs.delivery import delivery_key, delivery_state
    from dap.execution.plan import result_store

    catalog = delivered_plan['catalogs'][0]
    key = delivery_key(catalog['node'], catalog['dataset_key'], {})
    record = result_store(delivered_plan['config']).read_json(key)
    store = ObjectStore('s3://test-bucket/results')
    client = Mock()
    store.client = client
    client.get_object.return_value = {'Body': io.BytesIO(json.dumps(record).encode())}
    entries = [{'Key': 'results/' + item['reference']['key'],
                'ETag': item['reference']['etag'], 'Size': item['reference']['size']}
               for item in record['files'].values()]
    client.get_paginator.return_value.paginate.return_value = [{'Contents': entries}]
    with patch('dap.outputs.delivery.result_store', return_value=store), \
         patch('dap.outputs.coverage.result_store', return_value=store):
        completed = delivery_state(delivered_plan)
    assert completed == {task['unit_id'] for task in delivered_plan['tasks']}
    client.get_object.assert_called_once_with(Bucket='test-bucket', Key='results/' + key)
    client.head_object.assert_not_called()
    client.get_paginator.assert_called_with('list_objects_v2')


def test_missing_metadata_blocks_delivery(delivered_plan: dict[str, Any]) -> None:
    """A video upload without its mandatory metadata is not episode completion."""
    from dap.execution.plan import result_store
    from dap.outputs.delivery import delivery_state

    task = delivered_plan['tasks'][0]
    result_store(delivered_plan['config'])._path(
        f"{task['node']}/{task['dataset_key']}/meta/info.json").unlink()
    assert delivery_state(delivered_plan) == set()


def test_computation_change_ignores_previous_delivery(delivered_plan: dict[str, Any]) -> None:
    """Delivery records of another computation are never adopted as completed work."""
    from dap.outputs.delivery import delivery_state

    delivered_plan['catalogs'][0]['signature'] = 'new-algorithm'
    assert delivery_state(delivered_plan) == set()


def test_changed_native_file_invalidates_delivery(run_config: dict[str, Any]) -> None:
    """A rewritten delivered file is detected through its recorded identity."""
    import json
    from dap.execution.progress import completed_native_units
    from dap.outputs.assembly import assemble_catalog
    from dap.outputs.coverage import task_outputs
    from tests.dap.fake_models import FixtureWorker

    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config['nodes'][0])
    try:
        worker.execute(plan['tasks'][0])
    finally:
        worker.close()
    assemble_catalog(run_config, plan['catalogs'][0])
    path = Path(run_config['output']['root_uri']) / (task_outputs(plan['tasks'][0])[0] + '.selection.json')
    path.write_text(json.dumps(json.loads(path.read_text()), indent=2))
    # A delivered file that changed on disk is no longer trusted as published.
    assert completed_native_units(plan) == set()


def test_publication_uses_existing_cache_without_duplicate_copy(tmp_path: Path) -> None:
    """Accepted local bytes can stream directly to native publication."""
    from dap.outputs.publication import Publisher

    state, native = ObjectStore(str(tmp_path / 'state')), ObjectStore(str(tmp_path / 'native'))
    source = tmp_path / 'payload'
    source.write_bytes(b'payload')
    artifact = state.upload_unique('_objects/payload', source)
    with patch.object(state, 'download', side_effect=AssertionError('duplicate copy')):
        Publisher(state, 'clip', 'ds', 'sig', destination=native).publish(
            ['one'], lambda _: {'clip/ds/data/one.parquet': artifact})
    assert native._path('clip/ds/data/one.parquet').read_bytes() == b'payload'


def test_cached_inference_finishes_publication_without_ray(run_config: dict[str, Any]) -> None:
    """An interrupted run with durable inference needs only CPU publication."""
    from dap.execution.runner import run_plan
    from tests.dap.fake_models import FixtureWorker

    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config['nodes'][0])
    try:
        worker.execute(plan['tasks'][0])
    finally:
        worker.close()
    with patch('ray.init', side_effect=AssertionError('GPU allocation')), \
         patch('dap.execution.worker.Worker.execute', side_effect=AssertionError('repeated inference')):
        result = run_plan(plan, publication_only=True)
    assert result['status'] == 'complete'
    assert result['computed'] == 0
    assert result['reused'] == len(plan['tasks'])


def test_progress_excludes_units_outside_current_selection(delivered_plan: dict[str, Any]) -> None:
    """A larger delivered catalog must not inflate a selected rerun's progress."""
    from dap.contracts import fingerprint
    from dap.execution.plan import output_store
    from dap.outputs.delivery import committed_units
    from dap.outputs.paths import catalog_prefix

    store = output_store(delivered_plan['config'])
    catalog = delivered_plan['catalogs'][0]
    prefix = catalog_prefix(catalog['node'], catalog['dataset_key'], {})
    pointer = store.read_json(f'{prefix}/CURRENT')
    manifest = store.read_json(pointer['manifest'])
    manifest['units'].append('outside-selection')
    store.write_json(pointer['manifest'], manifest)
    pointer['sha256'] = fingerprint(manifest)
    store.write_json(f'{prefix}/CURRENT', pointer)
    assert committed_units(delivered_plan) == {task['unit_id'] for task in delivered_plan['tasks']}


@pytest.mark.parametrize('has_old_state', [False, True])
@pytest.mark.parametrize('node', ['optical_flow', 'depth'])
def test_partial_native_delivery_restores_publication_without_old_cache(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path, has_old_state: bool, node: str,
) -> None:
    """Keep uploaded camera bytes and publish the missing camera after a cold restart."""
    import copy
    from dap.execution.plan import output_store
    from dap.execution.progress import completed_native_units
    from dap.outputs.assembly import assemble_catalog
    from dap.outputs.native_baseline import restore_native_baseline
    from dap.outputs.coverage import task_outputs
    from tests.dap.test_episode_scheduling import add_camera
    from tests.dap.fake_models import FixtureWorker
    from tests.dap.test_video_file_scheduling import video_config

    run_config = video_config(run_config, node)
    add_camera(lerobot_root)
    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config['nodes'][0])
    first = plan['tasks'][0]
    try:
        worker.execute(first)
    finally:
        worker.close()
    assemble_catalog(run_config, plan['catalogs'][0])
    original = Path(run_config['output']['root_uri']) / task_outputs(first)[0]
    original_bytes, original_mtime = original.read_bytes(), original.stat().st_mtime_ns
    resumed_config = copy.deepcopy(run_config)
    if not has_old_state:
        resumed_config['output']['state_uri'] = str(tmp_path / 'fresh-state')
    resumed = build_plan(resumed_config)
    completed = completed_native_units(resumed)
    assert len(completed) == 1
    with patch('dap.storage.objects.ObjectStore.download', side_effect=AssertionError('media download')):
        restore_native_baseline(resumed, completed)
    worker = FixtureWorker(resumed_config, resumed_config['nodes'][0])
    try:
        for task in resumed['tasks']:
            if task['unit_id'] not in completed:
                worker.execute(task)
    finally:
        worker.close()
    assemble_catalog(resumed_config, resumed['catalogs'][0])
    assert completed_native_units(resumed) == {task['unit_id'] for task in resumed['tasks']}
    assert original.read_bytes() == original_bytes
    assert original.stat().st_mtime_ns == original_mtime
    state = output_store(resumed_config)
    receipt = state.read_json(f"_accepted/{next(iter(completed))}.json")
    if not has_old_state:
        assert receipt['origin']['source'] == 'native_outputs'
    # Delivered media is never copied back into local state; small JSON sidecars may stay.
    assert all(item['key'].endswith('.json') or not state._path(item['key']).exists()
               for item in receipt['artifacts'])
