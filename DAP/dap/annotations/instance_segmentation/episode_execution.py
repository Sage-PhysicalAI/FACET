"""Run joint inventory and recoverable camera inference inside one GPU task."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from loguru import logger

from dap.contracts import ArtifactWriter, ObjectRef, fingerprint, relative_key
from dap.execution.plan import source_store
from dap.outputs.publication import accept, accepted

if TYPE_CHECKING:
    from dap.execution.worker import Worker


def _save_control(worker: Worker, task: dict[str, Any], unit_id: str,
                  payload: dict[str, Any], root: Path) -> dict[str, Any]:
    """Accept a small immutable manifest after its referenced stage succeeds."""
    path = root / 'manifest.json'
    path.write_text(json.dumps(payload, ensure_ascii=False))
    artifact = worker.destination.upload_unique(f'_units/{unit_id}/{uuid4().hex}/manifest.json', path)
    return accept(worker.destination, {
        'schema_version': 1, 'status': 'accepted', 'unit_id': unit_id, 'signature': task['signature'],
        'node': task['node'], 'dataset_key': task['dataset_key'], 'camera': None,
        'cameras': task['cameras'], 'episodes': [task['episodes'][0]['episode_index']],
        'episode_mappings': task['episodes'], 'params': task['params'],
        'episode_metadata': task['episode_metadata'],
        'code_revision': task['code_revision'], 'source_versions': task['files'],
        'work_contract': 'instance_segmentation-multiview-episode',
        'artifacts': [{**artifact, 'logical_path': f'internal/{unit_id}/manifest.json',
                       'metadata': {'kind': 'episode_manifest'}}],
    })


def annotate_cameras(worker: Worker, task: dict[str, Any], source: Path, destination: Path) -> list[dict[str, Any]]:
    """Execute prepared episode cameras without restaging their source videos."""
    import shutil

    assert worker.resident is not None
    artifacts = []
    position = 0
    for episode in task["episodes"]:
        for camera in task["cameras"]:
            prefix = f"episodes/{position:06d}"
            segment = ArtifactWriter(destination / prefix)
            work = {**task, "kind": "episode", "camera": camera, "episodes": [episode], "local_source": str(source)}
            started = time.monotonic()
            logger.info("Instance camera started dataset={} episode={} camera={} unit={}",
                        task["dataset_key"], episode["episode_index"], camera, task["unit_id"])
            files = worker.resident.request("annotate", work=work, output=str(segment.root))
            logger.info("Instance camera inference complete dataset={} episode={} camera={} frames={} seconds={:.3f}",
                        task["dataset_key"], episode["episode_index"], camera, episode["length"], time.monotonic() - started)
            if not isinstance(files, list) or not files or any(item.get("quality_status") != "passed" for item in files):
                raise ValueError("Instance episode did not return validated artifacts")
            for name in ("frames", "algorithm"):
                shutil.rmtree(segment.root / name)
            for item in files:
                artifacts.append({**item, "path": f"{prefix}/{relative_key(item['path'])}"})
            position += 1
    return artifacts


def execute_episode(worker: Worker, task: dict[str, Any]) -> dict[str, Any]:
    """Keep all model calls on the worker allocation, with durable stage recovery."""
    from dap.annotations.instance_segmentation.receipts import validate_camera_receipt

    if len(task['episodes']) != 1 or task['camera'] is not None or not task.get('camera_tasks'):
        raise ValueError('Joint instance task requires one episode and its camera tasks')
    existing = accepted(worker.destination, task['unit_id'], task['signature'])
    if existing is not None:
        validate_camera_receipt(task, existing)
        worker._index(existing)
        return existing
    scratch = worker.config['environment']['scratch']
    directory = Path(scratch['directory'])
    directory.mkdir(parents=True, exist_ok=True)
    inventory_id = fingerprint({'contract': 'instance_segmentation-joint-inventory', 'episode': task['unit_id']})
    inventory_receipt = accepted(worker.destination, inventory_id, task['signature'])
    with tempfile.TemporaryDirectory(prefix='inventory-', dir=directory) as temporary:
        root = Path(temporary)
        if inventory_receipt is None:
            from dap.storage.episode import prepare_episode_inputs

            source = source_store(worker.config, task['dataset_uri'])
            source_root = root / 'source'
            resident = worker._get_resident(task, directory)
            try:
                with prepare_episode_inputs(source, task, source_root, max_bytes=scratch['max_task_bytes']):
                    files = resident.request('annotate', work={**task, 'instance_phase': 'inventory',
                        'local_source': str(source_root)}, output=str(root / 'inventory'))
            except BaseException:
                worker._discard_resident(resident)
                raise
            if len(files) != 1 or files[0].get('quality_status') != 'passed':
                raise ValueError('Joint inventory did not return a validated artifact')
            payload = json.loads((root / 'inventory' / relative_key(files[0]['path'])).read_text())
            inventory_receipt = _save_control(worker, task, inventory_id, payload, root)
        else:
            validate_camera_receipt(task, inventory_receipt)
        artifact = inventory_receipt['artifacts'][0]
        inventory = json.loads(worker.destination.read(artifact['key'], ObjectRef(**{
            key: artifact.get(key) for key in ('key', 'etag', 'size', 'version_id')})))
        for camera in task['camera_tasks']:
            worker._execute({**camera, 'joint_inventory': inventory,
                             '_failure_owner': task.get('_failure_owner', task['unit_id'])})
        receipt = _save_control(worker, task, task['unit_id'], {
            'inventory_unit': inventory_id, 'inventory': inventory,
            'camera_units': [camera['unit_id'] for camera in task['camera_tasks']],
        }, root)
    worker._index(receipt)
    logger.info('Instance episode accepted episode={} cameras={}', task['episodes'][0]['episode_index'], task['cameras'])
    return receipt
