"""Resume partial native catalogs across computation changes and lost local state."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.execution.plan import build_plan
from dap.execution.progress import completed_native_units
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.outputs.native_baseline import restore_native_baseline
from dap.outputs.coverage import task_outputs


def split_source_files(root: Path) -> None:
    """Give each fixture episode an independent data and physical video file."""
    path = root / 'meta/episodes/chunk-000/file-000.parquet'
    rows = pq.ParquetFile(path).read().to_pylist()
    data_path = root / 'data/chunk-000/file-003.parquet'
    data = pq.ParquetFile(data_path).read()
    cameras = [key for key in json.loads((root / 'meta/info.json').read_text())['features'] if '.images.' in key]
    for episode, row in enumerate(rows):
        row['data/file_index'] = 3 + episode
        pq.write_table(data.slice(episode * 3, 3), data_path.with_name(f'file-{3 + episode:03d}.parquet'))
        for camera in cameras:
            row.update({f'videos/{camera}/file_index': 7 + episode,
                        f'videos/{camera}/from_timestamp': 0., f'videos/{camera}/to_timestamp': .3})
            video = root / f'videos/{camera}/chunk-001/file-{7 + episode:03d}.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (32, 24))
            assert writer.isOpened()
            for frame in range(3):
                writer.write(np.full((24, 32, 3), 30 + episode * 100 + frame, dtype=np.uint8))
            writer.release()
    pq.write_table(pa.Table.from_pylist(rows), path)


def execute_fixture(config: dict[str, Any], task: dict[str, Any]) -> None:
    """Substitute model inference, retaining the actual node output contracts."""
    worker = Worker(config, config['nodes'][0])
    if task['node'] == 'robot_camera_calibration':
        from tests.dap.test_calibration_files import CalibrationResident

        worker.resident = CalibrationResident(task['params'])
    else:
        target = ('tests.feature_helpers:ClipFixture' if task['node'] == 'clip'
                  else 'tests.instance_segmentation.file_fixture:InstanceFileFixture')
        worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'], target, task['params'], 60)
    try:
        worker.execute(task)
    finally:
        if task['node'] == 'robot_camera_calibration':
            worker.resident = None
        worker.close()


@pytest.mark.parametrize('node', ['clip', 'instance_segmentation', 'robot_camera_calibration'])
def test_changed_computation_requires_a_new_output_version(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path, node: str,
) -> None:
    """Results of another computation are never mixed into one output namespace."""
    if node == 'clip':
        from tests.dap.test_episode_scheduling import feature_config

        config = feature_config(run_config, lerobot_root, node)
    elif node == 'instance_segmentation':
        from tests.dap.test_instance_files import configure

        config = configure(run_config, lerobot_root, is_reid=True)
    else:
        from tests.dap.test_calibration_files import configure

        config = configure(run_config, lerobot_root, 'yam_json')
    split_source_files(lerobot_root)
    original = build_plan(config)
    initial = [task for task in original['tasks'] if task['episodes'][0]['episode_index'] == 0]
    for task in initial:
        execute_fixture(config, task)
    assemble_catalog(config, original['catalogs'][0])
    paths = {Path(config['output']['root_uri']) / logical for task in initial for logical in task_outputs(task)}
    originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    resumed_config = copy.deepcopy(config)
    resumed_config['output']['state_uri'] = str(tmp_path / 'new-state')
    with patch('dap.provenance.computation_revision', return_value='new-computation'):
        resumed = build_plan(resumed_config)
    assert completed_native_units(resumed) == set()
    with pytest.raises(ValueError, match='new output version'):
        restore_native_baseline(resumed, set())
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths} == originals


def test_changed_computation_discards_only_unpublished_snapshot(run_config: dict[str, Any], tmp_path: Path) -> None:
    """An incompatible assembly checkpoint does not block fresh missing inference."""
    from dap.execution.plan import output_store
    from dap.outputs.publication import Publisher

    original = build_plan(run_config)
    old_catalog = original['catalogs'][0]
    state = output_store(run_config)
    local = tmp_path / 'assembled'
    local.write_bytes(b'unpublished')
    artifact = state.upload_unique('_objects/old-assembly', local)
    publisher = Publisher(state, old_catalog['node'], old_catalog['dataset_key'], old_catalog['signature'])
    old_manifest = publisher.publish([original['tasks'][0]['unit_id']], lambda _: {'unpublished': artifact})
    with patch('dap.provenance.computation_revision', return_value='changed-inference'):
        resumed = build_plan(run_config)
    restore_native_baseline(resumed, set())
    catalog = resumed['catalogs'][0]
    current, _ = Publisher(state, catalog['node'], catalog['dataset_key'], catalog['signature']).current()
    assert current['units'] == []
    assert current['files'] == {}
    assert state.read_json(f"{publisher.prefix}/revisions/{old_manifest['revision']}/manifest.json") == old_manifest
    assert state._path(artifact['key']).read_bytes() == b'unpublished'
