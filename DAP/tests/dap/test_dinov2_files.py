"""Episode-camera feature parts preserve sparse values, QC and local recovery."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.execution.plan import build_plan
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.outputs.parquet import merge_parts
from dap.contracts import ArtifactWriter
from tests.dap.test_episode_scheduling import feature_config
from tests.feature_helpers import FeatureFixture


def configure(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Prepare two-camera episode tasks with real feature schemas."""
    return feature_config(config, root, 'dinov2')


def resident_worker(config: dict[str, Any], task: dict[str, Any]) -> Worker:
    """Keep the production resident protocol with deterministic feature inference."""
    from dap.execution.resident import ResidentClient

    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
        'tests.feature_helpers:FeatureFixture', task['params'], 60)
    return worker


@pytest.mark.parametrize('selected', [None, [1]])
@pytest.mark.parametrize('is_all_frames', [True, False])
def test_episode_parts_equal_reference_merge(run_config: dict[str, Any], lerobot_root: Path,
                                            tmp_path: Path, selected: list[int] | None,
                                            is_all_frames: bool) -> None:
    """Scheduling changes preserve sampled values and all source index columns."""
    config = configure(run_config, lerobot_root)
    config['selection']['episodes'] = selected
    config['nodes'][0]['params']['sample_all_frames'] = is_all_frames
    plan = build_plan(config)
    parts = []
    fixture = FeatureFixture()
    fixture.setup(plan['tasks'][0]['params'])
    for index, task in enumerate(plan['tasks']):
        output = ArtifactWriter(tmp_path / 'reference' / str(index))
        for artifact in fixture.annotate({**task, 'local_source': str(lerobot_root)}, output):
            parts.append(pq.ParquetFile(output.root / artifact['path']).read())
        worker = resident_worker(config, task)
        try:
            worker.execute(task)
        finally:
            worker.close()
    source = pq.ParquetFile(lerobot_root / 'data/chunk-000/file-003.parquet').read()
    expected = merge_parts(source, None, parts, dense=False)
    assemble_catalog(config, plan['catalogs'][0])
    path = Path(config['output']['root_uri']) / 'dinov2/task/schema=one/data/chunk-000/file-003.parquet'
    assert pq.ParquetFile(path).read().equals(expected, check_metadata=True)


def test_failure_keeps_other_camera_acceptance(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """A failed camera never invalidates a previously accepted independent task."""
    from dap.execution.plan import output_store
    from dap.outputs.publication import accepted

    config = configure(run_config, lerobot_root)
    plan = build_plan(config)
    first, failed = plan['tasks'][0], plan['tasks'][-1]
    worker = resident_worker(config, first)
    try:
        receipt = worker.execute(first)
        with patch.object(worker.resident, 'request', side_effect=RuntimeError('model failed')):
            with pytest.raises(RuntimeError, match='model failed'):
                worker.execute(failed)
    finally:
        worker.close()
    state = output_store(config)
    assert accepted(state, first['unit_id'], first['signature']) == receipt
    assert accepted(state, failed['unit_id'], failed['signature']) is None
    assert assemble_catalog(config, plan['catalogs'][0])['published_units'] == 0


@pytest.mark.parametrize('mutation', [None, 'index', 'model', 'nan'])
def test_streaming_file_qc_checks_cross_batch_invariants(run_config: dict[str, Any], lerobot_root: Path,
                                                       mutation: str | None) -> None:
    """Final CPU assembly still rejects invalid values and model identities."""
    from dap.annotations.dinov2.config import validate_dinov2_input_size
    from dap.annotations.visual_features.qc import validate_output_file

    config = configure(run_config, lerobot_root)
    plan = build_plan(config)
    for task in plan['tasks']:
        worker = resident_worker(config, task)
        try:
            worker.execute(task)
        finally:
            worker.close()
    assemble_catalog(config, plan['catalogs'][0])
    path = Path(config['output']['root_uri']) / 'dinov2/task/schema=one/data/chunk-000/file-003.parquet'
    table = pq.ParquetFile(path).read()
    if mutation is not None:
        rows = table.to_pylist()
        if mutation == 'index':
            rows[2]['index'] = 1
        elif mutation == 'model':
            rows[2]['observation.dinov2.top'][0]['model_revision'] = 'different'
        else:
            rows[2]['observation.dinov2.top'][0]['global_feature'][0] = float('nan')
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    with patch('pyarrow.parquet.read_table', side_effect=AssertionError('QC must stream batches')):
        if mutation is None:
            assert validate_output_file(path, pipeline_name='dinov2',
                validate_input_size=validate_dinov2_input_size, batch_size=2).row_count == 6
        else:
            with pytest.raises(ValueError):
                validate_output_file(path, pipeline_name='dinov2',
                    validate_input_size=validate_dinov2_input_size, batch_size=2)
