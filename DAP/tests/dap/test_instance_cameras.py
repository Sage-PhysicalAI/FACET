"""Camera inference recovery and CPU file assembly preserve original outputs."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow.parquet as pq
import pyarrow as pa
import pytest

from dap.execution.plan import build_plan, output_store
from dap.execution.progress import plan_progress
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.outputs.publication import accepted
from dap.storage.objects import ConflictError, ObjectStore
from tests.dap.test_instance_files import configure, worker


def execute_camera(config: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Use synthetic model masks with real decoding, storage and serialization."""
    instance = worker(config, task)
    try:
        return instance.execute(task)
    finally:
        instance.close()


@pytest.mark.parametrize("is_reid", [False, True])
@pytest.mark.parametrize("selected", [None, [1]])
def test_camera_outputs_equal_file_outputs(run_config: dict[str, Any], lerobot_root: Path,
                                          tmp_path: Path, is_reid: bool, selected: list[int] | None) -> None:
    """Changing scheduling preserves every Arrow field, row, mask and track ID."""
    file_config = configure(run_config, lerobot_root, is_reid=is_reid)
    file_config["selection"]["episodes"] = selected
    original = build_plan(file_config)
    for task in original["tasks"]:
        execute_camera(file_config, task)
    assemble_catalog(file_config, original["catalogs"][0])
    config = copy.deepcopy(file_config)
    config["output"]["root_uri"] = str(tmp_path / "camera-output")
    config["output"]["state_uri"] = str(tmp_path / "shared-camera-cache")
    config["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    plan = build_plan(config)
    assert len(plan["tasks"]) == (2 if selected else 4)
    for task in reversed(plan["tasks"]):
        with patch("dap.annotations.instance_segmentation.file_output.prepare_episode",
                   side_effect=AssertionError("GPU actor must not run CPU ReID")):
            receipt = execute_camera(config, task)
        assert receipt["work_contract"] == "instance_segmentation-episode-camera"
        assert any(item["metadata"]["kind"] == "parquet_part" for item in receipt["artifacts"])
    assert plan_progress(plan)["accepted"] == len(plan["tasks"])
    assert plan_progress(plan)["published"] == 0
    assemble_catalog(config, plan["catalogs"][0])
    for namespace in (["instance_segmentation", "instance_segmentation_reid"] if is_reid else ["instance_segmentation"]):
        relative = f"{namespace}/task/schema=one/data/chunk-000/file-003.parquet"
        expected = pq.ParquetFile(Path(file_config["output"]["root_uri"]) / relative).read()
        actual = pq.ParquetFile(Path(config["output"]["root_uri"]) / relative).read()
        assert actual.equals(expected, check_metadata=True)
    assert plan_progress(plan)["published"] == len(plan["tasks"])
    state = output_store(config)
    assert {path.name for path in Path(config["output"]["root_uri"]).glob("_dap*")} == {'_dap_delivery'}
    for key in state.list("_accepted"):
        receipt = state.read_json(key)
        assert accepted(state, receipt["unit_id"], receipt["signature"]) == receipt
        for artifact in receipt["artifacts"]:
            if artifact["metadata"]["kind"] in {"parquet", "parquet_part"}:
                assert not (Path(state.uri) / artifact["key"]).exists()
    with patch("dap.annotations.instance_segmentation.file_output.prepare_episode",
               side_effect=AssertionError("CPU results must survive publication")), \
            patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
                  side_effect=AssertionError('CPU workers must not restart after publication')):
        assemble_catalog(config, plan["catalogs"][0])


def test_partial_failure_keeps_successful_camera(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """A failed camera never discards earlier accepted inference or publishes a partial file."""
    config = configure(run_config, lerobot_root, is_reid=False)
    config["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    plan = build_plan(config)
    first, second = plan["tasks"][:2]
    receipt = execute_camera(config, first)
    instance = worker(config, second)
    assert instance.resident is not None
    with patch.object(instance.resident, "request", side_effect=RuntimeError("camera failed")):
        with pytest.raises(RuntimeError, match="camera failed"):
            instance.execute(second)
    assert accepted(output_store(config), first["unit_id"], first["signature"]) == receipt
    assert accepted(output_store(config), second["unit_id"], second["signature"]) is None
    assert assemble_catalog(config, plan["catalogs"][0])["status"] == "computed_only"
    assert not list(Path(config["output"]["root_uri"]).glob("instance_segmentation/**/data/**/*.parquet"))
    with patch("dap.execution.worker.ResidentClient", side_effect=AssertionError("must reuse camera")):
        assert Worker(config, config["nodes"][0]).execute(first) == receipt
    for task in plan["tasks"][1:]:
        execute_camera(config, task)
    assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == len(plan["tasks"])


def test_cpu_failure_reuses_gpu_inference(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Rejected CPU QC cannot publish files and does not require GPU recomputation."""
    config = configure(run_config, lerobot_root)
    config["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    plan = build_plan(config)
    for task in plan["tasks"]:
        execute_camera(config, task)
    # Keep fault injection in this process; the other cases use real spawned CPU workers.
    with patch("dap.annotations.instance_segmentation.reid.validate.main",
               side_effect=ValueError("injected validation failure")), \
            patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
                  side_effect=lambda **kwargs: ThreadPoolExecutor(max_workers=1)):
        with pytest.raises(ValueError, match="ReID validation failed"):
            assemble_catalog(config, plan["catalogs"][0])
    assert plan_progress(plan)["pending_inference"] == 0
    assert plan_progress(plan)["published"] == 0
    assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == len(plan["tasks"])


def test_cross_file_episode_is_inferred_once_per_camera(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """An episode spanning files is kept whole and its group waits for every camera."""
    config = configure(run_config, lerobot_root, is_reid=False)
    config["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    metadata = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    rows[0]["data/spans"] = [{"path": "data/chunk-000/file-003.parquet", "start": 0, "stop": 2, "episode_start": 0},
                             {"path": "data/chunk-000/file-004.parquet", "start": 2, "stop": 3, "episode_start": 2}]
    rows[1]["data/spans"] = [{"path": "data/chunk-000/file-004.parquet", "start": 3, "stop": 6, "episode_start": 0}]
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    data = lerobot_root / "data/chunk-000/file-003.parquet"
    table = pq.ParquetFile(data).read()
    pq.write_table(table.slice(0, 2), data)
    pq.write_table(table.slice(2), data.with_name("file-004.parquet"))
    plan = build_plan(config)
    assert len(plan["tasks"]) == 4
    assert len(plan["catalogs"][0]["file_groups"]) == 1
    assert len(plan["catalogs"][0]["file_groups"][0]["data_paths"]) == 2
    for task in plan["tasks"]:
        assert len(task["episodes"]) == 1 and task["episodes"][0]["length"] == 3
        execute_camera(config, task)
    assemble_catalog(config, plan["catalogs"][0])
    assert plan_progress(plan)["published"] == 4
    for path in ("file-003.parquet", "file-004.parquet"):
        output = Path(config["output"]["root_uri"]) / "instance_segmentation/task/schema=one/data/chunk-000" / path
        assert pq.ParquetFile(output).read().num_rows == (2 if "003" in path else 4)


def test_delivery_retry_reuses_cpu_results(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """An interrupted final delivery reruns neither inference nor successful CPU transforms."""
    config = configure(run_config, lerobot_root)
    config["nodes"][0]["params"].pop("task_granularity")
    plan = build_plan(config)
    assert all(task["kind"] == "episode_camera" for task in plan["tasks"])
    for task in plan["tasks"]:
        execute_camera(config, task)
    with patch.object(ObjectStore, "publish_file", side_effect=OSError("delivery failed")):
        with pytest.raises(OSError, match="delivery failed"):
            assemble_catalog(config, plan["catalogs"][0])
    with patch("dap.annotations.instance_segmentation.file_output.prepare_episode", side_effect=AssertionError("reuse CPU")), \
         patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
               side_effect=AssertionError('reuse CPU processes')), \
         patch("dap.annotations.instance_segmentation.file_output.finish_files", side_effect=AssertionError("reuse files")):
        assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == len(plan["tasks"])


def test_changed_selection_cannot_reuse_wrong_group(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Selection changes get distinct camera identities and cannot overwrite final files."""
    config = configure(run_config, lerobot_root, is_reid=False)
    config["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    config["selection"]["episodes"] = [0]
    original = build_plan(config)
    for task in original["tasks"]:
        execute_camera(config, task)
    assemble_catalog(config, original["catalogs"][0])
    config["selection"]["episodes"] = None
    changed = build_plan(config)
    assert not {task["unit_id"] for task in original["tasks"]} & {task["unit_id"] for task in changed["tasks"]}
    for task in changed["tasks"]:
        execute_camera(config, task)
    with pytest.raises(ConflictError, match="new output root"):
        assemble_catalog(config, changed["catalogs"][0])


def test_inventory_prompt_changes_execution_identity(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """A domain-specific prompt cannot reuse identities computed with the built-in prompt."""
    config = configure(run_config, lerobot_root)
    general = build_plan(config)
    assert all(task['params']['inventory_prompt'] is None for task in general['tasks'])
    config['nodes'][0]['params']['inventory_prompt'] = 'Only visible objects.'
    custom = build_plan(config)
    assert all(task['params']['inventory_prompt'] == 'Only visible objects.' for task in custom['tasks'])
    assert {task['signature'] for task in general['tasks']}.isdisjoint(
        task['signature'] for task in custom['tasks']
    )


def test_inventory_limit_changes_execution_identity(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """A reduced category budget cannot reuse ten-category task receipts."""
    config = configure(run_config, lerobot_root)
    original = build_plan(config)
    assert all(task['params']['VLM_MAX_OBJECTS'] == 10 for task in original['tasks'])
    config['nodes'][0]['params']['VLM_MAX_OBJECTS'] = 4
    limited = build_plan(config)
    assert all(task['params']['VLM_MAX_OBJECTS'] == 4 for task in limited['tasks'])
    assert {task['signature'] for task in original['tasks']}.isdisjoint(
        task['signature'] for task in limited['tasks']
    )
