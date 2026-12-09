"""Resident feature parts and incremental multi-camera publication without a GPU."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.cli import export_snapshot
from dap.execution.plan import build_plan
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from tests.feature_helpers import feature_layout


def add_camera(root: Path) -> None:
    """Create a second camera with identical RGB but independent source mappings."""
    old, new = "observation.images.top", "observation.images.wrist"
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"][new] = copy.deepcopy(info["features"][old])
    path.write_text(json.dumps(info))
    for original in (root / "videos" / old).rglob("*.mp4"):
        dest = root / "videos" / new / original.relative_to(root / "videos" / old)
        dest.parent.mkdir(parents=True)
        dest.write_bytes(original.read_bytes())
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(path).read().to_pylist()
    for row in rows:
        row.update({key.replace(old, new): value for key, value in list(row.items()) if old in key})
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_feature_parts_acceptance_incremental_merge_and_resume(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Many parts per target survive acceptance, camera merging and incremental resume."""
    feature_layout(lerobot_root)
    add_camera(lerobot_root)
    config = copy.deepcopy(run_config)
    node = "clip"
    config["nodes"][0].update(type=node, params={"model": "fixture-model", "patch_vq_model": "fixture-vq",
                                               "model_revision": "fixture-v1", "patch_vq_revision": "vq-v1",
                                               "sample_fps": 10, "batch_size": 1, "rows_per_part": 1, "prefetch_batches": 1})
    for phase, (episode, cameras) in enumerate(((0, "all"), (1, ["observation.images.top"]), (1, ["observation.images.wrist"]))):
        config["selection"].update(episodes=[episode], cameras=cameras)
        plan = build_plan(config)
        worker = Worker(config, config["nodes"][0])
        worker.resident = ResidentClient(config["environment"]["runtimes"]["cpu_fixture"],
                                         "tests.feature_helpers:" + ("ClipFixture" if node == "clip" else "FeatureFixture"),
                                         plan["tasks"][0]["params"], 60)
        try:
            for task in plan["tasks"]:
                receipt = worker.execute(task)
                assert len(receipt["artifacts"]) == 3
                assert worker.execute(task) == receipt
        finally:
            worker.close()
        result = assemble_catalog(config, plan["catalogs"][0])
        assert result["published_units"] == phase + 2
        export = tmp_path / f"export-{phase}"
        export_snapshot(config, node, "task/schema=one", "current", export)
        dataset = export / node / "task/schema=one"
        assert not (dataset / "meta/episodes").exists()
        assert not (dataset / "meta/tasks.parquet").exists()
        table = pq.ParquetFile(dataset / "data/chunk-000/file-003.parquet").read()
        assert table["index"].to_pylist() == list(range((episode + 1) * 3))
        info = json.loads((dataset / "meta/info.json").read_text())
        for camera in ("top", "wrist"):
            column = f"observation.{node}.{camera}"
            expected_lengths = [1] * 3 + ([0 if camera == "wrist" and phase == 1 else 1] * 3 if episode else [])
            assert [len(value) for value in table[column].to_pylist()] == expected_lengths
            assert info["features"][column]["global_feature"]["shape"] == [512 if node == "clip" else 768]


@pytest.mark.parametrize("collision", ["same_file", "different_metadata", "non_parquet"])
def test_worker_rejects_invalid_duplicate_targets(run_config: dict[str, Any], collision: str) -> None:
    """Only distinct parts with matching metadata may address a shared table."""
    from types import SimpleNamespace
    from dap.outputs.publication import accepted
    from dap.execution.plan import output_store

    run_config["nodes"][0]["video_task_granularity"] = "episode"
    plan = build_plan(run_config)
    task = plan["tasks"][0]

    def request(operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
        """Return deliberately invalid local artifacts at the model boundary."""
        root = Path(output)
        root.mkdir(parents=True)
        for name in ("one", "two"):
            (root / name).write_bytes(b"fixture")
        metadata = {"kind": "video" if collision == "non_parquet" else "parquet_part", "source_data": "data.parquet", "dense": False}
        first = {"path": "one", "logical_path": "table.parquet", "quality_status": "passed", "metadata": metadata}
        second = copy.deepcopy(first)
        if collision != "same_file":
            second["path"] = "two"
        if collision == "different_metadata":
            second["metadata"]["dense"] = True
        return [first, second]

    worker = Worker(run_config, run_config["nodes"][0])
    worker.resident = SimpleNamespace(request=request, hello={"python": "test"})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        worker.execute(task)
    assert accepted(output_store(run_config), task["unit_id"], task["signature"]) is None


def test_worker_publishes_one_file_in_two_namespaces(run_config: dict[str, Any]) -> None:
    """Calibration's shared projection is uploaded once and retains both logical paths."""
    from types import SimpleNamespace
    from unittest.mock import patch

    run_config["nodes"][0]["video_task_granularity"] = "episode"
    task = build_plan(run_config)["tasks"][0]
    payload = {"episode_uuid": "fixture", "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    logical_paths = [f"{namespace}/{task['dataset_key']}/meta/calibration/episode_000000.json"
                     for namespace in ("camera_calibration", "ee_calibration")]

    def request(operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
        """Return the shared local projection as the calibration annotator does."""
        root = Path(output)
        root.mkdir(parents=True)
        (root / "projection.json").write_text(json.dumps(payload))
        return [{"path": "projection.json", "logical_path": logical, "quality_status": "passed",
                 "metadata": {"kind": "diagnostic"}} for logical in logical_paths]

    worker = Worker(run_config, run_config["nodes"][0])
    worker.resident = SimpleNamespace(request=request, hello={"python": "test"})
    with patch.object(worker.destination, "upload_unique", wraps=worker.destination.upload_unique) as upload:
        receipt = worker.execute(task)
        resumed = worker.execute(task)

    assert upload.call_count == 1
    assert resumed == receipt
    assert [artifact["logical_path"] for artifact in receipt["artifacts"]] == logical_paths
    assert len({artifact["key"] for artifact in receipt["artifacts"]}) == 1
    assert worker.destination.read_json(receipt["artifacts"][0]["key"]) == payload
