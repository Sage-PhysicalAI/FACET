"""Real incremental Arrow persistence and source alignment across episodes/cameras."""

import copy
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan, output_store
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.outputs.parquet import merge_parts, write_episode_part
from dap.outputs.publication import Publisher, accept


@pytest.fixture
def source(lerobot_root: Path) -> pa.Table:
    """Read actual five-column source indices with non-default partition IDs."""
    return pq.ParquetFile(lerobot_root / "data/chunk-000/file-003.parquet").read()


def part(source: pa.Table, offset: int, feature: str, values: list[Any]) -> pa.Table:
    """Build a typed episode part, including empty detections as completed rows."""
    return source.slice(offset, len(values)).append_column(feature, pa.array(values, type=pa.list_(pa.int64())))


def test_incremental_dense_rows_keep_previous_and_unavailable(source: pa.Table, tmp_path: Path) -> None:
    """Separate episodes sharing one file retain null versus valid-empty semantics."""
    first = merge_parts(source, None, [part(source, 0, "a", [[1], [], [3]])], dense=True)
    assert first["a"].to_pylist() == [[1], [], [3], None, None, None]
    merged = merge_parts(source, first, [part(source, 3, "a", [[4], [5], []])], dense=True)
    path = tmp_path / "merged.parquet"
    pq.write_table(merged, path)
    persisted = pq.ParquetFile(path).read()
    assert persisted.equals(merged)
    assert persisted.schema.metadata == merged.schema.metadata
    assert merged["a"].to_pylist() == [[1], [], [3], [4], [5], []]


def test_sparse_incremental_cameras_fill_absent_cells(source: pa.Table) -> None:
    """Sparse list empty sentinels can later receive another camera's sampled rows."""
    first = merge_parts(source, None, [part(source, 0, "a", [[1]]), part(source, 3, "b", [[2]])], dense=False)
    merged = merge_parts(source, first, [part(source, 3, "a", [[3]])], dense=False)
    assert merged["index"].to_pylist() == [0, 3]
    assert merged["a"].to_pylist() == [[1], [3]]
    assert merged["b"].to_pylist() == [[], [2]]


@pytest.mark.parametrize("mutation", ["conflict", "dtype", "episode", "index", "duplicate"])
def test_invalid_parts_fail_before_publication(source: pa.Table, mutation: str) -> None:
    """Real row/feature inconsistencies cannot overwrite previously accepted values."""
    previous = part(source, 0, "a", [[1]])
    candidate = previous
    if mutation == "conflict":
        candidate = part(source, 0, "a", [[2]])
    elif mutation == "dtype":
        candidate = source.slice(0, 1).append_column("a", pa.array([1]))
    elif mutation in {"episode", "index"}:
        column = "episode_index" if mutation == "episode" else "index"
        candidate = candidate.set_column(candidate.schema.get_field_index(column), column, pa.array([99]))
    else:
        candidate = pa.concat_tables([candidate, candidate])
    with pytest.raises(ValueError):
        merge_parts(source, previous, [candidate], dense=True)


def test_calibration_partial_fixed_vectors_survive_parquet(source: pa.Table, tmp_path: Path) -> None:
    """Use legacy NaN sentinels, avoiding unreadable nullable fixed-size vectors."""
    feature = "observation.camera_pose.top"
    vector = list(range(16))
    first = source.slice(0, 3).append_column(feature, pa.array([vector] * 3, type=pa.list_(pa.float32(), 16)))
    merged = merge_parts(source, None, [first], dense=True)
    path = tmp_path / "pose.parquet"
    pq.write_table(merged, path)
    prior = pq.ParquetFile(path).read()
    assert all(math.isnan(value) for value in prior[feature][3].as_py())
    second = source.slice(3).append_column(feature, pa.array([vector] * 3, type=first[feature].type))
    completed = merge_parts(source, prior, [second], dense=True)
    assert completed[feature].to_pylist() == [vector] * 6


def accept_parts(config: dict[str, Any], task: dict[str, Any], artifacts: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    """Persist real artifacts using the same receipt/index contract as the worker."""
    destination = output_store(config)
    uploaded = []
    for artifact in artifacts:
        ref = destination.upload_unique(f"_units/{task['unit_id']}/fixture/{artifact['path']}", root / artifact["path"])
        uploaded.append({**ref, "logical_path": artifact["logical_path"], "metadata": artifact["metadata"]})
    receipt = {"schema_version": 1, "status": "accepted", "unit_id": task["unit_id"], "signature": task["signature"],
               "node": task["node"], "dataset_key": task["dataset_key"], "artifacts": uploaded,
               "camera": task["camera"], "episodes": [ep["episode_index"] for ep in task["episodes"]],
               "episode_mappings": task["episodes"], "params": task["params"],
               "source_versions": task["files"], "code_revision": task["code_revision"]}
    if task["node"] in {"dinov2", "robot_camera_calibration"} and task.get("kind") == "data_file":
        receipt.update(schema_version=1, cameras=task["cameras"], data_path=task["data_path"],
                       work_contract=f"{task['node']}-file", source_versions=task["files"])
    if task["node"] == "instance_segmentation" and task.get("kind") == "data_file":
        receipt.update(schema_version=1, camera=None, cameras=task["cameras"], data_paths=task["data_paths"],
                       work_contract="instance_segmentation-file", source_versions=task["files"])
    if task["node"] == "instance_segmentation" and task.get("kind") == "episode_camera":
        receipt.update(cameras=[task["camera"]], data_paths=task["data_paths"],
                       file_group_id=task["file_group_id"], publication_data_paths=task["publication_data_paths"],
                       work_contract="instance_segmentation-episode-camera")
    if task["node"] == "robot_camera_calibration" and task.get("kind") == "episode":
        receipt.update(cameras=[task["camera"]], data_path=task["data_path"],
                       file_group_id=task["file_group_id"], work_contract="robot_camera_calibration-episode")
    accept(destination, receipt)
    Worker(config, config["nodes"][0])._index(receipt)
    return receipt


def test_two_episode_plans_publish_one_table_incrementally(run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path) -> None:
    """Independent accepted episode parts produce successive consistent manifests."""
    config = copy.deepcopy(run_config)
    config["nodes"][0].update(type="keyframe", params={"primary_camera": "observation.images.top", "model_revision": "fixture-v1"})
    for episode in (0, 1):
        config["selection"]["episodes"] = [episode]
        plan = build_plan(config)
        task = {**plan["tasks"][0], "local_source": str(lerobot_root)}
        root = tmp_path / f"attempt-{episode}"
        artifacts = write_episode_part(task, ArtifactWriter(root), [[episode]] * 3, pa.list_(pa.int64()), "feature")
        accept_parts(config, task, artifacts, root)
        result = assemble_catalog(config, plan["catalogs"][0])
        assert result["published_units"] == episode + 1
    publisher = Publisher(output_store(config), "keyframe", "task/schema=one", task["signature"])
    manifest, _ = publisher.current()
    artifact = manifest["files"]["keyframe/task/schema=one/data/chunk-000/file-003.parquet"]
    table = pq.ParquetFile(pa.BufferReader(output_store(config).read(artifact["key"]))).read()
    assert table["feature"].to_pylist() == [[0]] * 3 + [[1]] * 3


def test_default_keyframe_publishes_only_data(run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path) -> None:
    """Default keyframe retains internal receipts without adding public metadata."""
    config = copy.deepcopy(run_config)
    config["nodes"][0].update(type="keyframe", params={"primary_camera": "observation.images.top", "model_revision": "fixture-v1"})
    plan = build_plan(config)
    task = {**plan["tasks"][0], "local_source": str(lerobot_root)}
    root = tmp_path / "quality"
    artifacts = write_episode_part(task, ArtifactWriter(root), [[]] * 3, pa.list_(pa.int64()), "feature")
    artifacts[0]["metadata"]["quality"] = {"passed": False, "policy": "report_only"}
    accept_parts(config, task, artifacts, root)
    assemble_catalog(config, plan["catalogs"][0])
    store = output_store(config)
    manifest, _ = Publisher(store, "keyframe", task["dataset_key"], task["signature"]).current()
    assert all("/data/" in key for key in manifest["files"])
    public = Path(config["output"]["root_uri"])
    assert sorted(path.relative_to(public).as_posix() for path in public.rglob("*") if path.is_file() and "_dap_recovery" not in path.relative_to(public).parts) == sorted(manifest["files"])
    assert not (public / "_accepted").exists()
