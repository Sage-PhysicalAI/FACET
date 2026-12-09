"""File ownership, continuous episode context, ReID and durable recovery."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.execution.plan import build_plan
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog


def configure(config: dict[str, Any], root: Path, *, is_reid: bool = True) -> dict[str, Any]:
    """Create two selected cameras sharing the same output data file."""
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    first, second = "observation.images.top", "observation.images.wrist"
    info["features"][second] = copy.deepcopy(info["features"][first])
    info_path.write_text(json.dumps(info))
    for original in (root / "videos" / first).rglob("*.mp4"):
        destination = root / "videos" / second / original.relative_to(root / "videos" / first)
        destination.parent.mkdir(parents=True)
        destination.write_bytes(original.read_bytes())
    metadata = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        row.update({key.replace(first, second): value for key, value in list(row.items()) if first in key})
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    result = copy.deepcopy(config)
    result["nodes"][0].update(type="instance_segmentation", params={"model_revision": "fixture", "reid": is_reid,
                                                              "task_granularity": "episode_camera"})
    return result


def worker(config: dict[str, Any], task: dict[str, Any]) -> Worker:
    """Retain a real resident process with deterministic CPU mask inference."""
    result = Worker(config, config["nodes"][0])
    result.resident = ResidentClient(config["environment"]["runtimes"]["cpu_fixture"],
                                    "tests.instance_segmentation.file_fixture:InstanceFileFixture", task["params"], 60)
    return result


@pytest.mark.parametrize("is_reid", [False, True])
@pytest.mark.parametrize("selected", [None, [1]])
def test_complete_files_multicamera_and_resume(run_config: dict[str, Any], lerobot_root: Path,
                                             tmp_path: Path, is_reid: bool, selected: list[int] | None) -> None:
    """CPU assembly preserves dense source indices and null versus empty semantics."""
    config = configure(run_config, lerobot_root, is_reid=is_reid)
    config["selection"]["episodes"] = selected
    plan = build_plan(config)
    for task in plan["tasks"]:
        instance = worker(config, task)
        try:
            receipt = instance.execute(task)
            assert receipt["camera"] == task["camera"]
            assert receipt["episodes"] == [task["episodes"][0]["episode_index"]]
            assert any(item["metadata"]["kind"] == "parquet_part" for item in receipt["artifacts"])
        finally:
            instance.close()
    assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == len(plan["tasks"])
    source = pq.ParquetFile(lerobot_root / "data/chunk-000/file-003.parquet").read()
    for namespace in (["instance_segmentation", "instance_segmentation_reid"] if is_reid else ["instance_segmentation"]):
        target = Path(config["output"]["root_uri"]) / namespace / "task/schema=one/data/chunk-000/file-003.parquet"
        table = pq.ParquetFile(target).read()
        assert table.select(source.column_names).equals(source)
        for camera in ("top", "wrist"):
            annotations = table[f"observation.instance_segmentation.{camera}"].to_pylist()
            assert [value is None for value in annotations] == ([True] * 3 + [False] * 3 if selected else [False] * 6)
            assert all(value[0]["track_id"] == 1 for value in annotations if value)


def test_legacy_file_plan_is_rejected(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """File tasks cannot silently run under episode-camera workers."""
    config = configure(run_config, lerobot_root)
    task = {**build_plan(config)["tasks"][0], "kind": "data_file"}
    with pytest.raises(ValueError, match="regenerate"):
        Worker(config, config["nodes"][0]).execute(task)
