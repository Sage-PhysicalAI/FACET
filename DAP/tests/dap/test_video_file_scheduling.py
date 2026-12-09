"""Physical-video scheduling and recovery use real media and local state."""

from __future__ import annotations

import copy
import shutil
import json
from pathlib import Path
from typing import Any

import pytest

from dap.execution.plan import build_plan, output_store
from dap.execution.progress import completed_native_units, plan_progress
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.media.video import probe
from dap.outputs.assembly import assemble_catalog
from dap.outputs.coverage import task_outputs
from dap.registry import NODES
from tests.dap.test_feature_publication import add_camera
from tests.test_row_mapping import declaration


VIDEO_NODES = ["optical_flow", "edge", "normal", "depth"]


def video_config(config: dict[str, Any], node: str) -> dict[str, Any]:
    """Configure a video node with explicit CPU model substitutes."""
    result = copy.deepcopy(config)
    spec = NODES[node]
    result["nodes"][0].update(type=node, params={
        **spec.defaults, **{key: "fixture" for key in spec.required}})
    return result


@pytest.mark.parametrize("node", VIDEO_NODES)
def test_selected_episode_schedules_its_entire_physical_video(
    run_config: dict[str, Any], node: str,
) -> None:
    """An episode selection selects files, never compacts their physical frames."""
    config = video_config(run_config, node)
    config["selection"]["episodes"] = [1]
    task = build_plan(config)["tasks"][0]
    assert task["kind"] == "video_file"
    assert task["video_selection"] == "full"
    assert [episode["episode_index"] for episode in task["episodes"]] == [0, 1]
    assert task["video_frames"] == 6
    assert task["video_path"].endswith("file-007.mp4")


@pytest.mark.parametrize("node", VIDEO_NODES)
def test_video_recovers_independently_of_other_camera_and_local_cache(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """Final video delivery skips a whole file even when another camera is absent."""
    add_camera(lerobot_root)
    config = video_config(run_config, node)
    plan = build_plan(config)
    assert len(plan["tasks"]) == 2
    first, second = plan["tasks"]
    fixtures = {"optical_flow": "FlowFixture", "edge": "EdgeFixture",
                "normal": "NormalFixture", "depth": "DepthFixture"}
    worker = Worker(config, config["nodes"][0])
    worker.resident = ResidentClient(config["environment"]["runtimes"]["cpu_fixture"],
                                    "tests.dap.fake_models:" + fixtures[node], first["params"], 60)
    try:
        worker.execute(first)
        assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == 1
    finally:
        worker.close()
    target = Path(config["output"]["root_uri"]) / task_outputs(first)[0]
    assert probe(target)["frames"] == 6
    assert completed_native_units(plan) == {first["unit_id"]}
    assert second["unit_id"] not in completed_native_units(plan)
    shutil.rmtree(output_store(config).root)
    assert completed_native_units(plan) == {first["unit_id"]}
    progress = plan_progress(plan)
    assert progress["total_videos"] == 2
    assert progress["completed_videos"] == 1
    assert progress["pending_videos"] == 1
    public = Path(config["output"]["root_uri"])
    assert not list(public.rglob("_units"))
    assert not list(public.rglob("_objects"))
    assert not list(public.rglob("_accepted"))
    assert not list(public.rglob("_dap_state"))


@pytest.mark.parametrize("node", VIDEO_NODES)
def test_resampled_rows_do_not_repeat_or_drop_physical_video_frames(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """New data rows may duplicate and omit sources without changing the MP4."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    camera = "observation.images.top"
    data = lerobot_root / "data/chunk-1000/file-003.parquet"
    data.parent.mkdir()
    table = pa.table({"timestamp": pa.array([0, .1, .2, .3] * 2, pa.float32()),
                      "frame_index": [0, 1, 2, 3] * 2, "episode_index": [0] * 4 + [1] * 4,
                      "index": list(range(8)), "task_index": [0] * 8,
                      "source.timestamp": [100, 101, 101, 101, 200, 201, 201, 202],
                      "source_frame_index": [0, 1, 1, 1, 0, 1, 1, 2],
                      "valid_frame": [True, True, False, True] * 2,
                      "valid_video_frame": [True] * 8})
    table = table.replace_schema_metadata({b"sync_version": b"row-mapping-v1"})
    pq.write_table(table, data)
    metadata_path = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(metadata_path).to_pylist()
    for row in rows:
        row.update(length=4, dataset_from_index=row["episode_index"] * 4,
                   dataset_to_index=row["episode_index"] * 4 + 4)
        row["data/chunk_index"] = 1000
    pq.write_table(pa.Table.from_pylist(rows), metadata_path)
    sidecar = lerobot_root / f"videos/{camera}/chunk-001/file-007.parquet"
    pq.write_table(pa.table({"episode_index": [0] * 3 + [1] * 3,
                            "video_frame_index": list(range(6)),
                            "source_timestamp_ns": [100, 101, 102, 200, 201, 202]}), sidecar)
    config = video_config(run_config, node)
    config["source"]["row_mapping"] = declaration("source.timestamp", "source_timestamp_ns")
    plan = build_plan(config)
    task = plan["tasks"][0]
    assert task["video_frames"] == 6
    assert [ep["length"] for ep in task["episodes"]] == [4, 4]
    assert [ep["length"] for ep in task["video_episodes"]] == [3, 3]
    assert task["row_mapping"] == config["source"]["row_mapping"]
    fixture = {"optical_flow": "FlowFixture", "edge": "EdgeFixture",
               "normal": "NormalFixture", "depth": "DepthFixture"}[node]
    worker = Worker(config, config["nodes"][0])
    worker.resident = ResidentClient(config["environment"]["runtimes"]["cpu_fixture"],
                                    "tests.dap.fake_models:" + fixture, task["params"], 60)
    try:
        worker.execute(task)
        assemble_catalog(config, plan["catalogs"][0])
    finally:
        worker.close()
    public = Path(config["output"]["root_uri"])
    logical = task_outputs(task)[0]
    assert probe(public / logical)["frames"] == 6
    assert (public / logical.removesuffix(".mp4")).with_suffix(".parquet").read_bytes() == sidecar.read_bytes()
    if node in {"depth", "optical_flow"}:
        aligned = pq.read_table(public / node / "task/schema=one/data/chunk-1000/file-003.parquet")
        assert aligned["source_frame_index"].to_pylist() == table["source_frame_index"].to_pylist()
        assert aligned["valid_frame"].to_pylist() == table["valid_frame"].to_pylist()
        assert aligned.schema.metadata[b"sync_version"] == b"row-mapping-v1"
    assert completed_native_units(plan) == {task["unit_id"]}


def test_failed_file_reuses_successful_local_episode_fragment(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Failure in episode one does not repeat episode zero on a file retry."""
    from tests.dap.fake_models import FlowFixture

    config = video_config(run_config, "optical_flow")
    task = build_plan(config)["tasks"][0]
    calls: list[int] = []
    fixture = FlowFixture()
    fixture.setup(task["params"])

    class Resident:
        """Inject one failure while retaining real decoding and encoding."""

        hello = {"python": "test"}

        def request(self, operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
            """Fail once in episode one, after episode zero has been persisted."""
            from dap.contracts import ArtifactWriter

            episode = work["episodes"][0]["episode_index"]
            calls.append(episode)
            if calls == [0, 1]:
                raise RuntimeError("injected failure")
            return fixture.annotate(work, ArtifactWriter(Path(output)))

        def terminate(self) -> None:
            """The test resident owns no subprocess."""

    worker = Worker(config, config["nodes"][0])
    worker.resident = Resident()
    with pytest.raises(RuntimeError, match="injected failure"):
        worker.execute(task)
    assert list(output_store(config).list("_video_fragments"))
    assert not list(output_store(config).list("_accepted"))
    worker.resident = Resident()
    worker.execute(task)
    assert calls == [0, 1, 1]
    receipt = worker.execute(task)
    assert calls == [0, 1, 1]
    assert receipt["video_frames"] == 6


def test_gap_in_physical_episode_coverage_is_rejected(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """A gap in physical metadata cannot masquerade as a full-video task."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1]["videos/observation.images.top/from_timestamp"] = .4
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="non-contiguous"):
        build_plan(video_config(run_config, "edge"))


@pytest.mark.parametrize("field,value", [("frames", 5), ("params", {}), ("source_versions", {}),
                                          ("frame_mapping", [])])
def test_file_recovery_rejects_incomplete_or_incompatible_report(
    run_config: dict[str, Any], field: str, value: Any,
) -> None:
    """File presence never overrides coverage, parameter or input checks."""
    from tests.dap.fake_models import FixtureWorker

    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config["nodes"][0])
    try:
        worker.execute(plan["tasks"][0])
        assemble_catalog(run_config, plan["catalogs"][0])
    finally:
        worker.close()
    path = Path(run_config["output"]["root_uri"]) / (task_outputs(plan["tasks"][0])[0] + ".selection.json")
    report = json.loads(path.read_text())
    report[field] = value
    path.write_text(json.dumps(report))
    assert not completed_native_units(plan)


def test_video_identity_does_not_depend_on_other_selected_cameras(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Adding a camera cannot invalidate another file's local checkpoints."""
    add_camera(lerobot_root)
    all_tasks = build_plan(run_config)["tasks"]
    run_config["selection"]["cameras"] = ["observation.images.top"]
    selected = build_plan(run_config)["tasks"][0]
    assert selected["unit_id"] == next(task["unit_id"] for task in all_tasks
                                       if task["camera"] == "observation.images.top")
