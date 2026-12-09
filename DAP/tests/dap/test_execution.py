"""Real resident processes, video artifacts, resume and external depth assembly."""

import copy
import os
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from dap.cli import export_snapshot, main
from dap.execution.serialization import compact_plan
from dap.execution.plan import build_plan, output_store
from dap.outputs.assembly import assemble_catalog
from dap.outputs.publication import accepted
from tests.dap.fake_models import CrashAfterAcceptanceWorker, FixtureWorker


def test_run_cli_reports_partial_result_with_nonzero_exit(
    run_config: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A completed batch with failed units remains visibly partial to callers."""
    plan = build_plan(run_config)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(compact_plan(plan)))
    result = {"computed": 1, "reused": 0, "failed": 1, "status": "partial"}

    with patch("dap.execution.runner.run_plan", return_value=result):
        assert main(["run", "--plan", str(path)]) == 1

    assert json.loads(capsys.readouterr().out) == result


def test_resident_flow_pipeline_and_resume(run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute real subprocess/encoding/storage, then reuse the accepted unit."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-assigned")
    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config["nodes"][0])
    try:
        first = worker.execute(plan["tasks"][0])
        assert worker.execute(plan["tasks"][0]) == first
        for task in plan["tasks"][1:]:
            worker.execute(task)
    finally:
        worker.close()
    result = assemble_catalog(run_config, plan["catalogs"][0])
    assert result["status"] == "published"
    count = export_snapshot(run_config, "optical_flow", "task/schema=one", "current", tmp_path / "export")
    assert count >= 4
    assert (tmp_path / "export/optical_flow/task/schema=one/videos/observation.optical_flow.top/chunk-001/file-007.mp4").exists()


def test_depth_incremental_episodes_reuse_prior_segments(run_config: dict[str, Any], tmp_path: Path) -> None:
    """One video task completes both episodes and its accepted bytes are reused."""
    config = copy.deepcopy(run_config)
    config["nodes"][0].update(type="depth", params={"model_revision": "fixture-v1"})
    config["selection"]["episodes"] = [0, 1]
    first = build_plan(config)
    worker = FixtureWorker(config, config["nodes"][0])
    try:
        receipt = worker.execute(first["tasks"][0])
    finally:
        worker.close()
    assert assemble_catalog(config, first["catalogs"][0])["status"] == "published"
    second = first
    worker = FixtureWorker(config, config["nodes"][0])
    try:
        assert worker.execute(second["tasks"][0]) == receipt
    finally:
        worker.close()
    result = assemble_catalog(config, second["catalogs"][0])
    assert result["published_units"] == 1
    assert accepted(output_store(config), receipt["unit_id"], receipt["signature"]) == receipt
    export_snapshot(config, "depth", "task/schema=one", "current", tmp_path / "export-depth")
    from dap.media.video import probe

    video = tmp_path / "export-depth/depth/task/schema=one/videos/observation.depth.top/chunk-001/file-007.mp4"
    assert probe(video)["frames"] == 6
    assert (probe(video)["width"], probe(video)["height"]) == (32, 24)
    info = json.loads((tmp_path / "export-depth/depth/task/schema=one/meta/info.json").read_text())
    feature = info["features"]["observation.depth.top"]
    assert feature["shape"] == [24, 32, 1]
    assert feature["info"]["depth.schema_version"] == 1
    assert feature["info"]["depth.resize_policy"] == "source_size_bilinear_metric"


def test_episode_worker_reads_tables_without_shared_cache(run_config: dict[str, Any]) -> None:
    """Episode execution bypasses file caching even when its capacity is enabled."""
    from dap.contracts import ObjectRef
    from dap.storage.objects import ObjectStore

    run_config['nodes'][0]['video_task_granularity'] = 'episode'
    run_config['environment']['scratch']['cache_bytes'] = 1_000_000
    plan = build_plan(run_config)
    downloads: list[str] = []
    original = ObjectStore.download

    def download(store: ObjectStore, reference: ObjectRef, destination: Path) -> None:
        """Retain actual I/O while rejecting complete numeric-table downloads."""
        assert not reference.key.startswith('data/')
        downloads.append(reference.key)
        original(store, reference, destination)

    worker = FixtureWorker(run_config, run_config['nodes'][0])
    try:
        with patch.object(ObjectStore, 'download', download):
            for task in plan['tasks']:
                worker.execute(task)
    finally:
        worker.close()
    assert downloads
    directory = Path(run_config['environment']['scratch']['directory'])
    assert not (directory / 'cache').exists()
    assert not list(directory.glob('attempt-*'))


@pytest.mark.ray_integration
def test_real_ray_actor_execution_and_restart(run_config: dict[str, Any]) -> None:
    """Use a real local Ray runtime and resident workers with CPU model substitutes."""
    if os.environ.get("DAP_RUN_RAY_TESTS") != "1":
        pytest.skip("Set DAP_RUN_RAY_TESTS=1 for the real Ray process integration")
    import ray
    from dap.execution.runner import run_plan

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        plan = build_plan(run_config)
        first = run_plan(plan, worker_type=FixtureWorker)
        second = run_plan(plan, worker_type=FixtureWorker)
        assert first["computed"] == 1
        assert second["computed"] == 0 and second["reused"] == 1
    finally:
        ray.shutdown()


@pytest.mark.ray_integration
@pytest.mark.parametrize("pipeline", ["dinov2", "instance_segmentation"])
def test_real_ray_file_workers_and_resume(run_config: dict[str, Any], lerobot_root: Path, pipeline: str) -> None:
    """Two real actors publish separate complete files and reuse them after restart."""
    if os.environ.get("DAP_RUN_RAY_TESTS") != "1":
        pytest.skip("Set DAP_RUN_RAY_TESTS=1 for the real Ray process integration")
    import ray
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shutil
    from dap.execution.runner import run_plan

    config = copy.deepcopy(run_config)
    config["output"].pop("state_uri")
    config["nodes"][0].update(type="dinov2", params={"model": "fixture-model", "patch_vq_model": "fixture-vq",
                                                    "model_revision": "fixture-v1", "patch_vq_revision": "vq-v1",
                                                    "sample_all_frames": True, "batch_size": 1, "rows_per_part": 1})
    if pipeline == "instance_segmentation":
        config["nodes"][0].update(type=pipeline, params={"model_revision": "fixture", "reid": True})
    if os.environ.get("DAP_FEATURE_TEST_PYTHON"):
        config["environment"]["runtimes"]["cpu_fixture"]["python"] = os.environ["DAP_FEATURE_TEST_PYTHON"]
    metadata = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        row["tasks"] = ["move cup"]
    rows[1]["data/file_index"] = 4
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    pq.write_table(pa.table({"task_index": [0], "task": ["move cup"]}), lerobot_root / "meta/tasks.parquet")
    source = lerobot_root / "data/chunk-000/file-003.parquet"
    (source.parent / "file-004.parquet").write_bytes(source.read_bytes())
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        plan = build_plan(config)
        assert len(plan["tasks"]) == 2
        assert run_plan(plan, worker_type=FixtureWorker)["computed"] == 2
        shutil.rmtree(config["environment"]["scratch"]["directory"])
        config["environment"]["scratch"]["directory"] += "-restarted"
        resumed = run_plan(build_plan(config), worker_type=FixtureWorker)
        assert resumed["computed"] == 0 and resumed["reused"] == 2
        for data_path in ("file-003.parquet", "file-004.parquet"):
            path = Path(config["output"]["root_uri"]) / f"{pipeline}/task/schema=one/data/chunk-000" / data_path
            assert pq.ParquetFile(path).metadata.num_rows == (3 if pipeline == "dinov2" else 6)
    finally:
        ray.shutdown()


@pytest.mark.ray_integration
def test_real_ray_recovers_actor_crash_after_acceptance(run_config: dict[str, Any]) -> None:
    """A killed Actor's durable receipt survives its lost method response."""
    if os.environ.get("DAP_RUN_RAY_TESTS") != "1":
        pytest.skip("Set DAP_RUN_RAY_TESTS=1 for the real Ray process integration")
    import ray
    from dap.execution.runner import run_plan

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        plan = build_plan(run_config)
        result = run_plan(plan, worker_type=CrashAfterAcceptanceWorker)
        assert result["computed"] == 1
        assert result["publications"][0]["status"] == "published"
        unit_id = plan["tasks"][0]["unit_id"]
        attempts = list((output_store(run_config).root / "_units" / unit_id).iterdir())
        assert len(attempts) == 1 and attempts[0].is_dir()
    finally:
        ray.shutdown()


@pytest.mark.ray_integration
def test_publish_while_later_work_pending_and_resume_after_failure(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Business output survives later inference failure and is reused on restart."""
    if os.environ.get("DAP_RUN_RAY_TESTS") != "1":
        pytest.skip("Set DAP_RUN_RAY_TESTS=1 for the real Ray process integration")
    import shutil
    import ray
    from dap.execution.runner import run_plan
    from tests.dap.fake_models import WaitForPublishedWorker

    shutil.copytree(lerobot_root, lerobot_root.with_name("schema=two"))
    run_config["source"]["scan_uri"] = str(lerobot_root.parent)
    run_config["nodes"][0]["max_workers"] = 1
    run_config["execution"]["max_attempts"] = 1
    ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
    try:
        plan = build_plan(run_config)
        with pytest.raises(RuntimeError, match="failed after 1 attempts") as error:
            run_plan(plan, worker_type=WaitForPublishedWorker)
        assert "Injected later-file failure" in str(error.value.__cause__)
        first = Path(run_config["output"]["root_uri"]) / "optical_flow/task/schema=one/videos/observation.optical_flow.top/chunk-001/file-007.mp4"
        before = first.read_bytes()
        result = run_plan(plan, worker_type=FixtureWorker)
        assert result["computed"] == 1 and result["reused"] == 1
        assert first.read_bytes() == before
        assert len(list((output_store(run_config).root / "_units" / plan["tasks"][0]["unit_id"]).iterdir())) == 1
    finally:
        ray.shutdown()


@pytest.mark.ray_integration
@pytest.mark.parametrize("limit", [1, 2, 4])
def test_real_ray_episode_overlap_and_resume(
    run_config: dict[str, Any], lerobot_root: Path, limit: int,
) -> None:
    """One actor handles four real episode attempts and reuses all accepted outputs."""
    if os.environ.get("DAP_RUN_RAY_TESTS") != "1":
        pytest.skip("Set DAP_RUN_RAY_TESTS=1 for the real Ray process integration")
    import shutil
    import ray
    from dap.execution.runner import run_plan

    shutil.copytree(lerobot_root, lerobot_root.with_name("schema=two"))
    run_config["source"]["scan_uri"] = str(lerobot_root.parent)
    run_config["nodes"][0].update(video_task_granularity="episode", max_workers=1,
                                    max_in_flight_per_worker=limit)
    run_config["execution"]["max_in_flight"] = limit
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        plan = build_plan(run_config)
        assert len(plan["tasks"]) == 4
        assert all(task["kind"] == "episode_camera" for task in plan["tasks"])
        first = run_plan(plan, worker_type=FixtureWorker)
        assert first["computed"] == 4 and first["failed"] == 0
        assert all(result["status"] == "published" for result in first["publications"])
        resumed = run_plan(plan, worker_type=FixtureWorker)
        assert resumed["computed"] == 0 and resumed["reused"] == 4
    finally:
        ray.shutdown()
