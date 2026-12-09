"""Calibration file ownership and native publication with bounded synthetic data."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.robot_camera_calibration.annotator import RobotCameraCalibrationAnnotator
from dap.annotations.robot_camera_calibration.schema import annotation_features, episode_values
from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.execution.worker import Worker
from dap.lerobot.reader import read_episode_index
from dap.outputs.assembly import assemble_catalog
from dap.annotations.robot_camera_calibration.adapters import ADAPTERS
from dap.registry import definition
from dap.storage.objects import ConflictError
from dap.outputs.publication import accepted


PROFILES = {
    # YAM MuJoCo scene with a per-episode calibration export; identity comes from a declared table.
    "yam_json": dict(camera="observation.images.top_camera", intrinsics="episode_json", episode_id="raw_episode_uuid",
                     scene="{dataset}/scenes/{episode_uuid}.xml", calibration_json="fixture/{episode_uuid}.json"),
    # YAM scene resolved per episode; intrinsics come from the scene camera.
    "yam_scene": dict(camera="observation.images.top", intrinsics="scene_camera", episode_id="episode_id",
                      scene="{dataset}/scenes/{episode_id}.xml", calibration_json="", expect_info={"robot_type": "YAM"}),
    # URDF, visual mesh archive and per-episode source camera parameters.
    "g1_urdf": dict(camera="observation.images.head", robot="g1_urdf", intrinsics="episode_parameters",
                    parameters_root="fixture", urdf="fixture", mesh_archive="fixture", pad_sites="fixture",
                    calibration_json="", expect_info={"robot_type": "gripper_source",
                                                      "conversion": {"coordinate_transform": "none"}}),
}
PER_FRAME = dict(pose_source="per_frame", endpoints=("left_grasp_center", "right_grasp_center"))


def profile_of(params: dict[str, Any]) -> str:
    """Name the profile a parameter set belongs to."""
    if params.get("robot") == "g1_urdf":
        return "g1_urdf"
    return "yam_scene" if params.get("intrinsics") == "scene_camera" else "yam_json"


def configure(config: dict[str, Any], dataset: Path, profile: str) -> dict[str, Any]:
    """Give the small source the camera, metadata and inputs of one calibration profile."""
    result = copy.deepcopy(config)
    spec = definition("robot_camera_calibration")
    values = PROFILES[profile]
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    old = next(key for key in info["features"] if ".images." in key)
    camera = values["camera"]
    info["features"][camera] = info["features"].pop(old)
    if profile == "yam_scene":
        info["robot_type"] = "YAM"
    elif profile == "g1_urdf":
        info.update(robot_type="gripper_source", conversion={"coordinate_transform": "none"})
    info_path.write_text(json.dumps(info))
    source = dataset / "videos" / old
    source.rename(source.with_name(camera))
    for path in (dataset / "meta/episodes").glob("chunk-*/*.parquet"):
        table = pq.ParquetFile(path).read()
        table = table.rename_columns([name.replace(old, camera) for name in table.column_names])
        if profile == "yam_scene":
            table = table.append_column("episode_id", pa.array(
                [f"episode_{index:032d}" for index in table["episode_index"].to_pylist()]))
        pq.write_table(table, path)
    provenance = dataset / "meta/provenance/chunk-000/file-000.parquet"
    provenance.parent.mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": [0, 1], "raw_episode_uuid": ["uuid0", "uuid1"]}), provenance)
    if profile == "yam_json":
        result["dataset"]["episode_tables"] = ["meta/provenance"]
    scene_names = [f"episode_{index:032d}" for index in (0, 1)] if profile == "yam_scene" else ["uuid0", "uuid1"]
    for name in scene_names:
        scene = dataset / f"scenes/{name}.xml"
        scene.parent.mkdir(exist_ok=True)
        scene.write_text("<mujoco/>")
    params = {**spec.defaults, **{key: "fixture" for key in spec.required},
              **{key: value for key, value in values.items() if key != "camera"},
              "scene": values.get("scene", "fixture").replace("{dataset}", str(dataset)), "mesh_dir": "fixture"}
    result["nodes"][0].update(type=spec.name, params=params)
    result["selection"]["cameras"] = [camera]
    return result


def emit_episode(work: dict[str, Any], output: Path, profile: str) -> None:
    """Replace only model inference with checked, moving-camera point records."""
    output.mkdir(parents=True)
    episode = work["episodes"][0]
    table = read_episode_index(Path(work["local_source"]), episode)
    point_type = pa.struct([("uv_px", pa.list_(pa.float64(), 2)), ("camera_xyz_m", pa.list_(pa.float64(), 3)),
                            ("in_front", pa.bool_()), ("in_frame", pa.bool_())])
    point = {"uv_px": [1., 2.], "camera_xyz_m": [0., 0., 1.], "in_front": True, "in_frame": True}
    names = PER_FRAME["endpoints"] if profile == "g1_urdf" else ("left_gripper", "right_gripper")
    for name in names:
        table = table.append_column(name, pa.array([point] * len(table), type=point_type))
    if profile == "g1_urdf":
        poses = np.tile(np.eye(4), (len(table), 1, 1))
        poses[:, 0, 3] = np.arange(len(table))
        table = table.append_column("source_reference_T_camera",
                                    pa.array(poses.reshape(-1, 16).tolist(), type=pa.list_(pa.float64(), 16)))
    pq.write_table(table, output / "points.parquet")
    pose = {"world_T_camera": np.eye(4).tolist(), "camera_T_world": np.eye(4).tolist(), "episode_uuid": "fixture"}
    (output / "final_extrinsics.json").write_text(json.dumps(pose))
    (output / "episode.json").write_text(json.dumps({"episode_uuid": "fixture"}))
    (output / "status.json").write_text(json.dumps({"status": "complete", "quality_passed": episode["episode_index"] == 0,
                                                    "quality_policy": "report_only"}))


class CalibrationResident:
    """Exercise real annotation and publication while substituting model optimization."""

    hello = {"python": "fixture"}

    def __init__(self, params: dict[str, Any]) -> None:
        """Create the actual calibration adapter."""
        self.annotator = RobotCameraCalibrationAnnotator()
        self.annotator.setup(params)

    def request(self, action: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
        """Substitute episode inference, retaining serialization and assembly."""
        profile = profile_of(self.annotator.params)
        if profile == "g1_urdf":
            with patch("dap.annotations.robot_camera_calibration.g1.episode.run_episode",
                       side_effect=lambda assigned, params, target, **kwargs: emit_episode(assigned, target, profile)):
                return self.annotator.annotate(work, ArtifactWriter(Path(output)))
        episode_works = iter([{**work, "episodes": [episode]} for episode in work["episodes"]])

        def infer(args: Any) -> None:
            """Check template resolution before emitting the substituted result."""
            if profile == "yam_scene":
                assert args.intrinsics == "scene_camera" and args.calibration_json is None
                assert args.scene.name == f"episode_{args.episode:032d}.xml"
            else:
                assert args.calibration_json.name == f"uuid{args.episode}.json"
            emit_episode(next(episode_works), args.output, profile)

        with patch("dap.annotations.robot_camera_calibration.inference.run_episode", side_effect=infer):
            return self.annotator.annotate(work, ArtifactWriter(Path(output)))

    def terminate(self) -> None:
        """The substitute owns no subprocess."""


@pytest.mark.parametrize("kind", ["yam_json", "yam_scene", "g1_urdf"])
@pytest.mark.parametrize("selected", [None, [1]])
@pytest.mark.parametrize("publish_diagnostics", [True, False])
def test_calibration_file_plan_execution_publication_and_resume(run_config: dict[str, Any], lerobot_root: Path,
                                                               tmp_path: Path, kind: str, selected: list[int] | None,
                                                               publish_diagnostics: bool) -> None:
    """Independent episodes form paired files; report-only QA is not usable coverage."""
    config = configure(run_config, lerobot_root, kind)
    config["nodes"][0]["params"]["publish_diagnostics"] = publish_diagnostics
    config["selection"]["episodes"] = selected
    plan = build_plan(config)
    assert len(plan["tasks"]) == (2 if selected is None else 1)
    task = plan["tasks"][0]
    assert task["kind"] == "episode"
    assert len(task["episodes"]) == 1
    # Only a declared episode table is pinned; the others stay out of the task inputs.
    assert any(key.startswith("meta/provenance") for key in task["files"]) is (kind == "yam_json")
    worker = Worker(config, config["nodes"][0])
    worker.resident = CalibrationResident(task["params"])
    receipt = worker.execute(task)
    assert any(item["metadata"]["kind"] == "diagnostic" for item in receipt["artifacts"]) is publish_diagnostics
    assert receipt["work_contract"] == "robot_camera_calibration-episode"
    assert worker.execute(task) == receipt
    catalog = plan["catalogs"][0]
    if selected is None:
        assert assemble_catalog(config, catalog)["status"] == "computed_only"
        for remaining in plan["tasks"][1:]:
            worker.execute(remaining)
    assemble_catalog(config, catalog)
    assert assemble_catalog(config, catalog)["status"] == "published"
    assert (Path(config["output"]["root_uri"]) / "robot_camera_calibration").exists() is publish_diagnostics
    for namespace in ("camera_calibration", "ee_calibration"):
        root = Path(config["output"]["root_uri"]) / namespace / task["dataset_key"]
        table = pq.ParquetFile(root / task["data_path"]).read()
        assert table["index"].to_pylist() == [0, 1, 2, 3, 4, 5]
        feature = table.column_names[-1]
        if selected is not None:
            if namespace == "camera_calibration":
                assert np.isnan(table[feature][0].as_py()).all()
            else:
                assert table[feature][0].as_py() is None
        info = json.loads((root / "meta/info.json").read_text())
        assert info["annotation"]["usable_coverage"][task["camera"]] == ([0] if selected is None else [])
        if kind == "g1_urdf" and namespace == "camera_calibration":
            assert [table[feature][i].as_py()[3] for i in range(3, 6)] == [0., 1., 2.]
    config["selection"]["episodes"] = [0] if selected is not None else [1]
    other = build_plan(config)
    worker.execute(other["tasks"][0])
    with pytest.raises(ConflictError, match="selection|published"):
        assemble_catalog(config, other["catalogs"][0])


def test_per_frame_poses_preserve_the_source_frame() -> None:
    """Source camera translation applies to each endpoint at that frame."""
    pose = np.eye(4); pose[0, 3] = 2.
    point = {"uv_px": [4., 5.], "camera_xyz_m": [1., 0., 3.], "in_front": True, "in_frame": True}
    table = pa.table({"source_reference_T_camera": [pose.reshape(16).tolist()],
                      "left_grasp_center": [point], "right_grasp_center": [point]})
    values = episode_values(table, {}, **PER_FRAME)
    assert values["ee_trace"][0].as_py()[0]["world_xyz_m"] == [3., 0., 3.]
    assert annotation_features(ADAPTERS["silhouette_fit", "g1_urdf"].feature_info)["camera_pose"]["info"]["static_within_episode"] is False
    pose[0, 0] = 2.
    table = table.set_column(0, "source_reference_T_camera", pa.array([pose.reshape(16).tolist()]))
    with pytest.raises(ValueError, match="pose"):
        episode_values(table, {}, **PER_FRAME)


@pytest.mark.parametrize("failure", ["nonfinite", "rotation", "reflection", "bottom_row"])
def test_invalid_camera_pose_reports_first_frame_and_invariants(failure: str) -> None:
    """Reject bad persisted poses with the frame and numerical failure context."""
    poses = np.tile(np.eye(4), (3, 1, 1))
    if failure == "nonfinite":
        poses[1, 0, 3] = np.nan
    elif failure == "rotation":
        poses[1, 0, 0] = 1.01
    elif failure == "reflection":
        poses[1, 0, 0] = -1.
    else:
        poses[1, 3, 0] = 0.01
    table = pa.table({"source_reference_T_camera": poses.reshape(3, 16).tolist()})

    with pytest.raises(ValueError, match="frame=1.*orthogonality_error=.*determinant=.*bottom_row_error="):
        episode_values(table, {}, **PER_FRAME)


def test_calibration_configuration_requires_dataset_assets() -> None:
    """Each method and robot requires its own inputs without imposing them on the others."""
    spec = definition("robot_camera_calibration")
    params = {key: "fixture" for key in spec.required}
    with pytest.raises(ValueError, match="paths"):
        spec.validate(params)
    params.update(robot="g1_urdf", intrinsics="episode_parameters", parameters_root="fixture",
                  urdf="fixture", mesh_archive="fixture", pad_sites="fixture")
    spec.validate(params)
    params["robot"] = "unknown"
    with pytest.raises(ValueError, match="robot"):
        spec.validate(params)
    params.update(robot="g1_urdf", parameters_format="zip")
    with pytest.raises(ValueError, match="parameters_format"):
        spec.validate(params)


@pytest.mark.parametrize("kind", ["yam_json", "g1_urdf"])
def test_episode_failure_does_not_accept_partial_file(run_config: dict[str, Any], lerobot_root: Path,
                                                     kind: str) -> None:
    """Failed episodes leave successful receipts reusable without publishing partial files."""
    config = configure(run_config, lerobot_root, kind)
    plan = build_plan(config)
    first, task = plan["tasks"]
    worker = Worker(config, config["nodes"][0])
    worker.resident = CalibrationResident(task["params"])
    receipt = worker.execute(first)
    original = emit_episode

    def emit_or_fail(work: dict[str, Any], output: Path, profile: str) -> None:
        """Retain the first episode's real serialization before simulating failure."""
        if work["episodes"][0]["episode_index"] == 1:
            raise ValueError("Second episode failed")
        original(work, output, profile)

    with patch("tests.dap.test_calibration_files.emit_episode", side_effect=emit_or_fail):
        with pytest.raises(ValueError, match="Second episode"):
            worker.execute(task)
    assert worker.resident is None
    assert accepted(worker.destination, task["unit_id"], task["signature"]) is None
    assert accepted(worker.destination, first["unit_id"], first["signature"]) == receipt
    assert assemble_catalog(config, plan["catalogs"][0])["status"] == "computed_only"
    worker.resident = CalibrationResident(task["params"])
    assert worker.execute(first) == receipt
    worker.execute(task)
    assert assemble_catalog(config, plan["catalogs"][0])["status"] == "published"


def test_dense_camera_file_missing_whole_batches(tmp_path: Path) -> None:
    """Unselected batches use NaN vectors that round-trip through fixed-list Parquet."""
    from dap.annotations.robot_camera_calibration.schema import CAMERA_POSE_TYPE
    from dap.outputs.file_tables import assemble_file

    source = pa.table({"index": list(range(6)), "frame_index": list(range(6)), "timestamp": np.arange(6) / 30.,
                       "episode_index": [0, 0, 0, 1, 1, 1], "task_index": [0] * 6})
    pq.write_table(source, tmp_path / "source.parquet")
    part = source.slice(3).append_column("observation.camera_pose.head", pa.array([np.eye(4).reshape(16).tolist()] * 3, type=CAMERA_POSE_TYPE))
    pq.write_table(part, tmp_path / "part.parquet")
    assemble_file(tmp_path / "source.parquet", tmp_path / "output.parquet", [tmp_path / "part.parquet"],
                  dense=True, max_cached_parts=1, batch_size=2)
    result = pq.ParquetFile(tmp_path / "output.parquet").read()
    assert result.select(source.column_names).equals(source)
    assert np.isnan(result["observation.camera_pose.head"][0].as_py()).all()
    assert result["observation.camera_pose.head"][3].as_py() == np.eye(4).reshape(16).tolist()


def test_dense_camera_file_keeps_sequence_metadata_with_preserved_columns(tmp_path: Path) -> None:
    """Preserved row-mapping columns must not replace the calibration feature metadata."""
    from dap.annotations.robot_camera_calibration.schema import CAMERA_POSE_TYPE
    from dap.lerobot.reader import INDEX_COLUMNS
    from dap.outputs.file_tables import assemble_file

    source = pa.table({"index": list(range(6)), "frame_index": list(range(6)), "timestamp": np.arange(6) / 30.,
                       "episode_index": [0] * 6, "task_index": [0] * 6, "source_timestamp": [100, 200, 300, 400, 500, 600]})
    pq.write_table(source, tmp_path / "source.parquet")
    pose = pa.array([np.eye(4).reshape(16).tolist()] * 6, type=CAMERA_POSE_TYPE)
    pq.write_table(source.select(list(INDEX_COLUMNS)).append_column("observation.camera_pose.head", pose),
                   tmp_path / "part.parquet")
    assemble_file(tmp_path / "source.parquet", tmp_path / "output.parquet", [tmp_path / "part.parquet"],
                  dense=True, max_cached_parts=1, preserve_columns=("source_timestamp",))
    result = pq.ParquetFile(tmp_path / "output.parquet")
    carried = ["index", "source_timestamp"]
    assert result.read().select(carried).to_pylist() == source.select(carried).to_pylist()
    features = json.loads(result.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    assert features["observation.camera_pose.head"] == {
        "feature": {"dtype": "float32", "_type": "Value"}, "length": 16, "_type": "Sequence"}


def test_calibration_plan_groups_each_output_path() -> None:
    """Two source files produce two owners even when a video contains all episodes."""
    from dap.annotations.robot_camera_calibration.planning import file_tasks

    camera = "observation.images.head"
    episodes = [{"episode_index": index, "first_index": index * 3, "data_spans": [{"path": f"data/file-{index // 2}.parquet"}],
                 "videos": {camera: [{"path": "videos/shared.mp4", "start": index * 3, "stop": (index + 1) * 3}]},
                 "metadata_file": "meta/episodes/file.parquet", "metadata_row": {}} for index in range(3)]
    layout = {"info": {}}
    dataset = {"key": "task_327/schema=gripper", "uri": "/source"}
    params = {"method": "silhouette_fit", "robot": "g1_urdf"}
    pin = lambda path: {"key": path, "etag": "fixture", "size": 1}
    tasks = file_tasks(dataset, layout, episodes, [camera], {"id": "calibration"}, params,
                       "signature", "revision", pin, None, lambda members: [], lambda key: b"")
    assert [len(task["episodes"]) for task in tasks] == [2, 1]
    assert len({task["unit_id"] for task in tasks}) == 2
    episodes[0]["data_spans"].append({"path": "data/other.parquet"})
    with pytest.raises(ValueError, match="span"):
        file_tasks(dataset, layout, episodes, [camera], {"id": "calibration"}, params,
                   "signature", "revision", pin, None, lambda members: [], lambda key: b"")


def test_calibration_publication_failure_reuses_assembled_file(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """A failed delivery preserves all GPU receipts and the accepted CPU result."""
    from dap.execution.progress import plan_progress
    from dap.annotations.robot_camera_calibration.file_output import finish_file
    from dap.outputs.publication import Publisher

    config = configure(run_config, lerobot_root, "g1_urdf")
    plan = build_plan(config)
    worker = Worker(config, config["nodes"][0])
    worker.resident = CalibrationResident(plan["tasks"][0]["params"])
    for task in plan["tasks"]:
        worker.execute(task)
    with patch.object(Publisher, "publish", side_effect=OSError("Delivery unavailable")):
        with pytest.raises(OSError, match="Delivery unavailable"):
            assemble_catalog(config, plan["catalogs"][0])
    group = plan["catalogs"][0]["file_groups"][0]
    assert accepted(worker.destination, group["unit_id"], plan["catalogs"][0]["signature"]) is not None
    with patch("dap.annotations.robot_camera_calibration.file_output.finish_file", wraps=finish_file) as assemble:
        result = assemble_catalog(config, plan["catalogs"][0])
    assert result["status"] == "published"
    assemble.assert_not_called()
    assert plan_progress(plan) == {"total": 2, "accepted": 2, "published": 2,
                                   "pending_inference": 0, "pending_publication": 0,
                                   "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0}


@pytest.mark.parametrize("publish_diagnostics", [False, True])
@pytest.mark.parametrize('kind', ['g1_urdf', 'yam_json', 'yam_scene'])
def test_prior_fallback_publishes_failure_reason_and_excludes_usable_coverage(
    run_config: dict[str, Any], lerobot_root: Path, publish_diagnostics: bool, kind: str,
) -> None:
    """Failed fits still publish aligned files and QA without requiring diagnostics."""
    config = configure(run_config, lerobot_root, kind)
    config["nodes"][0]["params"]["publish_diagnostics"] = publish_diagnostics
    plan = build_plan(config)
    worker = Worker(config, config["nodes"][0])
    worker.resident = CalibrationResident(plan["tasks"][0]["params"])
    original = emit_episode

    def emit_fallback(work: dict[str, Any], output: Path, kind: str) -> None:
        """Substitute only inference, retaining real serialization and publication."""
        original(work, output, kind)
        if work["episodes"][0]["episode_index"] != 1:
            return
        quality = {"passed": False, "needs_review": True, "failure_reason": "sam_segmentation_failed",
                   "error_type": "CalledProcessError", "error": "SAM3 exited with code 1",
                   "fallback": "source_camera_prior"}
        path = output / "final_extrinsics.json"
        pose = json.loads(path.read_text())
        path.write_text(json.dumps({**pose, "quality": quality}))

    with patch("tests.dap.test_calibration_files.emit_episode", side_effect=emit_fallback):
        for task in plan["tasks"]:
            worker.execute(task)
    catalog = plan["catalogs"][0]
    assert assemble_catalog(config, catalog)["status"] == "published"
    # A second delivery reuses the same immutable files and does not duplicate failures.
    assert assemble_catalog(config, catalog)["status"] == "published"
    for namespace in ("camera_calibration", "ee_calibration"):
        root = Path(config["output"]["root_uri"]) / namespace / catalog["dataset_key"]
        annotation = json.loads((root / "meta/info.json").read_text())["annotation"]
        assert annotation["coverage"][plan["tasks"][0]["camera"]] == [0, 1]
        assert annotation["usable_coverage"][plan["tasks"][0]["camera"]] == [0]
        quality = annotation["quality_by_episode"]["1"]
        assert quality["failure_reason"] == "sam_segmentation_failed"
        assert quality["fallback"] == "source_camera_prior"
        assert quality["error"] == "SAM3 exited with code 1"
        assert "pose_validation" not in quality
        qa = json.loads((root / "meta/qa.json").read_text())
        assert qa["schema_version"] == 1
        assert qa["total_covered"] == 2
        assert qa["total_below_bar"] == 1
        assert qa["by_reason"]["sam_segmentation_failed"] == {"count": 1, "episodes": {"1": quality}}
        table = pq.ParquetFile(root / plan["tasks"][0]["data_path"]).read()
        assert table["index"].to_pylist() == [0, 1, 2, 3, 4, 5]
