"""Source-provided geometry export, manifest coverage and immutable parameter checks."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.robot_camera_calibration.annotator import RobotCameraCalibrationAnnotator
from dap.annotations.robot_camera_calibration.file_output import finish_file
from dap.annotations.robot_camera_calibration.planning import file_tasks, split_file_tasks
from dap.annotations.robot_camera_calibration.source_export import MANIFEST_METHOD, load_manifest, source_geometry
from dap.contracts import ArtifactWriter
from dap.registry import definition

CAMERA = "observation.images.cam_high"
SOURCE_FILES = ["meta/conversion.json", "meta/source_episodes.jsonl"]


def export_params(**extra: object) -> dict[str, object]:
    """Valid source-export parameters without any segmentation model asset."""
    return {**definition("robot_camera_calibration").defaults, "method": "source_export", "publish_diagnostics": False,
            "parameters_manifest_sha256": "a" * 64, **extra}


def test_source_export_parameters_do_not_require_sam_assets() -> None:
    """Source geometry uses a pinned manifest rather than a segmentation model."""
    definition("robot_camera_calibration").validate(export_params(
        parameters_manifest="/shared/manifest.json", model_revision="source-v1"))


def index_table(count: int) -> pa.Table:
    """Validated source rows that head an exported point table."""
    return pa.table({"timestamp": [0.] * count, "frame_index": list(range(count)), "episode_index": [7] * count,
                     "index": list(range(count)), "task_index": [0] * count})


def test_source_geometry_converts_gl_and_projects_both_sides() -> None:
    """A camera facing world -Z projects endpoints with OpenCV optical axes."""
    pose = np.tile(np.eye(4), (2, 1, 1))
    intrinsic = np.tile(np.array([[100., 0, 50], [0, 100, 40], [0, 0, 1]]), (2, 1, 1))
    left = np.array([[.1, .2, -1], [.1, .2, 1]])
    right = np.array([[0., 0, -2], [2., 0, -1]])
    points, poses = source_geometry(index_table(2), pose, intrinsic, left, right, width=100, height=80)
    assert points['index'].to_pylist() == [0, 1]
    np.testing.assert_allclose(poses[0], np.diag([1, -1, -1, 1]))
    assert points["left_gripper"][0].as_py()["uv_px"] == [60., 20.]
    assert not points["left_gripper"][1].as_py()["in_front"]
    assert not points["right_gripper"][1].as_py()["in_frame"]


@pytest.mark.parametrize("field", ["pose", "intrinsic", "endpoint"])
def test_source_geometry_rejects_invalid_parameters(field: str) -> None:
    """Do not publish nonrigid transforms, invalid intrinsics or nonfinite points."""
    pose = np.eye(4)[None]
    intrinsic = np.eye(3)[None]
    endpoint = np.array([[0., 0, -1]])
    if field == "pose":
        pose[0, 0, 0] = 2
    elif field == "intrinsic":
        intrinsic[0, 0, 0] = 0
    else:
        endpoint[0, 0] = np.nan
    with pytest.raises(ValueError):
        source_geometry(index_table(1), pose, intrinsic, endpoint, endpoint, width=10, height=10)


def test_real_parameter_export_and_dense_assembly(tmp_path: Path) -> None:
    """Actual NPZ/Parquet IO retains source indices, world points and semantics."""
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    (source / "meta").mkdir()
    table = pa.table({"index": [51, 52], "frame_index": [0, 1], "episode_index": [7, 7],
                      "task_index": [3, 3], "timestamp": pa.array([0, 1 / 15], type=pa.float32()),
                      "observation.state": [[0.] * 14] * 2})
    pq.write_table(table, source / "data/file.parquet")
    (source / "meta/conversion.json").write_text("{}")
    parameter = tmp_path / "episode.npz"
    np.savez(parameter, world_from_gl=np.tile(np.eye(4), (2, 1, 1)), intrinsics=np.tile(np.eye(3), (2, 1, 1)),
             left_world=np.tile([0., 0, -1], (2, 1)), right_world=np.tile([1., 0, -1], (2, 1)),
             state=np.zeros((2, 14)), frame_index=np.arange(2), image_size=[10, 8])
    manifest = {"schema_version": 1, "method": MANIFEST_METHOD, "datasets": {"clean/task": {
        "conversion": {"revision": "fixed"}, "metadata_sha256": {"meta/conversion.json": hashlib.sha256(b"{}").hexdigest()},
        "episodes": {"7": {"path": parameter.name, "sha256": hashlib.sha256(parameter.read_bytes()).hexdigest(), "source_hdf5": "episode7.hdf5"}}}}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    params = export_params(parameters_manifest=str(manifest_path),
                           parameters_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    work = {"kind": "episode", "node": "robot_camera_calibration", "file_group_id": "group", "camera": CAMERA,
            "local_source": str(source), "dataset_key": "clean/task", "data_path": "data/file.parquet", "params": params,
            "info": {"features": {CAMERA: {"shape": [8, 10, 3]}}},
            "episodes": [{"episode_index": 7, "length": 2, "data_spans": [{"path": "data/file.parquet", "start": 51, "stop": 53, "episode_start": 0}]}]}
    annotator = RobotCameraCalibrationAnnotator()
    annotator.setup(params)
    output = ArtifactWriter(tmp_path / "output")
    parts = annotator.annotate(work, output)
    assert not any(item["metadata"]["kind"] == "diagnostic" for item in parts)
    finished = finish_file(work, output, parts)
    assert len(finished) == 2
    pose = pq.read_table(output.root / finished[0]["path"])
    assert pose["index"].to_pylist() == [51, 52]
    np.testing.assert_allclose(np.array(pose[CAMERA.replace("images", "camera_pose")].to_pylist())[0].reshape(4, 4), np.diag([1, -1, -1, 1]))
    assert "no fitted calibration" in finished[0]["metadata"]["info"]["features"][CAMERA.replace("images", "camera_pose")]["info"]["method"]
    parameter.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        annotator.annotate(work, ArtifactWriter(tmp_path / "changed"))
    with pytest.raises(ValueError, match="checksum"):
        load_manifest(manifest_path, "0" * 64)


def test_planning_pins_declared_sources_and_rejects_uncovered_episodes(tmp_path: Path) -> None:
    """Only declared source files are pinned; metadata expectations and coverage fail while planning."""
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "method": MANIFEST_METHOD,
                               "datasets": {"clean/task": {"episodes": {"7": {}}}}}))
    params = export_params(parameters_manifest=str(path), source_files=SOURCE_FILES,
                           parameters_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           expect_info={"robot_type": "expected_robot"})
    episode = {"episode_index": 7, "first_index": 100, "metadata_file": "meta/episodes/file.parquet",
               "data_spans": [{"path": "data/file.parquet"}], "videos": {CAMERA: [{"path": "videos/head.mp4"}]}}
    dataset = {"key": "clean/task", "uri": str(tmp_path / "source")}

    def pin(key: str) -> dict[str, str | int]:
        """Represent a stable source object without reading external storage."""
        return {"key": key, "size": 1, "etag": "fixed"}

    def plan(selected: list[dict], cameras: list[str], info: dict) -> list[dict]:
        return file_tasks(dataset, {"info": info}, selected, cameras, {"id": "calibration"}, params,
                          "signature", "revision", pin, None, lambda members: [], lambda key: b"")

    with pytest.raises(ValueError, match="exactly one selected camera"):
        plan([episode], [CAMERA, "observation.images.cam_left_wrist"], {"robot_type": "expected_robot"})
    files = plan([episode], [CAMERA], {"robot_type": "expected_robot"})
    tasks, groups = split_file_tasks(files)
    assert len(tasks) == len(groups) == 1
    assert set(SOURCE_FILES) <= tasks[0]["files"].keys()
    with pytest.raises(ValueError, match="cover the selected episodes"):
        plan([{**episode, "episode_index": 8}], [CAMERA], {"robot_type": "expected_robot"})
    with pytest.raises(ValueError, match="does not satisfy"):
        plan([episode], [CAMERA], {"robot_type": "other_robot"})
