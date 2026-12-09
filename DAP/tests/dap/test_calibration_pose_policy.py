"""Keep historical enforced validation while recording report-only exports."""

from pathlib import Path
import json
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.robot_camera_calibration.annotator import RobotCameraCalibrationAnnotator
from dap.annotations.robot_camera_calibration.schema import episode_values
from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.registry import definition
from tests.dap.test_calibration_files import configure, emit_episode


def pose_points() -> pa.Table:
    """Build a finite pose with the small orthogonality drift seen in production."""
    pose = np.eye(4)
    pose[0, 0] = 1.00003
    point = {"uv_px": [4., 5.], "camera_xyz_m": [1., 0., 3.], "in_front": True, "in_frame": True}
    return pa.table({"frame_index": [7], "source_reference_T_camera": [pose.reshape(16).tolist()],
                     "left_grasp_center": [point], "right_grasp_center": [point]})


def test_historical_default_still_rejects_nonorthogonal_pose() -> None:
    """Omitting the new option retains the previous failure behavior."""
    with pytest.raises(ValueError, match="Invalid camera pose matrices: frame=7"):
        episode_values(pose_points(), {}, pose_source="per_frame", endpoints=("left_grasp_center", "right_grasp_center"))


def test_new_node_and_templates_default_to_report_only() -> None:
    """New node defaults disable rejection while preserving an explicit switch."""
    import yaml

    assert definition("robot_camera_calibration").defaults["pose_validation"] == "report_only"
    root = Path(__file__).resolve().parents[2]
    template = yaml.safe_load((root / "configs/nodes/robot_camera_calibration.yaml").read_text())
    assert template["params"]["pose_validation"] == "report_only"


def test_unknown_pose_policy_is_rejected() -> None:
    """A misspelling must never silently bypass matrix enforcement."""
    with pytest.raises(ValueError, match="pose_validation must"):
        episode_values(pose_points(), {}, pose_validation="disabled", pose_source="per_frame", endpoints=("left_grasp_center", "right_grasp_center"))


def test_report_only_preserves_pose_values_and_measures_error() -> None:
    """Relaxing enforcement does not project, normalize or conceal the pose."""
    points = pose_points()
    report: dict[str, str | bool | int | float] = {}
    values = episode_values(points, {}, pose_validation="report_only", pose_source="per_frame", endpoints=("left_grasp_center", "right_grasp_center"),
                            validation_report=report)
    assert values["camera_pose"][0].as_py()[0] == pytest.approx(1.00003)
    assert report["policy"] == "report_only"
    assert report["passed"] is False
    assert report["failed_frames"] == 1
    assert report["max_orthogonality_error"] == pytest.approx(1.00003 ** 2 - 1)
    assert report["max_determinant_error"] == pytest.approx(.00003)


@pytest.mark.parametrize("failure", ["nonfinite", "bottom_row"])
def test_report_only_keeps_structural_checks(failure: str) -> None:
    """Nonfinite or nonhomogeneous poses remain unusable in either policy."""
    points = pose_points()
    pose = np.eye(4)
    pose[0, 3] = np.nan if failure == "nonfinite" else 0
    if failure == "bottom_row":
        pose[3, 0] = .01
    points = points.set_column(1, "source_reference_T_camera", pa.array([pose.reshape(16).tolist()]))
    with pytest.raises(ValueError, match="Invalid camera pose matrices"):
        episode_values(points, {}, pose_validation="report_only", pose_source="per_frame", endpoints=("left_grasp_center", "right_grasp_center"))


@pytest.mark.parametrize("publish_diagnostics", [False, True])
def test_report_stays_local_and_is_excluded_from_published_metadata(
    run_config: dict[str, Any], lerobot_root: Path, publish_diagnostics: bool,
) -> None:
    """Local receipts retain measured reports; public metadata stays compact."""
    config = configure(run_config, lerobot_root, "g1_urdf")
    config["nodes"][0]["params"].update(pose_validation="report_only", publish_diagnostics=publish_diagnostics)
    config["selection"]["episodes"] = [0]
    plan = build_plan(config)
    task = plan["tasks"][0]
    worker = Worker(config, config["nodes"][0])

    class Resident:
        """Run actual transformation and publication with substituted inference."""

        hello = {"python": "fixture"}

        def request(self, operation: str, *, work: dict[str, Any], output: str) -> list[dict[str, Any]]:
            """Emit fitted points with measured rotation drift."""
            annotator = RobotCameraCalibrationAnnotator()
            annotator.setup(task["params"])

            def infer(assigned: dict[str, Any], params: dict[str, Any], target: Path, **kwargs: object) -> None:
                """Replace only the expensive fitting stage."""
                emit_episode(assigned, target, "g1_urdf")
                path = target / "points.parquet"
                points = pq.ParquetFile(path).read()
                poses = points["source_reference_T_camera"].to_pylist()
                for pose in poses:
                    pose[0] = 1.00003
                points = points.set_column(points.schema.get_field_index("source_reference_T_camera"),
                                           "source_reference_T_camera", pa.array(poses, type=pa.list_(pa.float64(), 16)))
                pq.write_table(points, path)

            with patch("dap.annotations.robot_camera_calibration.g1.episode.run_episode", side_effect=infer):
                return annotator.annotate(work, ArtifactWriter(Path(output)))

    worker.resident = Resident()
    receipt = worker.execute(task)
    assert all(artifact["metadata"]["quality"]["pose_validation"]["passed"] is False
               for artifact in receipt["artifacts"])
    from dap.execution.plan import output_store

    local_receipt = output_store(config).read_json(f"_accepted/{task['unit_id']}.json")
    assert local_receipt["artifacts"][0]["metadata"]["quality"]["pose_validation"]["failed_frames"] == 3
    assert assemble_catalog(config, plan["catalogs"][0])["status"] == "published"
    for namespace in ("camera_calibration", "ee_calibration"):
        root = Path(config["output"]["root_uri"]) / namespace / task["dataset_key"]
        info = json.loads((root / "meta/info.json").read_text())
        assert "pose_validation_by_episode" not in info["annotation"]
        assert "pose_validation" not in json.dumps(info)
        assert info["annotation"]["coverage"][task["camera"]] == [0]
        assert info["annotation"]["usable_coverage"][task["camera"]] == []
        assert (root / task["data_path"]).is_file()
    assert not any("pose_validation" in path.name for path in Path(config["output"]["root_uri"]).rglob("*"))
