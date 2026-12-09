"""Exercise Agibot fitting orchestration without CUDA or model assets."""

from __future__ import annotations

import json
import sys
import subprocess
from argparse import Namespace
from pathlib import Path
from threading import Lock
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.optimize import OptimizeResult

from dap.annotations.robot_camera_calibration.g1.run import fit_prepared
from dap.annotations.robot_camera_calibration.g1.gripper import G1Gripper


@pytest.mark.parametrize("outlier_count", [1, 40])
@pytest.mark.parametrize("substitution", [None, {"usage": "first_pose_initialization_only", "donor_source_episode_id": 124}])
@pytest.mark.parametrize("timeline", ["aligned", "synced", "no_usable"])
def test_prepare_source_reference_outliers(tmp_path: Path, outlier_count: int, substitution: dict[str, Any] | None,
                                          timeline: str) -> None:
    """Minority flange jumps are diagnosed; loss of the dominant cluster stops."""
    from dap.annotations.robot_camera_calibration.g1.run import prepare

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"robot_type": "agibotworld_gripper",
        "conversion": {"coordinate_transform": "none"}, "fps": 30,
        "data_path": "data.parquet", "video_path": "video.mp4"}))
    count = 64
    table = pa.table({"index": list(range(count)), "timestamp": np.arange(count) / 30,
                      "frame_index": list(range(count)), "episode_index": [0] * count,
                      "task_index": [0] * count, "source.episode_id": [123] * count})
    for name, dimensions in (("joint", 14), ("head", 2), ("waist", 2), ("end", 6), ("effector", 2)):
        values = np.zeros((count, dimensions))
        if name == "effector":
            values[0] = np.nan
        table = table.append_column(f"observation.states.{name}.position", pa.array(values.tolist()))
    pq.write_table(table, tmp_path / "data.parquet")
    pad_sites = tmp_path / "pad_sites.json"
    pad_sites.write_text("{}")
    args = Namespace(dataset=tmp_path, episode=0, camera="observation.images.head", source_parameters=tmp_path / "episode_123/parameters/camera",
                     source_episode_column="source.episode_id", state_columns={"joint": "observation.states.joint.position", "head": "observation.states.head.position",
                      "waist": "observation.states.waist.position", "end": "observation.states.end.position",
                      "effector": "observation.states.effector.position"},
                     urdf=pad_sites, mesh_archive=pad_sites, pad_sites=pad_sites, samples=8,
                     output=tmp_path / "output")
    is_synced = timeline != "aligned"
    if is_synced:
        args.sync_mapping = {"video_frame_indices": [index // 2 for index in range(count)],
                             "source_frame_indices": [index // 2 for index in range(count)],
                             "eligible_rows": list(range(1, count, 2))}
        if timeline == "no_usable":
            args.sync_mapping["eligible_rows"] = []
    row = {"length": count, "data/chunk_index": 0, "data/file_index": 0,
           "videos/observation.images.head/chunk_index": 0,
           "videos/observation.images.head/file_index": 0,
           "videos/observation.images.head/from_timestamp": 0}
    model = MagicMock()
    model.faces = np.array([[0, 1, 2]])
    model.calibrate_base.return_value = np.array([0., 0., -.3])
    model.vertices.return_value = np.zeros((3, 3))
    model.finger_workspace.return_value = np.zeros((2, 8, 3))

    def set_state(states: dict[str, np.ndarray], index: int) -> None:
        """Supply a shared source-reference jump on the first frames."""
        left, right = np.eye(4), np.eye(4)
        if index < outlier_count:
            jump = .45 + index * .01 if outlier_count > count // 2 else .45
            left[2, 3], right[2, 3] = jump, jump
        model.poses = {"arm_l_end_link": left, "arm_r_end_link": right, "head_link2": np.eye(4)}

    model.set_state.side_effect = set_state
    capture = MagicMock()
    capture.get.side_effect = lambda prop: {3: 8, 4: 8, 5: 30, 7: count}[prop]
    capture.read.return_value = (True, np.zeros((8, 8, 3), np.uint8))
    with (
        patch("dap.annotations.robot_camera_calibration.g1.run.metadata_row", return_value=row),
        patch("dap.annotations.robot_camera_calibration.g1.run.cv2.VideoCapture", return_value=capture),
        patch("dap.annotations.robot_camera_calibration.g1.run.read_source_calibration",
              return_value=(np.eye(3), np.zeros(5), np.tile(np.eye(4), (count, 1, 1)))),
        patch("dap.annotations.robot_camera_calibration.g1.run.read_initialization_substitution", return_value=substitution),
        patch("dap.annotations.robot_camera_calibration.g1.run.G1Model", return_value=model),
    ):
        if outlier_count > count // 2:
            with pytest.raises(ValueError, match="dominant"):
                prepare(args)
            assert not args.output.exists()
            return
        prepare(args)
    info = json.loads((args.output / "episode.json").read_text())
    assert info["initialization_substitution"] == substitution
    assert json.loads((args.output / "preparation.json").read_text())["initialization_substitution"] == substitution
    assert info["fk_outlier_frames"] == [0]
    if timeline == "no_usable":
        assert info["sample_frames"] == []
        assert info["sampling_quality"]["failure_reason"] == "insufficient_usable_source_frames"
        capture.set.assert_not_called()
        assert np.load(args.output / "geometry.npz")["vertices"].shape == (0, 0, 3)
        assert len(pq.ParquetFile(args.output / "alignment.parquet").read()) == count
        return
    assert (0 in info["sample_frames"]) is (not is_synced)
    # Source end-state outliers affect translation estimation, not joint/FK sampling.
    if is_synced:
        assert info["video_frame_indices"] == args.sync_mapping["video_frame_indices"]
        assert [call.args[1] for call in capture.set.call_args_list] == [frame // 2 for frame in info["sample_frames"]]
        assert all(frame % 2 == 1 for frame in info["sample_frames"])
    else:
        assert info["train_frames"] == [0, 16, 32, 48]
        assert info["held_out_frames"] == [8, 24, 40, 56]
    assert len(pq.ParquetFile(args.output / "alignment.parquet").read()) == count


@pytest.mark.parametrize("objective", [.6, .7, .85, .86])
def test_initialization_review_threshold(objective: float, tmp_path: Path) -> None:
    """All finite initializations continue and retain their review classification."""
    from dap.annotations.robot_camera_calibration.fit import automatic_initialization

    result = OptimizeResult(fun=objective, x=np.zeros(6), nit=1, success=True)
    with (
        patch.dict(sys.modules, {"torch": MagicMock(Tensor=type("Tensor", (), {}))}),
        patch("dap.annotations.robot_camera_calibration.fit.MeshRenderer"),
        patch("dap.annotations.robot_camera_calibration.fit.differential_evolution", return_value=result),
    ):
        args = (np.zeros((2, 3, 3)), np.array([[0, 1, 2]]), np.ones((2, 8, 8), bool),
                np.eye(3), np.eye(4), tmp_path, tmp_path, .1, 15., 1, 0)
        _, report = automatic_initialization(*args)
        expected = "pass" if objective <= .65 else "review" if objective <= .85 else "below_threshold"
        assert report["status"] == expected
        assert report["needs_review"] is (objective > .65)



@pytest.mark.parametrize("opening, expected", [(float("nan"), 60.), (-3., 0.), (130., 105.)])
def test_gripper_opening_fallback(opening: float, expected: float) -> None:
    """Missing and impossible apertures resolve to finite solvable CAD positions."""
    gripper = G1Gripper.__new__(G1Gripper)
    gripper.solutions = {}

    def solve_exact(value: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Represent a linkage with a hard upper travel limit."""
        if value > 105.:
            raise ValueError("Outside CAD travel")
        return np.array([0., 0., value]), np.zeros((2, 3)), 0.

    with patch.object(gripper, "_solve_exact", side_effect=solve_exact):
        center, _, _ = gripper.solve(opening)
    assert center[2] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("failure", [None, "no_usable_frames", "segmentation", "camera_plane", "foreground", "refinement", "export"])
@pytest.mark.parametrize("is_enforced", [False, True])
@pytest.mark.parametrize("is_overlap", [False, True])
def test_fit_preserves_filtered_geometry_and_holdout(
    tmp_path: Path, failure: str | None, is_enforced: bool, is_overlap: bool,
) -> None:
    """Fits retain sample alignment; failures export the moving source prior with provenance."""
    gate = Lock() if is_overlap else None
    options = {"device_lock": gate} if is_overlap else {}
    info = {"sample_frames": list(range(8)), "train_frames": [0, 2, 4, 6],
            "held_out_frames": [1, 3, 5, 7], "K": np.eye(3).tolist(), "D": [0.] * 5,
            "width": 8, "length": 8}
    if failure == "no_usable_frames":
        info["sampling_quality"] = {"passed": False, "eligible_frames": 0, "requested_frames": 14,
                                     "failure_reason": "insufficient_usable_source_frames"}
    config = {"urdf": "fixture", "mesh_archive": "fixture", "pad_sites": "fixture",
              "seed": 0, "sam3_python": sys.executable, "sam3_root": "fixture",
              "sam3_checkpoint": "fixture", "prompt": "robot arm", "threshold": .4,
              "easyhec_root": "fixture", "nvdiffrast_root": "fixture",
              "translation_bound": .1, "rotation_bound": 15., "search_generations": 1,
              "iterations": 1, "min_iou": .65, "min_valid_iou": .8,
              "enforce_quality": is_enforced, "video_frames": -1, "auto_init_review_objective": .85}
    for name, value in {"status": {"status": "prepared"}, "config": config,
                        "preparation": {"model_sha256": {}}, "episode": info,
                        "segmentation": {"segmented_frames": [0, 1, 3, 4, 5, 6, 7]}}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    vertices = np.arange(8 * 3 * 3).reshape(8, 3, 3)
    prior = np.eye(4)
    prior[0, 3] = .05
    base_head = np.tile(np.eye(4), (8, 1, 1))
    base_head[:, 0, 3] = np.arange(8) * .01
    base_source = np.eye(4)
    base_source[1, 3] = .2
    np.savez(tmp_path / "geometry.npz", vertices=vertices, faces=[[0, 1, 2]],
             finger_workspace=np.zeros((8, 2, 8, 3)), camera_T_head_prior=prior,
             base_T_head=base_head, base_T_source=base_source)
    np.savez(tmp_path / "states.npz", joint=np.zeros((8, 14)))
    alignment = pa.table({"index": list(range(8))})
    pq.write_table(alignment, tmp_path / "alignment.parquet")

    def export(output: Path, *args: Any, **kwargs: Any) -> None:
        """Substitute point inference while retaining final camera serialization."""
        assert kwargs.get("device_lock") is gate
        assert gate is None or not gate.locked()
        if failure == "export":
            raise OSError("Output storage is full")
        pq.write_table(alignment, output / "points.parquet")

    with (
        patch.dict(sys.modules, {"torch": MagicMock(Tensor=type("Tensor", (), {}))}),
        patch("dap.annotations.robot_camera_calibration.g1.run.G1Model"),
        patch("dap.annotations.robot_camera_calibration.g1.run.subprocess.run") as segment,
        patch("dap.annotations.robot_camera_calibration.g1.run.cv2.imread",
              return_value=np.ones((8, 8), np.uint8)),
        patch("dap.annotations.robot_camera_calibration.fit.evaluate", return_value=[]) as evaluate,
        patch("dap.annotations.robot_camera_calibration.fit.quality_gate", return_value=True),
        patch("dap.annotations.robot_camera_calibration.fit.automatic_initialization",
              return_value=(np.eye(4), {})) as search,
        patch("dap.annotations.robot_camera_calibration.fit.refine_stage",
              return_value=np.eye(4)) as refine,
        patch("dap.annotations.robot_camera_calibration.g1.render.export", side_effect=export),
    ):
        if failure == "segmentation":
            def fail_segment(*args: Any, **kwargs: Any) -> None:
                """Simulate the child traceback in its persisted subprocess log."""
                kwargs["stdout"].write("ValueError: SAM3 segmented too few frames: 8/14")
                raise subprocess.CalledProcessError(1, ["sam3"])

            segment.side_effect = fail_segment
        if failure == "refinement":
            refine.side_effect = RuntimeError("Optimizer failed")
        validity = np.zeros((7, 8, 8), bool) if failure == "foreground" else np.ones((7, 8, 8), bool)
        error = ValueError("Finger workspace crosses camera plane") if failure == "camera_plane" else None
        with patch("dap.annotations.robot_camera_calibration.g1.run.finger_validity",
                   return_value=validity, side_effect=error):
            if failure == "export":
                with pytest.raises(OSError, match="storage is full"):
                    fit_prepared(tmp_path, **options)
                assert json.loads((tmp_path / "status.json").read_text())["status"] != "complete"
                return
            if failure and is_enforced:
                with pytest.raises((ValueError, RuntimeError, subprocess.CalledProcessError)):
                    fit_prepared(tmp_path, **options)
                assert not (tmp_path / "final_extrinsics.json").exists()
                assert not (tmp_path / "points.parquet").exists()
                return
            fit_prepared(tmp_path, **options)

    status = json.loads((tmp_path / "status.json").read_text())
    if failure:
        reasons = {"segmentation": "sam_segmentation_failed", "camera_plane": "finger_workspace_camera_plane",
                   "foreground": "insufficient_arm_foreground", "refinement": "calibration_fit_failed",
                   "no_usable_frames": "insufficient_usable_source_frames"}
        quality = json.loads((tmp_path / "quality.json").read_text())
        assert quality["passed"] is False
        assert quality["failure_reason"] == reasons[failure]
        assert quality["fallback"] == "source_camera_prior"
        assert quality["error_type"]
        assert quality["error"]
        if failure == "segmentation":
            assert "SAM3 segmented too few frames: 8/14" in quality["error"]
        if failure == "no_usable_frames":
            segment.assert_not_called()
            assert "0/14" in quality["error"]
        assert status["status"] == "complete"
        assert status["calibrated"] is False
        pose = json.loads((tmp_path / "final_extrinsics.json").read_text())
        np.testing.assert_array_equal(pose["camera_T_head"], prior)
        assert pose["quality"] == quality
        points = pq.ParquetFile(tmp_path / "points.parquet").read()
        assert len(points) == 8
        expected_camera = np.linalg.inv(base_source)[None] @ base_head @ np.linalg.inv(prior)
        np.testing.assert_allclose(np.array(points["source_reference_T_camera"].to_pylist()).reshape(8, 4, 4),
                                   expected_camera)
        return

    np.testing.assert_array_equal(evaluate.call_args_list[0].args[2], vertices[[0, 1, 3, 4, 5, 6, 7]])
    np.testing.assert_array_equal(search.call_args.args[0], vertices[[0, 3, 5, 7]])
    for call in refine.call_args_list:
        np.testing.assert_array_equal(call.args[0], vertices[[0, 3, 5, 7]])
    assert evaluate.call_args_list[0].args[1]["held_out_frames"] == [1, 4, 6]
    assert segment.call_args.kwargs["cwd"] == Path(__file__).resolve().parents[2]
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "complete"
    assert len(pq.ParquetFile(tmp_path / "points.parquet").read()) == 8
