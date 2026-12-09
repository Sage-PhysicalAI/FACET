"""CPU regressions. Run: python -m pytest tests/test_robot_camera_calibration.py."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

from dap.annotations.robot_camera_calibration.dataset import (
    load_calibration,
    metadata_row,
    sample_frames,
    select_episode,
    validate_calibration,
)
from dap.annotations.robot_camera_calibration.fit import mask_iou, quality_gate, validity_masks
from dap.annotations.robot_camera_calibration.projection import camera_extrinsic, pose_candidate, project_points
from dap.annotations.robot_camera_calibration.yam_model import YamModel
from dap.annotations.robot_camera_calibration.render import POINT_TYPE, point_record
from dap.annotations.robot_camera_calibration.inference import calibrate, run_episode
from tests.calibration.helpers import calibration_settings
from dap.annotations.robot_camera_calibration.segment import union_instances


@pytest.fixture
def calibration() -> dict:
    """Provide an episode-sized pinhole calibration."""
    return dict(width=100, height=80, K=[50, 0, 51, 0, 55, 39, 0, 0, 1], D=[0] * 5)


def test_camera_axes_and_inverse() -> None:
    """A point in front of a MuJoCo camera must have positive OpenCV depth."""
    world_camera = np.eye(4)
    world_camera[:3, 3] = [0.1, 0.2, 1.7]
    extrinsic = camera_extrinsic(world_camera)
    point = world_camera @ np.array([0, 0, -1, 1])
    np.testing.assert_allclose(extrinsic @ point, [0, 0, 1, 1])
    np.testing.assert_allclose(np.linalg.inv(extrinsic)[:3, 3], world_camera[:3, 3])


def test_pose_offset_is_world_camera_center() -> None:
    """Camera-center offsets are not world-to-camera translation offsets."""
    prior = np.eye(4)
    prior[:3, :3] = Rotation.from_euler("x", 40, degrees=True).as_matrix()
    candidate = pose_candidate(prior, np.array([0.1, 0.2, 0.3, 0, 0, 0]))
    np.testing.assert_allclose(np.linalg.inv(candidate)[:3, 3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(candidate[:3, :3], prior[:3, :3])


def test_projection_and_behind_camera(calibration: dict) -> None:
    """Project the principal axis and reject points behind or on the camera."""
    intrinsic = np.asarray(calibration["K"]).reshape(3, 3)
    pixels, camera = project_points(
        np.array([[0, 0, 1], [0, 0, -1], [0, 0, 0]]), np.eye(4), intrinsic
    )
    np.testing.assert_allclose(pixels[0], [51, 39])
    assert np.isnan(pixels[1:]).all()
    assert point_record(pixels[0], camera[0], 100, 80)["in_frame"]
    assert point_record(pixels[1], camera[1], 100, 80)["uv_px"] == [None, None]
    assert not point_record(np.array([100, 30]), np.array([1, 0, 1]), 100, 80)[
        "in_frame"
    ]


def test_episode_selection_ignores_global_offset() -> None:
    """Nonzero episodes in shared shards preserve original alignment values."""
    table = pa.table(
        dict(
            episode_index=[4, 5, 5],
            frame_index=[0, 1, 0],
            index=[100, 102, 101],
            timestamp=[0.0, 0.03, 0.0],
            task_index=[1, 2, 2],
        )
    )
    selected = select_episode(table, 5, 2)
    assert selected["index"].to_pylist() == [101, 102]
    assert selected["task_index"].to_pylist() == [2, 2]
    with pytest.raises(ValueError, match="Missing"):
        select_episode(table, 5, 3)


def test_duplicate_frames_rejected() -> None:
    """A repeated row must not silently misalign video and joints."""
    table = pa.table(dict(episode_index=[0, 0], frame_index=[0, 0]))
    with pytest.raises(ValueError):
        select_episode(table, 0, 2)


def test_metadata_does_not_infer_schema_partition(tmp_path: Path) -> None:
    """Read native Parquet fields even beneath schema= directory names."""
    folder = tmp_path / "schema=4cam" / "meta" / "chunk-000"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.table(dict(episode_index=[7], length=[3])), folder / "file-000.parquet"
    )
    assert metadata_row(folder.parent, 7) == dict(episode_index=7, length=3)
    with pytest.raises(ValueError, match="Expected one"):
        metadata_row(folder.parent, 8)


def test_calibration_validation(calibration: dict) -> None:
    """Validate true K and reject resolution/distortion mismatches."""
    info = dict(width=100, height=80)
    assert validate_calibration(calibration, info)[0, 2] == 51
    with pytest.raises(ValueError, match="dimensions"):
        validate_calibration(calibration, dict(width=200, height=80))
    calibration["D"][0] = 0.1
    with pytest.raises(ValueError, match="distortion"):
        validate_calibration(calibration, info)


def test_exported_intrinsics_must_match_episode(
    tmp_path: Path, calibration: dict
) -> None:
    """Never silently reuse another episode's intrinsic matrix."""
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            dict(
                episode_uuid="correct",
                calibration_topics={
                    "/top-left-camera-info": dict(
                        calibration=calibration, calibration_changed=False
                    )
                },
            )
        )
    )
    info = dict(width=100, height=80, episode_uuid="correct", calibration_topic="/top-left-camera-info")
    result = load_calibration(info, path)
    assert result["episode_uuid"] == "correct"
    info["episode_uuid"] = "wrong"
    with pytest.raises(ValueError, match="different episode"):
        load_calibration(info, path)


def test_sampling_disjoint_and_reproducible() -> None:
    """Sample unique temporal bins and keep train and held-out sets disjoint."""
    states = dict(left_joint=np.zeros((100, 6)), right_joint=np.zeros((100, 6)))
    frames = sample_frames(states, 10)
    assert len(set(frames)) == 10
    assert not set(frames[::2]) & set(frames[1::2])
    assert sample_frames(states, 10) == frames
    with pytest.raises(ValueError):
        sample_frames(states, 5)
    with pytest.raises(ValueError):
        sample_frames(states, 102)


def test_native_mask_union_and_empty_failure() -> None:
    """Keep independent instances intact; empty/full-frame masks fail QA."""
    masks = np.zeros((2, 100, 100), dtype=bool)
    masks[0, 10:40, 10:40] = True
    masks[1, 60:90, 60:90] = True
    union = union_instances(masks)
    assert union.sum() == 1800
    assert masks.shape[0] == 2
    with pytest.raises(ValueError, match="no robot"):
        union_instances(np.zeros((0, 100, 100)))
    with pytest.raises(ValueError, match="coverage"):
        union_instances(np.ones((1, 100, 100)))


def test_iou_and_quality_gate() -> None:
    """Good training metrics cannot rescue failed held-out agreement."""
    mask = np.eye(10, dtype=bool)
    assert mask_iou(mask, mask) == 1
    assert mask_iou(np.zeros_like(mask), np.zeros_like(mask)) == 0
    rows = [
        dict(split="train", iou=1, valid_iou=1),
        dict(split="held_out", iou=0.7, valid_iou=0.9),
    ]
    assert quality_gate(rows, 0.65, 0.8)
    rows[1]["iou"] = 0.1
    assert not quality_gate(rows, 0.65, 0.8)
    assert not quality_gate(rows[:1], 0.65, 0.8)


def test_validity_is_fixed_and_requires_front_geometry() -> None:
    """Do not construct meaningful exclusions from behind-camera distal geometry."""
    masks = np.zeros((1, 100, 100), dtype=bool)
    masks[:, 20:80, 20:80] = True
    points = np.array([[0, 0, 1], [0.1, 0, 1], [0, 0.1, 1]] * 2)
    args = (
        masks,
        points[None],
        np.ones(6, bool),
        np.repeat([0, 1], 3),
        np.diag([50, 50, 1]),
        np.eye(4),
    )
    valid = validity_masks(*args)
    np.testing.assert_array_equal(valid, validity_masks(*args))
    points[:, 2] = -1
    with pytest.raises(ValueError, match="behind"):
        validity_masks(*args)




def test_xml_model_fk_and_optical_pose() -> None:
    """Check actual official YAM resources when installed in the project."""
    # Opt in with the directory of the official YAM scene and meshes.
    root = Path(os.environ["DAP_YAM_ASSETS"]) if os.environ.get("DAP_YAM_ASSETS") else None
    if root is None or not root.exists():
        pytest.skip("Set DAP_YAM_ASSETS to the YAM scene and mesh directory")
    model = YamModel(root / "yam_put_bottles_scene.xml", root / "i2rt_yam/assets")
    np.testing.assert_allclose(
        np.linalg.inv(model.prior)[:3, 3], [0.08600512, 0, 1.70432053], atol=1e-7
    )
    states = dict(
        left_joint=np.zeros((1, 6)),
        right_joint=np.zeros((1, 6)),
        left_gripper=np.array([0.5]),
        right_gripper=np.array([0.5]),
    )
    model.set_state(states, 0)
    assert model.endpoints().shape == (2, 3)
    assert model.vertices().shape[1] == 3
    np.testing.assert_allclose(
        model.world_bases[0][:3, 3] - model.world_bases[1][:3, 3], [0, 0.62, 0]
    )


@pytest.mark.parametrize("is_good", [True, False])
@pytest.mark.parametrize("enforce_quality", [True, False])
def test_calibrate_publication_requires_quality(
    tmp_path: Path, is_good: bool, enforce_quality: bool
) -> None:
    """Quality failures block only strict mode; report-only keeps the failed metrics."""
    args = calibration_settings(tmp_path)
    args.enforce_quality = enforce_quality
    model = SimpleNamespace(
        prior=np.eye(4),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        distal=np.ones(3, bool),
        vertex_arm=np.zeros(3, int),
        world_bases=[np.eye(4), np.eye(4)],
    )
    info = dict(
        sample_frames=[0, 1, 2, 3, 4, 5], width=8, height=8, episode_uuid="test"
    )
    rows = [
        dict(
            split="held_out",
            iou=0.9 if is_good else 0.1,
            valid_iou=0.95,
            boundary_distance_px=1.0,
        )
    ]
    with (
        patch.dict(sys.modules, {"torch": MagicMock(Tensor=type("Tensor", (), {}))}),
        patch(
            "dap.annotations.robot_camera_calibration.fit.automatic_initialization",
            return_value=(np.eye(4), {}),
        ),
        patch(
            "dap.annotations.robot_camera_calibration.fit.validity_masks",
            return_value=np.ones((6, 8, 8), bool),
        ),
        patch("dap.annotations.robot_camera_calibration.fit.refine_stage", return_value=np.eye(4)),
        patch("dap.annotations.robot_camera_calibration.fit.evaluate", return_value=rows),
        patch(
            "dap.annotations.robot_camera_calibration.inference.cv2.imread",
            return_value=np.ones((8, 8), np.uint8),
        ),
    ):
        if is_good or not enforce_quality:
            calibrate(args, info, model, np.eye(3), np.zeros((6, 3, 3), np.float32))
        else:
            with pytest.raises(ValueError, match="QA failed"):
                calibrate(args, info, model, np.eye(3), np.zeros((6, 3, 3), np.float32))
    assert (tmp_path / "candidate_extrinsics.json").exists()
    assert (tmp_path / "final_extrinsics.json").exists() == (
        is_good or not enforce_quality
    )
    assert json.loads((tmp_path / "quality.json").read_text())["passed"] == is_good


def test_main_records_failure_without_success(tmp_path: Path) -> None:
    """A preparation failure must leave a failed status, never complete."""
    output = tmp_path / "output"
    with (
        patch("sys.argv", ["run", "--dataset", "/example", "--output", str(output)]),
        patch(
            "dap.annotations.robot_camera_calibration.inference.prepare",
            side_effect=ValueError("invalid calibration"),
        ),
    ):
        with pytest.raises(ValueError, match="invalid calibration"):
            run_episode(calibration_settings(output))
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert not (output / "final_extrinsics.json").exists()


def test_points_arrow_null_and_alignment_roundtrip(tmp_path: Path) -> None:
    """Store native point structs with null UV for invalid projection."""
    record = point_record(np.array([np.nan, np.nan]), np.array([0, 0, -1]), 100, 80)
    table = pa.table(
        dict(frame_index=[0], left_gripper=pa.array([record], type=POINT_TYPE))
    )
    path = tmp_path / "points.parquet"
    pq.write_table(table, path)
    restored = pq.ParquetFile(path).read()
    assert restored["left_gripper"].to_pylist()[0]["uv_px"] == [None, None]


def test_cli_resolves_relative_output_before_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing SAM3 subprocess cwd must not redirect relative input/output paths."""
    monkeypatch.chdir(tmp_path)
    with (
        patch("sys.argv", ["run", "--dataset", "dataset", "--output", "output"]),
        patch(
            "dap.annotations.robot_camera_calibration.inference.prepare",
            side_effect=ValueError("stop before GPU"),
        ),
    ):
        with pytest.raises(ValueError, match="stop before GPU"):
            run_episode(calibration_settings(Path("output"), dataset=Path("dataset")))
    config = json.loads((tmp_path / "output/config.json").read_text())
    assert config["output"] == str(tmp_path / "output")
    assert config["dataset"] == str(tmp_path / "dataset")


def test_sam_subprocess_isolates_parent_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibration's SAM interpreter must not load its parent's native libraries."""
    monkeypatch.setenv('LD_LIBRARY_PATH', '/parent/torch/lib')
    monkeypatch.setenv('PYTHONHOME', '/parent/python')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-assigned')
    # run_episode updates PATH for compilation; contain that change in this test.
    monkeypatch.setenv('PATH', os.environ.get('PATH', ''))
    with (
        patch('dap.annotations.robot_camera_calibration.inference.prepare', return_value=(None,) * 6),
        patch('dap.annotations.robot_camera_calibration.inference.subprocess.run',
              side_effect=RuntimeError('stop before inference')) as launch,
    ):
        with pytest.raises(RuntimeError, match='stop before inference'):
            run_episode(calibration_settings(tmp_path / 'output'))
    env = launch.call_args.kwargs['env']
    assert 'LD_LIBRARY_PATH' not in env
    assert 'PYTHONHOME' not in env
    assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-assigned'
    assert env['PYTHONNOUSERSITE'] == '1'
