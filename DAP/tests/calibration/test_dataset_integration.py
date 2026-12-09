"""Dataset-specific calibration input transformations and initialization policies."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from dap.annotations.robot_camera_calibration.g1.dataset import read_source_calibration
from dap.annotations.robot_camera_calibration.distortion import PixelDistortion
from dap.annotations.robot_camera_calibration.dataset import segmented_positions
from dap.annotations.robot_camera_calibration.fit import auto_init_status, multi_restart_search
from dap.annotations.robot_camera_calibration.segment import require_segmented_frames


def test_segmented_frames_match_dev_ly_surviving_split(tmp_path: Path) -> None:
    """Match the original algorithm's alternating split after rejected SAM frames."""
    info = {"sample_frames": list(range(8)), "train_frames": [0, 2, 4, 6], "held_out_frames": [1, 3, 5, 7]}
    (tmp_path / "segmentation.json").write_text(json.dumps({"segmented_frames": [0, 1, 3, 4, 5, 6, 7]}))
    assert segmented_positions(info, tmp_path) == [0, 1, 3, 4, 5, 6, 7]
    assert info["train_frames"] == [0, 3, 5, 7]
    assert info["held_out_frames"] == [1, 4, 6]
    with pytest.raises(ValueError, match="split"):
        require_segmented_frames([0, 2, 4, 6, 7], list(range(8)), [])
    with pytest.raises(ValueError, match="too few"):
        require_segmented_frames([0, 1, 2, 3], list(range(8)), [])


def test_search_restarts_and_review_band() -> None:
    """Different seeds improve initialization and stop when the objective is good."""
    results = [OptimizeResult(fun=value) for value in (.9, .7, .4)]
    with patch("dap.annotations.robot_camera_calibration.fit.differential_evolution", side_effect=results) as search:
        best, count = multi_restart_search(lambda delta: float(np.sum(delta)), [(-1., 1.)] * 6, 5, 2)
    assert best.fun == .4 and count == 3
    assert [call.kwargs["seed"] for call in search.call_args_list] == [5, 6, 7]
    assert [auto_init_status(value, .85) for value in (.65, .7, .9)] == ["pass", "review", "below_threshold"]


def test_agibot_intrinsics_source_extrinsics_and_brown_pixels(tmp_path: Path) -> None:
    """Source camera-to-reference transforms and ordinary Brown pixels retain their semantics."""
    (tmp_path / "rs_camera_info.json").write_text(json.dumps({"head": {"name": "head", "width": 100, "height": 80}}))
    (tmp_path / "head_intrinsic_params.json").write_text(json.dumps({"intrinsic": {
        "distortion_model": "plumb bob", "fx": 50., "fy": 55., "ppx": 50., "ppy": 40.,
        "k1": .1, "k2": 0., "p1": 0., "p2": 0., "k3": 0.}}))
    extrinsic = {"extrinsic": {"rotation_matrix": np.eye(3).tolist(), "translation_vector": [1., 0., 0.]}}
    (tmp_path / "head_extrinsic_params_aligned.json").write_text(json.dumps([extrinsic, extrinsic]))
    intrinsic, distortion, poses = read_source_calibration(tmp_path, 2, (100, 80))
    assert poses[:, 0, 3].tolist() == [1., 1.]
    mapper = PixelDistortion({"D": distortion.tolist(), "width": 100, "height": 80, "distortion_model": "plumb_bob"}, intrinsic)
    pixels = np.array([[70., 50.]])
    raw = mapper.to_raw(pixels)
    assert not np.allclose(raw, pixels)
    assert np.allclose(mapper.to_ideal(raw), pixels, atol=1e-5)
    with pytest.raises(ValueError, match="count"):
        read_source_calibration(tmp_path, 1, (100, 80))


def test_agibot_seventh_arm_joint_and_moving_head(tmp_path: Path) -> None:
    """G1 retains the seventh joint and expresses arm meshes in the moving head frame."""
    from dap.annotations.robot_camera_calibration.g1.geometry import G1Model

    urdf = tmp_path / "g1.urdf"
    joints = []
    for name, child, axis in (("idx11_head_joint1", "head_link2", "0 0 1"),
                              ("idx27_arm_l_joint7", "arm_l_end_link", "0 0 1"),
                              ("idx67_arm_r_joint7", "arm_r_end_link", "0 0 1")):
        joints.append(f'<joint name="{name}" type="revolute"><parent link="base_link"/>'
                      f'<child link="{child}"/><origin xyz="0 0 0"/><axis xyz="{axis}"/></joint>')
    urdf.write_text('<robot name="g1">' + ''.join(joints) + '</robot>')
    mesh = tmp_path / "mesh.npz"
    np.savez(mesh, links=np.array(["arm_l_end_link"]), arm_l_end_link_vertices=np.array([[1., 0., 0.]]),
             arm_l_end_link_faces=np.array([[0, 0, 0]]))
    model = G1Model(urdf, mesh)
    states = {"left_joint": np.zeros((2, 7)), "right_joint": np.zeros((2, 7)),
              "head": np.zeros((2, 2)), "waist": np.zeros((2, 2))}
    states["left_joint"][:, 6] = np.pi / 2
    states["head"][1, 0] = np.pi / 2
    model.set_state(states, 0)
    assert np.allclose(model.vertices(), [[0., 1., 0.]])
    model.set_state(states, 1)
    assert np.allclose(model.vertices(), [[1., 0., 0.]])
    states["end"] = np.tile([0., 0., -.3, 0., 0., -.3], (2, 1))
    assert np.allclose(model.calibrate_base(states), [0., 0., -.3])
    assert np.allclose(model.poses["head_link2"][:3, 3], [0., 0., -.3])
    assert np.allclose(model.vertices(), [[0., 1., 0.]])
    # Recalibration must measure from the original URDF, not accumulate shifts.
    assert np.allclose(model.calibrate_base(states), [0., 0., -.3])
    with pytest.raises(ValueError, match="source flange"):
        model.calibrate_base({**states, "end": np.empty((0, 6))})
    urdf.write_text('<robot name="invalid"/>')
    with pytest.raises(ValueError, match="missing"):
        G1Model(urdf)


@pytest.mark.parametrize("parameters_format", ["directory", "tar"])
def test_source_id_drives_parameter_path(tmp_path: Path, parameters_format: str) -> None:
    """Converted episode indices never select another episode's source calibration."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dap.annotations.robot_camera_calibration.g1.episode import run_episode
    from dap.registry import definition

    source = tmp_path / "data.parquet"
    pq.write_table(pa.table({"episode_index": [0, 0, 1], "source.episode_id": [648642, 648642, 777]}), source)
    spec = definition("robot_camera_calibration")
    params = {**spec.defaults, **{key: "fixture" for key in spec.required}, "robot": "g1_urdf",
              "intrinsics": "episode_parameters", "parameters_root": str(tmp_path / "original"),
              "parameters_format": parameters_format}
    work = {"local_source": str(tmp_path), "dataset_key": "task_327/schema=gripper", "camera": "observation.images.head",
            "episodes": [{"episode_index": 0, "data_spans": [{"path": "data.parquet"}]}]}
    with patch("dap.annotations.robot_camera_calibration.g1.run.prepare") as prepare, \
            patch("dap.annotations.robot_camera_calibration.g1.run.fit_prepared") as fit:
        run_episode(work, params, tmp_path / "output")
    args = prepare.call_args.args[0]
    assert args.source_parameters == tmp_path / "original/task_327/source_parameters/episode_648642/parameters/camera"
    assert args.episode == 0
    assert args.parameters_archive_root == (tmp_path / "original" if parameters_format == "tar" else None)
    fit.assert_called_once_with(tmp_path / "output")
    pq.write_table(pa.table({"episode_index": [0, 0], "source.episode_id": [1, 2]}), source)
    with pytest.raises(ValueError, match="source episode ID"):
        run_episode(work, params, tmp_path / "output")
