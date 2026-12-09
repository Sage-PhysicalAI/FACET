from __future__ import annotations

import numpy as np
import pytest

from dfp.diagnostics.camera import CameraModel, load_camera, quat_to_matrix

# The verified ABC top camera: pose composed from the amazon-far/abc scene XML
# chain gate_collision -> top_bar_center -> top_camera_d405 -> top_camera_frame,
# with intrinsics measured on a real 224x224 frame whose 4:3 content occupies
# rows 28..194.
ABC_TOP = {
    "video_key": "observation.images.top",
    "world_pos": [0.08600512, 0.0, 1.70432053],
    "world_quat": [0.68301290, 0.18301197, -0.18301197, -0.68301290],
    "width": 224,
    "height": 224,
    "fx": 150.6380,
    "fy": 150.6380,
    "cx": 112.0,
    "cy": 111.5,
    "arm_bases": {
        "left": {"pos": [0.2525, 0.31, 0.76], "quat": [1.0, 0.0, 0.0, 0.0]},
        "right": {"pos": [0.2525, -0.31, 0.76], "quat": [1.0, 0.0, 0.0, 0.0]},
    },
}


def write_camera(tmp_path, **overrides):
    import yaml

    payload = {**ABC_TOP, **overrides}
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_abc_top_camera_projects_arm_bases_onto_their_mounts(tmp_path):
    camera = load_camera(write_camera(tmp_path), ["left", "right"])

    uv, visible = camera.project(
        np.array([[0.2525, 0.31, 0.76], [0.2525, -0.31, 0.76]])
    )

    # Measured against a real top frame: both land on the arm base mounts.
    assert visible.tolist() == [True, True]
    assert uv[0] == pytest.approx([60.1743, 166.3299], abs=1e-3)
    assert uv[1] == pytest.approx([163.8257, 166.3299], abs=1e-3)


def test_point_on_the_optical_axis_hits_the_principal_point(tmp_path):
    camera = load_camera(write_camera(tmp_path), ["left", "right"])
    forward = camera.world_rot @ np.array([0.0, 0.0, -1.0])

    uv, visible = camera.project((camera.world_pos + 1.5 * forward)[None, :])

    assert visible.tolist() == [True]
    assert uv[0] == pytest.approx([112.0, 111.5], abs=1e-4)


def test_offset_toward_camera_up_lands_above_the_centre(tmp_path):
    """Pins the OpenGL-to-OpenCV Y flip on its own.

    MuJoCo cameras have +Y up; image rows grow downward. Dropping the flip
    would mirror every triad vertically and still look plausible.
    """
    camera = load_camera(write_camera(tmp_path), ["left", "right"])
    forward = camera.world_rot @ np.array([0.0, 0.0, -1.0])
    up = camera.world_rot @ np.array([0.0, 1.0, 0.0])

    uv, _ = camera.project((camera.world_pos + 1.5 * forward + 0.2 * up)[None, :])

    assert uv[0][1] == pytest.approx(91.4149, abs=1e-3)
    assert uv[0][1] < camera.cy


def test_point_behind_the_camera_is_invisible(tmp_path):
    camera = load_camera(write_camera(tmp_path), ["left", "right"])
    forward = camera.world_rot @ np.array([0.0, 0.0, -1.0])

    _, visible = camera.project((camera.world_pos - 1.0 * forward)[None, :])

    assert visible.tolist() == [False]


def test_arm_bases_become_world_transforms(tmp_path):
    camera = load_camera(write_camera(tmp_path), ["left", "right"])

    assert set(camera.arm_bases) == {"left", "right"}
    assert camera.arm_bases["left"].shape == (4, 4)
    assert camera.arm_bases["left"][:3, 3] == pytest.approx([0.2525, 0.31, 0.76])
    assert camera.arm_bases["left"][:3, :3] == pytest.approx(np.eye(3))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"fx": 0.0}, "fx must be a finite number > 0"),
        ({"fy": float("nan")}, "fy must be a finite number > 0"),
        ({"width": 0}, "width must be a positive integer"),
        ({"height": -4}, "height must be a positive integer"),
        ({"cx": float("inf")}, "cx must be finite"),
        ({"world_quat": [1.0, 1.0, 0.0, 0.0]}, "must be unit norm"),
        # A plain YAML integer outside float range must raise ValueError, not
        # OverflowError: math.isfinite cannot convert such an int to float.
        ({"fx": 10**400}, "fx must be a finite number > 0"),
        ({"cx": 10**400}, "cx must be finite"),
    ],
)
def test_invalid_camera_config_is_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        load_camera(write_camera(tmp_path, **overrides), ["left", "right"])


def test_interpolation_is_rejected_rather_than_evaluated(tmp_path):
    """A camera config is held to the same rule every pipeline YAML is.

    Resolving ${...} here would let an environment variable decide what the
    config means while the camera file's sha256 -- which is what the diagnostic
    manifest records -- stayed the same.
    """
    path = write_camera(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "video_key: observation.images.top", "video_key: ${oc.env:DFP_VIDEO_KEY}"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="interpolation is forbidden"):
        load_camera(path, ["left", "right"])


def test_a_misspelled_key_is_named_instead_of_reported_as_missing(tmp_path):
    """Before the schema, this surfaced as "cy must be finite, got None".

    That names the field the operator did write correctly and says nothing
    about the one they got wrong.
    """
    import yaml

    payload = {key: value for key, value in ABC_TOP.items() if key != "cy"}
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump({**payload, "ccy": 111.5}), encoding="utf-8")

    with pytest.raises(ValueError, match=r"unknown keys: \['ccy'\]"):
        load_camera(path, ["left", "right"])


def test_a_wrongly_typed_field_names_the_field_and_both_types(tmp_path):
    with pytest.raises(TypeError, match="width must be int, got str"):
        load_camera(write_camera(tmp_path, width="224"), ["left", "right"])


def test_an_unknown_key_inside_an_arm_base_is_rejected(tmp_path):
    path = write_camera(
        tmp_path,
        arm_bases={
            "left": {
                "pos": [0.0, 0.0, 0.0],
                "quat": [1.0, 0.0, 0.0, 0.0],
                "scale": 2.0,
            },
            "right": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]},
        },
    )

    with pytest.raises(ValueError, match=r"arm_bases\.left has unknown keys"):
        load_camera(path, ["left", "right"])


def test_arm_base_key_mismatch_reports_both_differences(tmp_path):
    path = write_camera(
        tmp_path,
        arm_bases={"left": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
    )

    with pytest.raises(ValueError, match="missing=\\['right'\\]"):
        load_camera(path, ["left", "right"])


def test_frame_size_mismatch_is_rejected(tmp_path):
    camera = load_camera(write_camera(tmp_path), ["left", "right"])

    with pytest.raises(
        ValueError, match="decoded frame is 320x240, camera declares 224x224"
    ):
        camera.require_frame_size(320, 240)


def test_pose_matrix_error_names_the_offending_arm(tmp_path):
    """A bad arm_bases quat must report which arm, not just a bare quaternion error.

    _pose_matrix builds a label for its own pos/mapping errors but previously
    passed the quaternion straight to quat_to_matrix, which knew nothing about
    which arm it came from -- so the operator saw only "quaternion must be
    unit norm, got norm 1.41" with no clue which config field to fix.
    """
    path = write_camera(
        tmp_path,
        arm_bases={
            "left": {"pos": [0.0, 0.0, 0.0], "quat": [2.0, 0.0, 0.0, 0.0]},
            "right": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]},
        },
    )

    with pytest.raises(ValueError, match=r"arm_bases\.left") as exc_info:
        load_camera(path, ["left", "right"])

    assert "must be unit norm" in str(exc_info.value)


def test_quat_to_matrix_rejects_a_non_unit_quaternion():
    with pytest.raises(ValueError, match="must be unit norm"):
        quat_to_matrix([2.0, 0.0, 0.0, 0.0])


def test_shipped_abc_camera_configs_load():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    for name, width in [
        ("abc_yam_top_224.yaml", 224),
        ("abc_yam_top_1920x1200.yaml", 1920),
    ]:
        camera = load_camera(repo / "configs" / "cameras" / name, ["left", "right"])
        assert camera.width == width
        assert camera.video_key == "observation.images.top"
