"""Mono camera and RealSense distortion regressions; run with pytest."""

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from dap.annotations.robot_camera_calibration.dataset import load_calibration, validate_calibration
from dap.annotations.robot_camera_calibration.distortion import PixelDistortion
from dap.annotations.robot_camera_calibration.inference import run_episode
from tests.calibration.helpers import calibration_settings
@pytest.fixture
def mono_info() -> dict:
    """Use the actual 640x480 episode's recorded camera parameters."""
    return dict(
        width=640,
        height=480,
        episode_uuid="mono",
        calibration_topic="/top-camera-info",
        distortion_model="inverse_brown_conrady",
        D=[-0.0514234267, 0.0537696220, -0.0001857385, 0.0006659863, -0.0174925495],
        K=[436.264343, 0, 310.099731, 0, 435.130951, 241.934372, 0, 0, 1],
    )


def test_mono_export_uses_selected_topic(tmp_path: Path, mono_info: dict) -> None:
    """A valid mono JSON must not read or fall back to top-left intrinsics."""
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            dict(
                episode_uuid="mono",
                calibration_topics={
                    "/top-camera-info": dict(
                        calibration=mono_info, calibration_changed=False
                    )
                },
            )
        )
    )
    result = load_calibration(mono_info, path)
    assert set(result["calibration_topics"]) == {"/top-camera-info"}
    assert result["source"] == str(path)
    mono_info["calibration_topic"] = "/top-left-camera-info"
    with pytest.raises(ValueError, match="missing the selected topic"):
        load_calibration(mono_info, path)
    mono_info["calibration_topic"] = "/top-camera-info"
    mono_info["episode_uuid"] = "another"
    with pytest.raises(ValueError, match="different episode"):
        load_calibration(mono_info, path)


def test_inverse_brown_roundtrip(mono_info: dict) -> None:
    """Grid coordinates must survive projection/deprojection at subpixel precision."""
    intrinsic = validate_calibration(mono_info, mono_info)
    distortion = PixelDistortion(mono_info, intrinsic)
    vertical, horizontal = np.mgrid[0:480:24, 0:640:32]
    pixels = np.stack((horizontal, vertical), axis=-1).astype(float)
    np.testing.assert_allclose(
        distortion.to_ideal(distortion.to_raw(pixels)), pixels, atol=1e-5
    )
    assert np.max(np.abs(distortion.to_raw(pixels) - pixels)) > 3
    np.testing.assert_allclose(
        distortion.to_raw(intrinsic[:2, 2][None]), intrinsic[:2, 2][None]
    )


def test_radial_projection_matches_closed_form(mono_info: dict) -> None:
    """With tangential terms zero, the SDK mapping is the radial polynomial."""
    mono_info["D"] = [-0.05, 0.02, 0, 0, -0.01]
    intrinsic = np.asarray(mono_info["K"]).reshape(3, 3)
    distortion = PixelDistortion(mono_info, intrinsic)
    normalized = np.array([[0.3, -0.2]])
    focal = np.diag(intrinsic)[:2]
    pixels = normalized * focal + intrinsic[:2, 2]
    radius2 = 0.13
    factor = 1 - 0.05 * radius2 + 0.02 * radius2**2 - 0.01 * radius2**3
    expected = normalized * factor * focal + intrinsic[:2, 2]
    np.testing.assert_allclose(distortion.to_raw(pixels), expected, atol=1e-10)


def test_image_and_point_spaces_agree(mono_info: dict) -> None:
    """The restored rasterized marker must land at the same raw pixel as its point."""
    intrinsic = np.asarray(mono_info["K"]).reshape(3, 3)
    distortion = PixelDistortion(mono_info, intrinsic)
    point = np.array([[80.0, 80.0]])
    ideal = np.zeros((480, 640), np.uint8)
    cv2.circle(ideal, (80, 80), 5, 1, -1)
    restored = distortion.restore_mask(ideal)
    rows, columns = np.nonzero(restored)
    np.testing.assert_allclose(
        [columns.mean(), rows.mean()], distortion.to_raw(point)[0], atol=0.5
    )
    rectified = distortion.rectify(restored.astype(np.uint8))
    rows, columns = np.nonzero(rectified)
    np.testing.assert_allclose([columns.mean(), rows.mean()], point[0], atol=0.5)


def test_brown_model_roundtrip_and_keeps_invalid_points(mono_info: dict) -> None:
    """The five-coefficient Brown model inverts its own projection and preserves NaNs."""
    mono_info.update(distortion_model="plumb_bob", D=[-0.3, 0.1, 0.0005, -0.0004, -0.02])
    intrinsic = np.asarray(mono_info["K"]).reshape(3, 3)
    distortion = PixelDistortion(mono_info, intrinsic)
    vertical, horizontal = np.mgrid[0:480:24, 0:640:32]
    pixels = np.stack((horizontal, vertical), axis=-1).astype(float)
    raw = distortion.to_raw(pixels)
    assert np.max(np.abs(raw - pixels)) > 3
    np.testing.assert_allclose(distortion.to_ideal(raw), pixels, atol=1e-4)
    assert np.isnan(distortion.to_raw(np.array([[np.nan, 1.0]])))[0, 0]


def test_zero_distortion_preserves_old_results(mono_info: dict) -> None:
    """Zero-D stereo behavior is exactly unchanged and allocates no warp grids."""
    mono_info["D"] = [0] * 5
    distortion = PixelDistortion(mono_info, np.asarray(mono_info["K"]).reshape(3, 3))
    image = np.zeros((480, 640), np.uint8)
    assert distortion.rectify(image) is image
    assert distortion.restore_mask(image) is image
    assert distortion.rectify_map is None


def test_unknown_distortion_fails(mono_info: dict) -> None:
    """Do not silently interpret a different nonzero distortion model."""
    mono_info["distortion_model"] = "fisheye"
    with pytest.raises(ValueError, match="distortion"):
        validate_calibration(mono_info, mono_info)
    with pytest.raises(ValueError, match="distortion"):
        PixelDistortion(mono_info, np.asarray(mono_info["K"]).reshape(3, 3))


def test_interpreter_symlink_preserves_virtual_environment(tmp_path: Path) -> None:
    """The configured venv interpreter path must not resolve into its base Python."""
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to("/usr/bin/python3")
    output = tmp_path / "output"
    with patch("dap.annotations.robot_camera_calibration.inference.prepare",
               side_effect=ValueError("stop before GPU")):
        args = calibration_settings(output)
        args.sam3_python = interpreter
        with pytest.raises(ValueError, match="stop before GPU"):
            run_episode(args)
    config = json.loads((output / "config.json").read_text())
    assert config["sam3_python"] == str(interpreter)
