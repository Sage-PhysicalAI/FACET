"""Regression coverage for the eight-coefficient rational camera model."""

import cv2
import numpy as np
import pytest

from dap.annotations.robot_camera_calibration.dataset import validate_calibration
from dap.annotations.robot_camera_calibration.distortion import PixelDistortion


def test_rational_pixels_match_opencv_and_round_trip() -> None:
    """Nonzero rational distortion uses its denominator and ideal tangential terms."""
    intrinsic = np.array([[100., 0., 40.], [0., 110., 30.], [0., 0., 1.]])
    coefficients = [.08, -.01, .002, -.003, .001, .02, -.002, .0001]
    calibration = {"K": intrinsic.reshape(-1).tolist(), "D": coefficients,
                   "distortion_model": "rational_polynomial", "width": 80, "height": 60}
    np.testing.assert_array_equal(validate_calibration(calibration, calibration), intrinsic)
    mapper = PixelDistortion(calibration, intrinsic)
    points = np.array([[-.3, .2, 1.], [.1, -.2, 1.], [.25, .15, 1.]])
    pixels = points[:, :2] * np.array([100., 110.]) + np.array([40., 30.])
    expected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), intrinsic, np.asarray(coefficients))
    np.testing.assert_allclose(mapper.to_raw(pixels), expected[:, 0], atol=1e-10)
    np.testing.assert_allclose(mapper.to_ideal(mapper.to_raw(pixels)), pixels, atol=1e-8)
    with pytest.raises(ValueError, match="distortion"):
        validate_calibration({**calibration, "D": coefficients[:5]}, calibration)
