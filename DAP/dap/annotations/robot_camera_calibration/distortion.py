"""Image-space mapping for calibration and original-video overlays.

plumb_bob is OpenCV's five-coefficient Brown model.

inverse_brown_conrady projection follows librealsense v2.56.5 src/rs.cpp
rs2_project_point_to_pixel and its inverse-Brown deprojection iteration, not
cv2's ordinary Brown model.
Source: https://github.com/realsenseai/librealsense/blob/v2.56.5/src/rs.cpp

rational_polynomial follows the OpenCV rational model (CALIB_RATIONAL_MODEL)
used by ROS sensor_msgs/CameraInfo: a polynomial-fraction radial term with
tangential offsets evaluated at the ideal normalized coordinates.
"""

from typing import Any

import cv2
import numpy as np

SUPPORTED_DISTORTION = {
    "plumb_bob": (5,),
    "inverse_brown_conrady": (5,),
    "rational_polynomial": (8,),
}


class PixelDistortion:
    """Keep K and image dimensions unchanged while mapping distorted pixels."""

    INVERSION_STEPS = {"plumb_bob": 30, "inverse_brown_conrady": 10, "rational_polynomial": 50}

    def __init__(self, info: dict[str, Any], intrinsic: np.ndarray) -> None:
        """Read the episode distortion, with identity mapping for old zero-D runs."""
        self.intrinsic = intrinsic
        self.coefficients = np.asarray(info.get("D", [0.0] * 5), dtype=float)
        self.has_distortion = bool(np.any(self.coefficients != 0))
        self.model = info.get("distortion_model") if self.has_distortion else "none"
        if self.has_distortion and (
            self.model not in SUPPORTED_DISTORTION
            or self.coefficients.shape != SUPPORTED_DISTORTION[self.model]
            or not np.isfinite(self.coefficients).all()
        ):
            raise ValueError("Unsupported or invalid nonzero distortion")
        self.rectify_map = None
        self.restore_map = None
        self.radius2_limit = float("inf")
        if self.model == "rational_polynomial":
            # The radial denominator has a pole; keep the inversion inside it.
            k4, k5, k6 = self.coefficients[5:]
            poles = [
                root.real
                for root in np.roots([k6, k5, k4, 1.0])
                if abs(root.imag) < 1e-9 and root.real > 0
            ]
            if poles:
                self.radius2_limit = min(poles) * 0.999
        if self.has_distortion:
            vertical, horizontal = np.indices(
                (info["height"], info["width"]), dtype=float
            )
            grid = np.stack((horizontal, vertical), axis=-1)
            self.rectify_map = self.to_raw(grid).astype(np.float32)
            self.restore_map = self.to_ideal(grid).astype(np.float32)

    def _distortion_terms(
        self, normalized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Radial factor and tangential offset for ideal normalized coordinates."""
        radius2 = (normalized**2).sum(axis=-1)
        horizontal, vertical = normalized[..., 0], normalized[..., 1]
        if self.model == "rational_polynomial":
            k1, k2, p1, p2, k3, k4, k5, k6 = self.coefficients
            numerator = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
            denominator = 1 + radius2 * (k4 + radius2 * (k5 + radius2 * k6))
            factor = numerator / denominator
        else:
            k1, k2, p1, p2, k3 = self.coefficients
            factor = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
            if self.model == "inverse_brown_conrady":
                # librealsense evaluates the tangential terms on the scaled point
                horizontal, vertical = horizontal * factor, vertical * factor
        tangent = np.stack(
            (
                2 * p1 * horizontal * vertical + p2 * (radius2 + 2 * horizontal**2),
                2 * p2 * horizontal * vertical + p1 * (radius2 + 2 * vertical**2),
            ),
            axis=-1,
        )
        return factor, tangent

    def to_raw(self, pixels: np.ndarray) -> np.ndarray:
        """Map ideal pinhole pixels into the original camera image."""
        if not self.has_distortion:
            return pixels.copy()
        focal = np.array([self.intrinsic[0, 0], self.intrinsic[1, 1]])
        center = self.intrinsic[:2, 2]
        normalized = (pixels - center) / focal
        if self.model == "plumb_bob":
            # OpenCV's Brown projection; points behind the camera stay non-finite.
            valid = np.isfinite(normalized).all(axis=-1)
            result = np.full_like(pixels, np.nan, dtype=float)
            if valid.any():
                points = np.column_stack((normalized[valid], np.ones(int(valid.sum()))))
                projected, _ = cv2.projectPoints(
                    points, np.zeros(3), np.zeros(3), self.intrinsic, self.coefficients
                )
                result[valid] = projected.reshape(-1, 2)
            return result
        factor, tangent = self._distortion_terms(normalized)
        return (normalized * factor[..., None] + tangent) * focal + center

    def to_ideal(self, pixels: np.ndarray) -> np.ndarray:
        """Invert the pixel mapping with the per-model fixed-point iteration."""
        if not self.has_distortion:
            return pixels.copy()
        focal = np.array([self.intrinsic[0, 0], self.intrinsic[1, 1]])
        center = self.intrinsic[:2, 2]
        original = (pixels - center) / focal
        estimate = original.copy()
        for _ in range(self.INVERSION_STEPS[self.model]):
            factor, tangent = self._distortion_terms(estimate)
            estimate = (original - tangent) / factor[..., None]
            radius2 = (estimate**2).sum(axis=-1)
            shrink = np.where(
                radius2 > self.radius2_limit,
                np.sqrt(self.radius2_limit / np.maximum(radius2, 1e-12)),
                1.0,
            )
            estimate = estimate * shrink[..., None]
        return estimate * focal + center

    def rectify(self, image: np.ndarray) -> np.ndarray:
        """Resample a raw image into the fitting pinhole frame, without cropping."""
        if not self.has_distortion:
            return image
        return cv2.remap(image, self.rectify_map, None, cv2.INTER_LINEAR)

    def restore_mask(self, mask: np.ndarray) -> np.ndarray:
        """Resample a rendered pinhole mask onto original video pixels."""
        if not self.has_distortion:
            return mask
        return (
            cv2.remap(mask.astype(np.float32), self.restore_map, None, cv2.INTER_LINEAR)
            > 0.5
        )
