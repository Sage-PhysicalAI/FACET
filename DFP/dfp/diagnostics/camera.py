"""Pinhole camera model for the FK diagnostic video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..config.source import load_yaml, validate_layer
from ..security import reject_credential_keys
from ..utils.urdf_fk import transform
from ..utils.validation import is_finite_number, is_strict_int_at_least

# MuJoCo normalises quaternions itself; a config that drifts this far from unit
# norm is a typo, not a rounding artefact.
QUAT_TOLERANCE = 1.0e-6

# Points at or behind the pinhole have no image; 1e-6 m keeps the divide finite.
MIN_DEPTH = 1.0e-6


@dataclass
class ArmBaseSchema:
    pos: list[float]
    quat: list[float]


@dataclass
class CameraSchema:
    """The declared shape of a camera config.

    Declaring it is what buys the shared config stack's guarantees -- no
    ${...} interpolation, no unknown keys, no credential-shaped keys -- for
    free. Only the value-level rules a type cannot express (positivity, unit
    norm, arm coverage) stay hand-written in load_camera.
    """

    video_key: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_pos: list[float]
    world_quat: list[float]
    arm_bases: dict[str, ArmBaseSchema]


def quat_to_matrix(quat: Any, label: str = "quaternion") -> np.ndarray:
    """Rotation matrix for a MuJoCo (w, x, y, z) unit quaternion.

    label names the config field this quaternion came from, so a caller with
    several quaternions in play (e.g. one per arm base) can tell operators
    which one is bad instead of a bare "quaternion must be unit norm".
    """
    values = np.asarray(quat, dtype=np.float64).reshape(4)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} must be finite, got {quat!r}")
    norm = float(np.linalg.norm(values))
    if abs(norm - 1.0) > QUAT_TOLERANCE:
        raise ValueError(f"{label} must be unit norm, got norm {norm!r}")
    w, x, y, z = values
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _float_field(
    payload: Mapping[str, Any], key: str, *, positive: bool = False
) -> float:
    value = payload.get(key)
    if not is_finite_number(value) or (positive and value <= 0.0):
        suffix = "a finite number > 0" if positive else "finite"
        raise ValueError(f"camera {key} must be {suffix}, got {value!r}")
    return float(value)


def _positive_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if not is_strict_int_at_least(value, 1):
        raise ValueError(f"camera {key} must be a positive integer, got {value!r}")
    return int(value)


def _pose_matrix(payload: Mapping[str, Any], label: str) -> np.ndarray:
    position = np.asarray(payload.get("pos"), dtype=np.float64).reshape(3)
    if not np.isfinite(position).all():
        raise ValueError(f"{label} pos must be finite, got {payload.get('pos')!r}")
    return transform(quat_to_matrix(payload.get("quat"), f"{label} quat"), position)


@dataclass(frozen=True)
class CameraModel:
    """A pinhole camera whose pose follows the MuJoCo/OpenGL convention."""

    video_key: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_pos: np.ndarray
    world_rot: np.ndarray
    arm_bases: Mapping[str, np.ndarray]

    def require_frame_size(self, width: int, height: int) -> None:
        """Reject a stream whose geometry the intrinsics do not describe.

        Intrinsics depend on how the recording was resized, cropped or
        letterboxed, so a size mismatch means every projected point is wrong --
        and the symptom is a subtle offset, not an obvious failure.
        """
        if int(width) != self.width or int(height) != self.height:
            raise ValueError(
                f"decoded frame is {int(width)}x{int(height)}, "
                f"camera declares {self.width}x{self.height}"
            )

    def project(self, points_world: Any) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to pixels, returning (uv, visible)."""
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        # MuJoCo cameras look down -Z with +Y up (OpenGL). OpenCV wants +Z
        # forward and +Y down, so flip the camera frame's Y and Z axes.
        rotation = self.world_rot @ np.diag([1.0, -1.0, -1.0])
        camera_points = (points - self.world_pos) @ rotation
        depth = camera_points[:, 2]
        visible = np.isfinite(depth) & (depth > MIN_DEPTH)
        safe = np.where(visible, depth, 1.0)
        u = self.fx * camera_points[:, 0] / safe + self.cx
        v = self.fy * camera_points[:, 1] / safe + self.cy
        uv = np.stack([u, v], axis=1)
        uv[~visible] = np.nan
        return uv, visible


def load_camera(path: str | Path, arm_names: Sequence[str]) -> CameraModel:
    """Load and fully validate a camera config against the FK arm names.

    Goes through the same loader every pipeline YAML uses, so a camera config
    is held to the same rules: interpolation is rejected rather than evaluated,
    a misspelled key is named instead of surfacing as a missing one, and
    credential-shaped keys never reach the manifest.
    """
    source = Path(path)
    payload = load_yaml(source)
    validate_layer(payload, CameraSchema, str(source))
    # The closed schema already rejects a credential-shaped field name, but
    # arm_bases is keyed by arbitrary arm names; running the same check the
    # filter configs run keeps the rule in one place rather than relying on
    # which of the two happens to subsume the other.
    reject_credential_keys(payload)

    video_key = payload.get("video_key")
    if not video_key:
        raise ValueError(f"{source}: video_key must be a non-empty string")

    arm_bases_raw = payload.get("arm_bases") or {}
    expected = set(arm_names)
    actual = set(arm_bases_raw)
    if actual != expected:
        raise ValueError(
            f"{source}: arm_bases must name every FK arm "
            f"(missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)})"
        )

    world_pos = np.asarray(payload.get("world_pos"), dtype=np.float64).reshape(3)
    if not np.isfinite(world_pos).all():
        raise ValueError(f"{source}: world_pos must be finite")

    return CameraModel(
        video_key=video_key,
        width=_positive_int(payload, "width"),
        height=_positive_int(payload, "height"),
        fx=_float_field(payload, "fx", positive=True),
        fy=_float_field(payload, "fy", positive=True),
        cx=_float_field(payload, "cx"),
        cy=_float_field(payload, "cy"),
        world_pos=world_pos,
        world_rot=quat_to_matrix(payload.get("world_quat"), f"{source}: world_quat"),
        arm_bases={
            name: _pose_matrix(arm_bases_raw[name], f"{source}: arm_bases.{name}")
            for name in sorted(arm_bases_raw)
        },
    )
