"""Derive pinhole intrinsics from a perspective camera of a MuJoCo scene."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mujoco


def fovy_intrinsics(model: mujoco.MjModel, camera: str, width: int, height: int) -> dict[str, Any]:
    """Derive K from a MuJoCo camera's vertical field of view at the decoded image size.

    Square pixels, a centered principal point and no lens distortion are assumed.
    Explicit sensor intrinsics and orthographic cameras are outside this contract.
    """
    import mujoco

    index = model.camera(camera).id
    if model.cam_projection[index] != mujoco.mjtProjection.mjPROJ_PERSPECTIVE or any(model.cam_sensorsize[index] != 0):
        raise ValueError(f"Scene camera {camera!r} must be perspective and defined by fovy")
    fovy = float(model.cam_fovy[index])
    if not math.isfinite(fovy) or not 0 < fovy < 180 or min(width, height) <= 0:
        raise ValueError("Invalid scene camera FOV or image dimensions")
    focal = height / (2 * math.tan(math.radians(fovy) / 2))
    return {"width": width, "height": height, "distortion_model": "plumb_bob", "D": [0.] * 5,
            "K": [focal, 0., width / 2, 0., focal, height / 2, 0., 0., 1.]}
