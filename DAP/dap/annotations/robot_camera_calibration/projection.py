"""Pinhole projection and camera pose parameterization shared by silhouette fitting."""

import numpy as np
from scipy.spatial.transform import Rotation


def camera_extrinsic(world_camera_mj: np.ndarray) -> np.ndarray:
    """Convert MuJoCo camera-to-world into OpenCV world-to-camera."""
    return np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(world_camera_mj)


def pose_candidate(prior: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Offset camera center in world meters and orientation in local radians."""
    world_camera = np.linalg.inv(prior)
    world_camera[:3, 3] += delta[:3]
    world_camera[:3, :3] = (
        world_camera[:3, :3] @ Rotation.from_rotvec(delta[3:]).as_matrix()
    )
    return np.linalg.inv(world_camera)


def project_points(
    points: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points; return NaN pixels for nonpositive camera depth."""
    camera = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    pixels = np.full((len(points), 2), np.nan)
    is_front = camera[:, 2] > 1e-6
    homogeneous = camera[is_front] @ intrinsic.T
    pixels[is_front] = homogeneous[:, :2] / homogeneous[:, 2:]
    return pixels, camera
