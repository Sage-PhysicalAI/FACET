"""Read original G1 head calibration without changing its reference frame."""

from pathlib import Path

import numpy as np

from .parameters import read_camera_parameters, read_initialization_substitution


def read_source_calibration(
    parameters: Path, length: int, size: tuple[int, int], *, archive_root: Path | None = None,
    source_frame_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read head intrinsics and camera-to-source-reference poses.

    Original inputs return one pose per target frame. An explicit substitution
    sidecar returns only the donor's first pose, for initialization; it never
    assigns donor timestamps or poses to target frames.
    Synchronized inputs select the original poses by source frame index; their
    target row count is never used as an original camera sequence length.

    Raises:
        ValueError: Dimensions, distortion, count, or rigid transforms are invalid.
    """
    inputs = read_camera_parameters(parameters, archive_root)
    cameras = inputs["rs_camera_info.json"]
    head = [value for value in cameras.values() if value["name"] == "head"]
    if len(head) != 1 or (int(head[0]["width"]), int(head[0]["height"])) != size:
        raise ValueError("Source head calibration dimensions do not match video")
    intrinsic = inputs["head_intrinsic_params.json"]["intrinsic"]
    if intrinsic["distortion_model"] not in ("plumb bob", "plumb_bob"):
        raise ValueError("Expected G1 plumb bob distortion")
    matrix = np.array(
        [
            [intrinsic["fx"], 0, intrinsic["ppx"]],
            [0, intrinsic["fy"], intrinsic["ppy"]],
            [0, 0, 1],
        ],
        dtype=float,
    )
    distortion = np.array([intrinsic[key] for key in ("k1", "k2", "p1", "p2", "k3")])
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError("Nonfinite camera intrinsics")
    if min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError("Invalid focal length")
    aligned = inputs["head_extrinsic_params_aligned.json"]
    substitution = read_initialization_substitution(parameters) if archive_root is None else None
    if substitution is not None:
        target_length = substitution.get("target_length")
        has_matching_length = (target_length == length if source_frame_indices is None else
                               type(target_length) is int and all(0 <= index < target_length for index in source_frame_indices))
        if not has_matching_length or not aligned:
            raise ValueError("Substituted initialization prior target length mismatch")
        aligned = aligned[:1]
    elif source_frame_indices is not None:
        if len(source_frame_indices) != length or any(type(index) is not int or not 0 <= index < len(aligned)
                                                      for index in source_frame_indices):
            raise ValueError("Synchronized source indices exceed aligned extrinsics")
        aligned = [aligned[index] for index in source_frame_indices]
    elif len(aligned) != length:
        raise ValueError("Aligned extrinsics count does not match episode length")
    poses = np.tile(np.eye(4), (len(aligned), 1, 1))
    for index, entry in enumerate(aligned):
        poses[index, :3, :3] = entry["extrinsic"]["rotation_matrix"]
        poses[index, :3, 3] = entry["extrinsic"]["translation_vector"]
    rotation = poses[:, :3, :3]
    if (
        not np.isfinite(poses).all()
        or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-5)
        or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError("Invalid source camera rigid transforms")
    return matrix, distortion, poses
