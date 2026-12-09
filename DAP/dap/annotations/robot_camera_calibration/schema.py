"""Frame-aligned camera pose and robot endpoint feature contracts."""
from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
from loguru import logger

CAMERA_POSE_TYPE = pa.list_(pa.field("item", pa.float32(), nullable=False), 16)

OUTPUT_DIRECTORIES = {
    "camera_pose": "camera_calibration",
    "ee_trace": "ee_calibration",
}
TRACE_TYPE = pa.list_(
    pa.field(
        "item",
        pa.struct(
            [
                pa.field("track_id", pa.int64(), nullable=False),
                pa.field("side", pa.string(), nullable=False),
                pa.field("category", pa.string(), nullable=False),
                pa.field("centroid", pa.list_(pa.float32(), 2), nullable=False),
                pa.field("camera_xyz_m", pa.list_(pa.float32(), 3), nullable=False),
                pa.field("world_xyz_m", pa.list_(pa.float32(), 3), nullable=False),
                pa.field("in_front", pa.bool_(), nullable=False),
                pa.field("in_frame", pa.bool_(), nullable=False),
            ]
        ),
        nullable=False,
    )
)


def annotation_features(*overrides: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Describe calibrated metric poses and robot endpoint traces.

    Args:
        overrides: Per-feature ``info`` updates, applied in order; each maps a
            feature name to the description fields it replaces.

    Returns:
        Feature descriptions for ``camera_pose`` and ``ee_trace``.
    """
    camera = {"dtype": "float32", "shape": [16], "names": [f"c2w_{r}{c}" for r in range(4) for c in range(4)]}
    camera["info"] = dict(
        method="SAM3 + simple-easyhec robot silhouette calibration",
        coordinate="OpenCV camera-to-world, row-major 4x4",
        world="Robot model reference; not independently measured",
        units="meters",
        episode_origin_normalized=False,
        static_within_episode=True,
        missing="16 NaNs; episode not exported",
    )
    trace = dict(
        dtype="list<struct>",
        shape=[-1],
        names=[field.name for field in TRACE_TYPE.value_type],
        info=dict(
            encoding="arrow_list_struct",
            schema="fk_endpoint_trace",
            point_definition="Robot endpoint sites projected by FK",
            centroid="source-video pixels, distortion applied; NOT a mask centroid",
            side="left_ee/right_ee are physical robot sides, not image ordering",
            track_id="0=left_ee, 1=right_ee; join with episode_index and camera feature",
            coordinates="camera_xyz_m: OpenCV optical; world_xyz_m: robot model reference",
            invalid_projection="centroid=[null,null] when behind camera; keep both records",
            visibility="in_frame only checks image bounds, not occlusion",
            missing="null list means episode not exported",
            mask_fields="not applicable: no invented bbox, mask, score or visible flag",
        ),
    )
    features = dict(camera_pose=camera, ee_trace=trace)
    for override in overrides:
        for name, info in (override or {}).items():
            features[name]["info"].update(info)
    return features


def episode_values(
    points: pa.Table, result: dict[str, Any], *, pose_source: str, endpoints: tuple[str, ...],
    pose_validation: str = "enforce",
    validation_report: dict[str, str | bool | int | float] | None = None,
) -> dict[str, pa.Array]:
    """Build aligned features and enforce or report pose rigidity checks.

    Args:
        points: Source-aligned endpoint records and, for ``per_frame`` poses, the
            ``source_reference_T_camera`` column.
        result: Fitted static extrinsics, used for ``fitted`` poses.
        pose_source: ``fitted`` broadcasts one static pose; ``per_frame`` reads
            one pose per row from the point table.
        endpoints: Names of the left and right endpoint columns.
        pose_validation: ``enforce`` rejects rigidity violations; ``report_only``
            records them while preserving the original numerical matrices.
        validation_report: Optional mapping populated with measured validation
            results for persistence in episode receipts and publication metadata.

    Returns:
        Camera pose and endpoint arrays with their existing Arrow types.

    Raises:
        ValueError: A pose is nonfinite, has an invalid homogeneous bottom row,
            violates enforced rigidity, or an endpoint is invalid.
    """
    if pose_validation not in {"enforce", "report_only"}:
        raise ValueError("pose_validation must be enforce or report_only")
    if pose_source == "per_frame":
        poses = np.asarray(points["source_reference_T_camera"].to_pylist(), dtype=float).reshape(-1, 4, 4)
    elif pose_source == "fitted":
        pose = np.asarray(result["world_T_camera"], dtype=float)
        inverse = np.asarray(result["camera_T_world"], dtype=float)
        if pose.shape != (4, 4) or inverse.shape != (4, 4) or not np.allclose(pose @ inverse, np.eye(4), atol=1e-6):
            raise ValueError("Invalid or inconsistent camera pose matrices")
        poses = np.broadcast_to(pose, (len(points), 4, 4))
    rotations = poses[:, :3, :3]
    gram = rotations.transpose(0, 2, 1) @ rotations
    determinants = np.linalg.det(rotations)
    is_finite = np.isfinite(poses).all(axis=(1, 2))
    is_rigid = (
        is_finite
        & np.isclose(poses[:, 3, :], [0, 0, 0, 1]).all(axis=1)
        & np.isclose(gram, np.eye(3), atol=1e-5).all(axis=(1, 2))
        & np.isclose(determinants, 1, atol=1e-5)
    )
    is_structural = is_finite & np.isclose(poses[:, 3, :], [0, 0, 0, 1]).all(axis=1)
    if validation_report is not None:
        validation_report.update(
            schema_version=1, policy=pose_validation, passed=bool(is_rigid.all()),
            frame_count=len(poses), failed_frames=int((~is_rigid).sum()),
            orthogonality_atol=1e-5, determinant_atol=1e-5, rtol=1e-5,
            max_orthogonality_error=float(np.max(np.abs(gram - np.eye(3)))),
            max_determinant_error=float(np.max(np.abs(determinants - 1))),
            min_determinant=float(np.min(determinants)), max_determinant=float(np.max(determinants)),
            max_bottom_row_error=float(np.max(np.abs(poses[:, 3, :] - [0, 0, 0, 1]))),
        )
    rejected = ~is_structural | (~is_rigid if pose_validation == "enforce" else False)
    if rejected.any():
        index = int(np.flatnonzero(rejected)[0])
        frame = points["frame_index"][index].as_py() if "frame_index" in points.column_names else index
        logger.error("Invalid camera pose frame={} matrix={} R_transpose_R={}",
                     frame, poses[index].tolist(), gram[index].tolist())
        raise ValueError(
            f"Invalid camera pose matrices: frame={frame}, finite={bool(is_finite[index])}, "
            f"orthogonality_error={np.max(np.abs(gram[index] - np.eye(3))):.9g}, "
            f"determinant={determinants[index]:.9g}, "
            f"bottom_row_error={np.max(np.abs(poses[index, 3, :] - [0, 0, 0, 1])):.9g}"
        )
    if not is_rigid.all():
        logger.warning("Camera pose rigidity failed under report_only policy: frames={} max_orthogonality_error={} max_determinant_error={}",
                       int((~is_rigid).sum()), float(np.max(np.abs(gram - np.eye(3)))),
                       float(np.max(np.abs(determinants - 1))))
    names = endpoints
    records = []
    for pose, row in zip(poses, points.select(list(names)).to_pylist()):
        pair = []
        for track_id, name in enumerate(names):
            point = row[name]
            camera = np.asarray(point["camera_xyz_m"], dtype=float)
            if camera.shape != (3,) or not np.isfinite(camera).all():
                raise ValueError("Invalid camera-frame endpoint")
            if point["in_front"] != bool(camera[2] > 1e-6):
                raise ValueError("Endpoint depth and in_front disagree")
            if point["in_frame"] and not point["in_front"]:
                raise ValueError("A behind-camera endpoint cannot be in_frame")
            pixel = np.asarray(point["uv_px"], dtype=float)
            if pixel.shape != (2,) or (
                point["in_front"] and not np.isfinite(pixel).all()
            ):
                raise ValueError("Invalid endpoint pixel projection")
            pair.append(
                dict(
                    track_id=track_id,
                    side=("left_ee", "right_ee")[track_id],
                    category="robot end effector",
                    centroid=point["uv_px"] if point["in_front"] else [None, None],
                    camera_xyz_m=camera.tolist(),
                    world_xyz_m=(pose[:3, :3] @ camera + pose[:3, 3]).tolist(),
                    in_front=point["in_front"],
                    in_frame=point["in_frame"],
                )
            )
        records.append(pair)
    return dict(
        camera_pose=pa.array(
            poses.reshape(-1, 16).tolist(),
            type=CAMERA_POSE_TYPE,
        ),
        ee_trace=pa.array(records, type=TRACE_TYPE),
    )
