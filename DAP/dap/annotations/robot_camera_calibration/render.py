"""Export aligned two-gripper projections and an optional mesh-silhouette MP4."""

from _thread import LockType
from contextlib import nullcontext

import subprocess
from pathlib import Path
from typing import Any

import cv2
from dap.media.input import open_capture
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from dap.annotations.robot_camera_calibration.distortion import PixelDistortion
from dap.annotations.robot_camera_calibration.fit import MeshRenderer
from dap.annotations.robot_camera_calibration.projection import project_points
from dap.annotations.robot_camera_calibration.yam_model import YamModel

POINT_TYPE = pa.struct(
    [
        ("uv_px", pa.list_(pa.float64(), 2)),
        ("camera_xyz_m", pa.list_(pa.float64(), 3)),
        ("in_front", pa.bool_()),
        ("in_frame", pa.bool_()),
    ]
)


def point_record(
    pixel: np.ndarray, camera: np.ndarray, width: int, height: int
) -> dict[str, Any]:
    """Build a typed projection record; in-frame does not imply unoccluded."""
    is_front = bool(camera[2] > 1e-6)
    is_in_frame = bool(is_front and 0 <= pixel[0] < width and 0 <= pixel[1] < height)
    # Null elements, not a null fixed-size list: PyArrow must round-trip Parquet.
    return dict(
        uv_px=pixel.tolist() if is_front else [None, None],
        camera_xyz_m=camera.tolist(),
        in_front=is_front,
        in_frame=is_in_frame,
    )


def export(
    output: Path,
    info: dict[str, Any],
    alignment: pa.Table,
    states: dict[str, np.ndarray],
    model: YamModel,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    easyhec: Path,
    nvdiffrast: Path,
    video_frames: int,
    *, device_lock: LockType | None = None,
) -> int:
    """Export all point rows; video_frames=0 means full episode, -1 disables video."""
    import torch

    width, height = info["width"], info["height"]
    # A report-only failure still exports its candidate, labelled for review.
    legend = "QA FAILED - REPORT ONLY" if not info.get("calibration_quality_passed", True) else "Auto SAM3 + EasyHeC"
    distortion = PixelDistortion(info, intrinsic)
    limit = (
        info["length"]
        if video_frames == 0
        else max(0, min(video_frames, info["length"]))
    )
    renderer = None
    pose = None
    face_tensors = []
    if limit or device_lock is None:
        with device_lock if device_lock is not None else nullcontext():
            renderer = (
                MeshRenderer(intrinsic, width, height, easyhec, nvdiffrast) if limit else None
            )
            pose = torch.as_tensor(extrinsic, device="cuda", dtype=torch.float32)
            face_tensors = [
                torch.as_tensor(
                    model.faces[np.all(model.vertex_arm[model.faces] == side, axis=1)],
                    device="cuda",
                    dtype=torch.int32,
                )
                for side in (0, 1)
            ]
    capture = open_capture(info["video"]) if limit else None
    encoder = None
    if limit:
        capture.set(cv2.CAP_PROP_POS_FRAMES, info["video_start_frame"])
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(info["fps"]),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / "overlay.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    records = [[], []]
    try:
        for index in range(info["length"]):
            model.set_state(states, index)
            pixels, camera_points = project_points(
                model.endpoints(), extrinsic, intrinsic
            )
            pixels = distortion.to_raw(pixels)
            for side in (0, 1):
                records[side].append(
                    point_record(pixels[side], camera_points[side], width, height)
                )
            if index >= limit:
                continue
            is_ok, image = capture.read()
            if not is_ok:
                raise ValueError(f"Cannot decode episode video frame {index}")
            vertices_cpu = model.vertices()
            with device_lock if device_lock is not None else nullcontext():
                vertices = torch.as_tensor(vertices_cpu, device="cuda")
                with torch.no_grad():
                    masks = [renderer.render(vertices, face_tensors[side], pose).cpu().numpy() > 0.5
                             for side in (0, 1)]
            for side, color in enumerate(((255, 110, 20), (20, 70, 255))):
                mask = masks[side]
                mask = distortion.restore_mask(mask)
                image[mask] = (
                    0.55 * image[mask] + 0.45 * np.asarray(color)
                ).astype(np.uint8)
                edge = (
                    cv2.morphologyEx(
                        mask.astype(np.uint8),
                        cv2.MORPH_GRADIENT,
                        np.ones((3, 3), np.uint8),
                    )
                    > 0
                )
                image[edge] = color
                if records[side][-1]["in_frame"]:
                    point = tuple(np.rint(pixels[side]).astype(int))
                    radius = max(5, round(15 * height / 1200))
                    cv2.circle(image, point, radius, (255, 255, 255), 2)
                    cv2.circle(image, point, max(3, radius - 3), color, -1)
                    cv2.putText(
                        image,
                        "LEFT" if side == 0 else "RIGHT",
                        (point[0] + radius + 5, point[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.35, 0.65 * height / 1200),
                        color,
                        2,
                    )
            cv2.putText(
                image,
                f"{legend} | episode {info['episode_index']} frame {index}",
                (10, max(20, round(40 * height / 1200))),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.35, 0.8 * width / 1920),
                (255, 255, 255),
                2,
            )
            encoder.stdin.write(image.tobytes())
            if index == 0:
                cv2.imwrite(str(output / "preview.jpg"), image)
            if index % 300 == 0:
                logger.info("Exported video frame {} / {}", index, limit)
    finally:
        if capture:
            capture.release()
        if encoder:
            encoder.stdin.close()
            return_code = encoder.wait()
            if return_code:
                raise RuntimeError(f"FFmpeg exited with status {return_code}")
    result = alignment
    for side, name in enumerate(("left_gripper", "right_gripper")):
        result = result.append_column(name, pa.array(records[side], type=POINT_TYPE))
    pq.write_table(result, output / "points.parquet")
    if limit:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(output / "overlay.mp4"),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
    return limit
