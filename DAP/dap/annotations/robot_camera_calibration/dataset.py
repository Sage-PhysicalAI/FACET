"""Read one episode's rows, robot states and video segment for silhouette calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from dap.media.input import open_capture
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ALIGNMENT = ["timestamp", "frame_index", "episode_index", "index", "task_index"]


def metadata_row(folder: Path, episode: int) -> dict[str, Any]:
    """Find exactly one metadata row, reading shards without Hive inference."""
    rows = []
    for path in sorted(folder.glob("chunk-*/*.parquet")):
        table = pq.ParquetFile(path).read()
        rows.extend(table.filter(pc.equal(table["episode_index"], episode)).to_pylist())
    if len(rows) != 1:
        raise ValueError(
            f"Expected one episode {episode} in {folder}, found {len(rows)}"
        )
    return rows[0]


def select_episode(table: pa.Table, episode: int, length: int) -> pa.Table:
    """Select by episode ID, never by global dataset offsets within a shard."""
    selected = table.filter(pc.equal(table["episode_index"], episode)).sort_by(
        "frame_index"
    )
    if len(selected) != length or not np.array_equal(
        selected["frame_index"].to_numpy(), np.arange(length)
    ):
        raise ValueError("Missing, duplicate, or noncontiguous episode frames")
    return selected


def read_episode(
    dataset: Path, episode: int, *, camera: str, state_columns: dict[str, str], episode_uuid: Any,
) -> tuple[dict[str, Any], pa.Table, dict[str, np.ndarray]]:
    """Load synchronized states and identify the episode's video segment.

    Args:
        dataset: Staged LeRobot v3 dataset root.
        episode: Episode index.
        camera: RGB feature key whose video stream is calibrated.
        state_columns: Robot roles mapped to the data columns holding their values.
        episode_uuid: Source identity recorded with the episode's calibration.

    Returns:
        Episode information, its alignment rows and its named state arrays.
    """
    dataset_info = json.loads((dataset / "meta/info.json").read_text())
    if not dataset_info.get("codebase_version", "").startswith("v3."):
        raise ValueError("Expected a LeRobot v3 dataset")
    row = metadata_row(dataset / "meta/episodes", episode)
    fps = float(dataset_info["fps"])
    path = dataset / dataset_info["data_path"].format(
        chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
    )
    columns = ALIGNMENT + list(state_columns.values())
    table = select_episode(
        pq.ParquetFile(path).read(columns=columns), episode, row["length"]
    )
    states = {
        name: np.asarray(table[column].to_pylist(), dtype=float)
        for name, column in state_columns.items()
    }
    for name, values in states.items():
        expected = (len(table), 6) if name.endswith("joint") else (len(table),)
        if name.endswith("gripper") and values.shape == (len(table), 1):
            values = values[:, 0]
            states[name] = values
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Invalid state shape/values for {name}: {values.shape}")
        if name.endswith("gripper") and (values.min() < -0.01 or values.max() > 1.01):
            raise ValueError(f"{name} is not a normalized opening")
        if name.endswith("gripper"):
            states[name] = np.clip(values, 0, 1)
    stream = f"videos/{camera}"
    video = dataset / dataset_info["video_path"].format(
        video_key=camera, chunk_index=row[stream + "/chunk_index"], file_index=row[stream + "/file_index"]
    )
    start = float(row[stream + "/from_timestamp"]) * fps
    if abs(start - round(start)) > 0.05:
        raise ValueError("Video segment does not begin on a frame boundary")
    capture = open_capture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    width, height = (
        int(capture.get(prop))
        for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
    )
    video_fps, frames = (
        capture.get(cv2.CAP_PROP_FPS),
        capture.get(cv2.CAP_PROP_FRAME_COUNT),
    )
    capture.release()
    if abs(video_fps - fps) > 0.01 or frames < round(start) + len(table):
        raise ValueError("Video FPS/length does not match the episode metadata")
    info = dict(
        dataset=str(dataset),
        source_data=str(path),
        episode_index=episode,
        episode_uuid=str(episode_uuid),
        video=str(video),
        camera_stream=camera,
        video_start_frame=round(start),
        length=len(table),
        fps=fps,
        width=width,
        height=height,
    )
    return info, table.select(ALIGNMENT), states


def validate_calibration(
    calibration: dict[str, Any], info: dict[str, Any]
) -> np.ndarray:
    """Require matching dimensions, supported distortion and a valid pinhole K."""
    if (calibration["width"], calibration["height"]) != (info["width"], info["height"]):
        raise ValueError("Camera calibration and decoded video dimensions differ")
    distortion = np.asarray(calibration["D"], dtype=float)
    from dap.annotations.robot_camera_calibration.distortion import SUPPORTED_DISTORTION

    model = calibration.get("distortion_model")
    if np.any(distortion != 0) and (
        model not in SUPPORTED_DISTORTION
        or distortion.shape != SUPPORTED_DISTORTION[model]
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("Unsupported or invalid nonzero distortion")
    intrinsic = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
    if not np.isfinite(intrinsic).all() or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsic matrix")
    if (
        not np.allclose(intrinsic[2], [0, 0, 1])
        or intrinsic[0, 1] != 0
        or intrinsic[1, 0] != 0
    ):
        raise ValueError("Only zero-skew pinhole calibration is supported")
    return intrinsic


def load_calibration(info: dict[str, Any], calibration_json: Path) -> dict[str, Any]:
    """Read the episode's exported camera calibration and check its identity.

    The export holds one entry per calibration topic; the configured topic of
    the calibrated camera must be present and unchanged within the episode.
    """
    topic = info["calibration_topic"]
    exported = json.loads(calibration_json.read_text())
    if exported["episode_uuid"] != info["episode_uuid"]:
        raise ValueError("Calibration export belongs to a different episode")
    if topic not in exported["calibration_topics"]:
        raise ValueError(f"Calibration export is missing the selected topic {topic}")
    entry = exported["calibration_topics"][topic]
    if entry.get("calibration_changed", False):
        raise ValueError("Exported calibration changed during episode")
    validate_calibration(entry["calibration"], info)
    return dict(
        episode_uuid=info["episode_uuid"],
        source=str(calibration_json),
        calibration_topics={topic: {"calibration": entry["calibration"], "calibration_changed": False}},
    )


def sample_frames(states: dict[str, np.ndarray], count: int) -> list[int]:
    """Choose one low-speed frame per temporal bin; splits alternate later."""
    joints = np.concatenate([states["left_joint"], states["right_joint"]], axis=1)
    if count < 6 or count % 2 or len(joints) < count:
        raise ValueError("Need an even sample count >= 6 and at least that many frames")
    speed = np.linalg.norm(np.gradient(joints, axis=0), axis=1)
    bins = np.linspace(0, len(joints), count + 1, dtype=int)
    frames = []
    for start, end in zip(bins[:-1], bins[1:]):
        center = (start + end - 1) // 2
        low, high = max(start, center - 25), min(end, center + 26)
        frames.append(int(low + np.argmin(speed[low:high])))
    return frames


def segmented_positions(info: dict[str, Any], output: Path) -> list[int]:
    """Keep the frames with a silhouette and alternate them between fit and held-out sets."""
    frames = info["sample_frames"]
    report_path = output / "segmentation.json"
    kept = set(json.loads(report_path.read_text())["segmented_frames"]) if report_path.is_file() else set(frames)
    if kept - set(frames):
        raise ValueError("Segmentation report contains unassigned frames")
    surviving = [frame for frame in frames if frame in kept]
    train = surviving[::2]
    held_out = surviving[1::2]
    if len(train) < 2 or len(held_out) < 2 or len(kept) < 0.6 * len(frames):
        raise ValueError("Segmentation left insufficient calibration samples")
    positions = [index for index, frame in enumerate(frames) if frame in kept]
    info.update(sample_frames=[frames[index] for index in positions], train_frames=train, held_out_frames=held_out)
    return positions
