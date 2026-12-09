"""Calibration methods, robot models and intrinsics sources selected by node parameters."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path
from typing import Any

METHODS = ("silhouette_fit", "source_export")
ROBOTS = ("yam_scene", "g1_urdf")
INTRINSICS = {"yam_scene": ("episode_json", "scene_camera"), "g1_urdf": ("episode_parameters",)}
# Inputs that must name existing local paths, for each method and robot.
REQUIRED_PATHS = {
    "source_export": ("parameters_manifest",),
    "yam_scene": ("scene", "mesh_dir"),
    "g1_urdf": ("parameters_root", "urdf", "mesh_archive", "pad_sites"),
}


@dataclass(frozen=True)
class CalibrationAdapter:
    """Declare how one calibration path yields poses, endpoints and their metadata."""

    pose_source: str
    """``fitted``: one static pose from the fit; ``per_frame``: one pose per source row."""
    endpoints: tuple[str, ...]
    """Names of the left and right endpoint columns of the episode point table."""
    pose_validation: str | None = None
    """Pose rigidity policy the adapter enforces regardless of the node parameter."""
    feature_info: dict[str, dict[str, Any]] | None = None
    """Overrides of the published feature descriptions."""
    plan_check: str = ""
    """``module:function`` validating the selection while planning."""


ADAPTERS = {
    ("silhouette_fit", "yam_scene"): CalibrationAdapter("fitted", ("left_gripper", "right_gripper"), feature_info={
        "camera_pose": {"world": "XML robot reference; not independently measured"},
        "ee_trace": {"schema": "yam_fk_grasp_midpoint_trace",
                     "point_definition": "XML left_grasp_site and right_grasp_site projected by FK",
                     "coordinates": "camera_xyz_m: OpenCV optical; world_xyz_m: XML reference"},
    }),
    ("silhouette_fit", "g1_urdf"): CalibrationAdapter(
        "per_frame", ("left_grasp_center", "right_grasp_center"), feature_info={
            "camera_pose": {"world": "Agibot original source reference", "static_within_episode": False},
            "ee_trace": {"schema": "agibot_fk_grasp_center_trace",
                         "point_definition": "G1 left/right contact pad midpoints",
                         "coordinates": "camera_xyz_m: OpenCV optical; world_xyz_m: Agibot original source reference"},
        }),
    ("source_export", None): CalibrationAdapter(
        "per_frame", ("left_gripper", "right_gripper"), pose_validation="enforce",
        plan_check="dap.annotations.robot_camera_calibration.source_export:check_plan", feature_info={
            "camera_pose": {"method": "Source-provided camera geometry; no fitted calibration",
                            "world": "Original source world", "static_within_episode": False},
        }),
}
# Module path and function executing one episode for each adapter.
RUNNERS = {
    ("silhouette_fit", "yam_scene"): "dap.annotations.robot_camera_calibration.inference:run_planned",
    ("silhouette_fit", "g1_urdf"): "dap.annotations.robot_camera_calibration.g1.episode:run_episode",
    ("source_export", None): "dap.annotations.robot_camera_calibration.source_export:run_episode",
}


def adapter_of(params: dict[str, Any]) -> CalibrationAdapter:
    """Return the adapter declared by the node parameters."""
    return ADAPTERS[params.get("method", "silhouette_fit"), params.get("robot") if params.get("method", "silhouette_fit") == "silhouette_fit" else None]


def runner_of(params: dict[str, Any]) -> Any:
    """Import the episode runner of the declared adapter."""
    import importlib

    method = params.get("method", "silhouette_fit")
    module, name = RUNNERS[method, params.get("robot") if method == "silhouette_fit" else None].split(":")
    return getattr(importlib.import_module(module), name)


def validate(params: dict[str, Any]) -> None:
    """Reject unsupported or incomplete method, robot and intrinsics combinations."""
    method = params.get("method", "silhouette_fit")
    if method not in METHODS:
        raise ValueError(f"robot_camera_calibration.method must be one of {METHODS}")
    if method == "source_export":
        checksum = params.get("parameters_manifest_sha256", "")
        if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
            raise ValueError("source_export requires a SHA256-bound parameters manifest")
        if params.get("publish_diagnostics", True):
            raise ValueError("source_export has no model diagnostics; use publish_diagnostics: false")
        paths = REQUIRED_PATHS[method]
    else:
        robot = params.get("robot")
        if robot not in ROBOTS:
            raise ValueError(f"silhouette_fit requires robot one of {ROBOTS}")
        if params.get("intrinsics") not in INTRINSICS[robot]:
            raise ValueError(f"robot {robot} supports intrinsics {INTRINSICS[robot]}")
        paths = REQUIRED_PATHS[robot]
        if robot == "yam_scene" and params.get("intrinsics") == "scene_camera" and "{" not in params.get("scene", ""):
            raise ValueError("scene_camera intrinsics require a per-episode scene template")
    if any(not str(params.get(key, "")).strip() for key in paths):
        raise ValueError(f"Calibration requires nonempty paths: {paths}")


def check_source(params: dict[str, Any], info: dict[str, Any]) -> None:
    """Fail while planning when dataset metadata contradicts the configured adapter.

    Args:
        params: Node parameters; ``expect_info`` holds required ``meta/info.json`` values.
        info: The dataset's ``meta/info.json``.

    Raises:
        ValueError: A required value is absent or differs.
    """
    expected = params.get("expect_info") or {}

    def matches(actual: Any, wanted: Any) -> bool:
        if isinstance(wanted, dict):
            return isinstance(actual, dict) and all(
                name in actual and matches(actual[name], value) for name, value in wanted.items())
        return actual == wanted

    if not matches(info, expected):
        raise ValueError(f"Dataset metadata does not satisfy the calibration configuration: {expected}")


def source_files(params: dict[str, Any]) -> tuple[str, ...]:
    """List dataset-relative files the adapter reads in addition to episode inputs."""
    return tuple(params.get("source_files", ()))


def episode_fields(episode: dict[str, Any], tables: dict[str, Any], episode_id: str) -> dict[str, Any]:
    """Collect scalar metadata of one episode for resolving configured path templates.

    Args:
        episode: The planned episode with its ``metadata_row``.
        tables: Declared episode-table shards keyed by dataset-relative path.
        episode_id: Column that identifies the source episode; templates also see
            its value under the name ``episode_uuid``.

    Returns:
        Column names mapped to scalar values; episode metadata first, tables second.

    Raises:
        ValueError: A table lacks the episode or repeats a column with another value,
            or the ``episode_id`` column is absent.
    """
    import pyarrow.compute as pc

    fields = {key: value for key, value in episode["metadata_row"].items()
              if value is None or isinstance(value, (str, int, float))}
    for key, table in tables.items():
        rows = table.filter(pc.equal(table["episode_index"], episode["episode_index"])).to_pylist()
        if len(rows) != 1:
            raise ValueError(f"Expected one episode {episode['episode_index']} in {key}, found {len(rows)}")
        for name, value in rows[0].items():
            if name == "episode_index":
                continue
            if name in fields and fields[name] != value:
                raise ValueError(f"Episode metadata disagrees with {key} about {name}")
            fields[name] = value
    if episode_id not in fields:
        raise ValueError(f"Episode metadata has no column {episode_id!r} for episode_uuid")
    fields["episode_uuid"] = fields[episode_id]
    return fields


def shard_tables(read: Callable[[str], bytes], shards: tuple[str, ...]) -> dict[str, Any]:
    """Read the declared episode-table shards through a byte source."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    return {key: pq.ParquetFile(pa.BufferReader(read(key))).read() for key in shards}


def resolve_path(template: str, fields: dict[str, Any]) -> Path:
    """Fill a configured path template with path-safe episode fields."""
    import re

    class Fields(dict):
        """Reject unknown fields and values that could escape the intended directory."""

        def __getitem__(self, name: str) -> Any:
            if name not in fields:
                raise ValueError(f"Episode metadata has no field {name!r} for the template {template!r}")
            value = str(fields[name])
            if re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None:
                raise ValueError(f"Episode field {name} is not path-safe: {value!r}")
            return value

    return Path(template.format_map(Fields()))


def check_scene_paths(params: dict[str, Any], episodes: list[dict[str, Any]], read: Callable[[str], bytes],
                      table_files: Callable[[list[dict[str, Any]]], list[str]]) -> None:
    """Verify per-episode scene templates while planning, before any GPU work."""
    scene = params.get("scene", "")
    if "{" not in scene:
        return
    for episode in episodes:
        fields = episode_fields(episode, shard_tables(read, tuple(table_files([episode]))), params["episode_id"])
        path = resolve_path(scene, fields)
        if not path.is_file():
            raise FileNotFoundError(f"Scene not found for episode {episode['episode_index']}: {path}")
