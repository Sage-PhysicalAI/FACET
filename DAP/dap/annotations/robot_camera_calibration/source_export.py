"""Export camera poses and endpoint positions provided by the data source."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dap.contracts import relative_key
from dap.lerobot.reader import INDEX_COLUMNS, read_episode_index

MANIFEST_METHOD = "source_geometry"


def load_manifest(path: Path, checksum: str) -> dict[str, Any]:
    """Read a checksum-bound manifest without accepting mutable parameter paths.

    The manifest lists, per dataset key, the checksums of the source metadata it
    was derived from and, per episode, the relative path and SHA256 of an NPZ
    file holding ``world_from_gl``, ``intrinsics``, ``left_world``,
    ``right_world``, ``frame_index``, ``state`` and ``image_size`` arrays.
    """
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Parameter manifest checksum mismatch")
    manifest = json.loads(payload)
    if manifest.get("schema_version") != 1 or manifest.get("method") != MANIFEST_METHOD:
        raise ValueError(f"Unsupported parameter manifest: expected method {MANIFEST_METHOD}")
    return manifest


def check_plan(dataset: dict[str, Any], params: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    """Require manifest coverage of the selected episodes before any worker starts."""
    entry = load_manifest(Path(params["parameters_manifest"]), params["parameters_manifest_sha256"])["datasets"].get(dataset["key"])
    if entry is None:
        raise ValueError(f"Parameters manifest does not describe {dataset['key']}")
    if any(str(episode["episode_index"]) not in entry["episodes"] for episode in episodes):
        raise ValueError("Parameters manifest does not cover the selected episodes")


def source_geometry(
    index: pa.Table, world_from_gl: np.ndarray, intrinsics: np.ndarray, left_world: np.ndarray,
    right_world: np.ndarray, *, width: int, height: int,
) -> tuple[pa.Table, np.ndarray]:
    """Convert OpenGL camera-to-world matrices and project source EE positions.

    Args:
        index: Validated source index rows of the episode; they head the result table.

    Coordinates are meters in the original source world. OpenGL camera axes
    become OpenCV axes by right multiplication with diag(1,-1,-1,1). Pixels
    retain the original image size; no distortion or image resizing is applied.
    """
    count = len(world_from_gl)
    if (not count or world_from_gl.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3)
            or left_world.shape != (count, 3) or right_world.shape != (count, 3)
            or width <= 0 or height <= 0):
        raise ValueError("Invalid source geometry dimensions")
    if not all(np.isfinite(value).all() for value in (world_from_gl, intrinsics, left_world, right_world)):
        raise ValueError("Nonfinite source geometry")
    rotation = world_from_gl[:, :3, :3]
    if (not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
            or not np.allclose(world_from_gl[:, 3], [0, 0, 0, 1])):
        raise ValueError("Source camera pose is not rigid")
    if (not np.all(intrinsics[:, (0, 1), (0, 1)] > 0)
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or not np.allclose(intrinsics[:, 1, 0], 0)):
        raise ValueError("Invalid source pinhole intrinsics")
    poses = world_from_gl @ np.diag([1., -1., -1., 1.])
    inverse = np.linalg.inv(poses)
    # Keep the source alignment rows so publication can verify episode coverage.
    columns = {name: index.select(list(INDEX_COLUMNS))[name] for name in INDEX_COLUMNS}
    point_type = pa.struct([("uv_px", pa.list_(pa.float64(), 2)),
                           ("camera_xyz_m", pa.list_(pa.float64(), 3)),
                           ("in_front", pa.bool_()), ("in_frame", pa.bool_())])
    for name, world in (("left_gripper", left_world), ("right_gripper", right_world)):
        camera = np.einsum("nij,nj->ni", inverse[:, :3, :3], world) + inverse[:, :3, 3]
        is_front = camera[:, 2] > 1e-6
        homogeneous = np.einsum("nij,nj->ni", intrinsics, camera)
        pixels = np.full((count, 2), np.nan)
        pixels[is_front] = homogeneous[is_front, :2] / homogeneous[is_front, 2, None]
        is_inside = (is_front & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
                     & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
        columns[name] = pa.array([
            {"uv_px": pixel.tolist(), "camera_xyz_m": xyz.tolist(),
             "in_front": bool(front), "in_frame": bool(inside)}
            for pixel, xyz, front, inside in zip(pixels, camera, is_front, is_inside, strict=True)
        ], type=point_type)
    columns["source_reference_T_camera"] = pa.array(poses.reshape(count, 16).tolist(), type=pa.list_(pa.float64(), 16))
    return pa.table(columns), poses


def run_episode(work: dict[str, Any], params: dict[str, Any], output: Path) -> None:
    """Check source identity and write the source-aligned episode points."""
    episode = work["episodes"][0]
    entry = load_manifest(Path(params["parameters_manifest"]), params["parameters_manifest_sha256"])["datasets"][work["dataset_key"]]
    source = Path(work["local_source"])
    for name, checksum in entry["metadata_sha256"].items():
        if hashlib.sha256((source / relative_key(name)).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Source metadata changed: {name}")
    reference = entry["episodes"][str(episode["episode_index"])]
    payload = (Path(params["parameters_manifest"]).parent / relative_key(reference["path"])).read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError("Episode parameter checksum mismatch")
    index = read_episode_index(source, episode, optional_columns=(params["state_column"],))
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        if not np.array_equal(arrays["frame_index"], index["frame_index"].to_numpy()):
            raise ValueError("Parameter frame indices differ from source")
        state = np.asarray(index[params["state_column"]].to_pylist())
        if not np.allclose(state, arrays["state"], atol=1e-6, rtol=0):
            raise ValueError("Source joint states changed")
        shape = work["info"]["features"][work["camera"]]["shape"]
        if list(arrays["image_size"]) != [shape[1], shape[0]]:
            raise ValueError("Camera dimensions differ from source video")
        points, _ = source_geometry(index, arrays["world_from_gl"], arrays["intrinsics"],
                                   arrays["left_world"], arrays["right_world"], width=shape[1], height=shape[0])
    output.mkdir(parents=True)
    pq.write_table(points, output / "points.parquet")
    quality = {"method": MANIFEST_METHOD, "source_reference": reference["source_hdf5"],
               "source_revision": entry["conversion"]["revision"], "parameters_sha256": reference["sha256"]}
    (output / "final_extrinsics.json").write_text(json.dumps({"quality": quality}, indent=2))
    (output / "episode.json").write_text("{}")
    (output / "status.json").write_text(json.dumps(
        {"status": "complete", "quality_passed": True, "quality_policy": "source_geometry"}, indent=2))
