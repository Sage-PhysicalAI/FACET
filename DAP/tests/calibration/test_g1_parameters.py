"""Read mounted parameter archives using real tar offsets and camera validation."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
import pytest

from dap.annotations.robot_camera_calibration.g1.dataset import read_source_calibration
from dap.annotations.robot_camera_calibration.g1.parameters import CAMERA_FILES, read_camera_parameters


def write_tar(path: Path, entries: dict[str, Any]) -> None:
    """Create bounded JSON members with actual tar headers and padding."""
    with tarfile.open(path, "w") as archive:
        for name, value in entries.items():
            data = json.dumps(value).encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.fixture
def camera_inputs() -> dict[str, Any]:
    """Supply valid two-frame head camera source parameters."""
    return {"rs_camera_info.json": {"head": {"name": "head", "width": 100, "height": 80}},
            "head_intrinsic_params.json": {"intrinsic": {"distortion_model": "plumb bob", "fx": 50.,
                "fy": 55., "ppx": 50., "ppy": 40., "k1": .1, "k2": 0., "p1": 0., "p2": 0., "k3": 0.}},
            "head_extrinsic_params_aligned.json": [{"extrinsic": {"rotation_matrix": np.eye(3).tolist(),
                "translation_vector": [float(frame), 0., 0.]}} for frame in range(2)]}


def test_archive_parameters_match_directory_without_extraction(tmp_path: Path, camera_inputs: dict[str, Any]) -> None:
    """Read only the assigned task/source ID and preserve moving-camera transforms."""
    root = tmp_path / "mounted"
    root.mkdir()
    archive = root / "100-200.tar"
    prefix = "327/123/parameters/camera/"
    write_tar(archive, {"327/124/parameters/camera/rs_camera_info.json": {},
                        **{prefix + name: value for name, value in camera_inputs.items()}})
    directory = root / "task_327/source_parameters/episode_123/parameters/camera"
    before = archive.read_bytes()
    matrix, distortion, poses = read_source_calibration(directory, 2, (100, 80), archive_root=root)
    assert not directory.exists()
    assert list(root.iterdir()) == [archive]
    assert archive.read_bytes() == before
    assert poses[:, 0, 3].tolist() == [0., 1.]
    directory.mkdir(parents=True)
    for name, value in camera_inputs.items():
        (directory / name).write_text(json.dumps(value))
    for actual, expected in zip((matrix, distortion, poses), read_source_calibration(directory, 2, (100, 80))):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="count"):
        read_source_calibration(directory, 1, (100, 80), archive_root=root)


def test_synchronized_parameters_repeat_original_pose_indices(tmp_path: Path, camera_inputs: dict[str, Any]) -> None:
    """A longer synchronized table selects original poses without inventing frames."""
    for name, value in camera_inputs.items():
        (tmp_path / name).write_text(json.dumps(value))
    _, _, poses = read_source_calibration(tmp_path, 3, (100, 80), source_frame_indices=[0, 0, 1])
    assert poses[:, 0, 3].tolist() == [0., 0., 1.]
    with pytest.raises(ValueError, match="source indices"):
        read_source_calibration(tmp_path, 3, (100, 80), source_frame_indices=[0, 0, 2])


def test_overlapping_archives_and_changed_identity(tmp_path: Path) -> None:
    """Prefer the smaller interval, fall back on missing members, and invalidate cache."""
    directory = tmp_path / "task_327/source_parameters/episode_123/parameters/camera"
    prefix = "327/123/parameters/camera/"
    write_tar(tmp_path / "0-200.tar", {prefix + name: "wide" for name in CAMERA_FILES})
    small = tmp_path / "120-130.tar"
    write_tar(small, {prefix + name: "small" for name in CAMERA_FILES})
    assert set(read_camera_parameters(directory, tmp_path).values()) == {"small"}
    previous = small.stat()
    write_tar(small, {prefix + CAMERA_FILES[0]: "incomplete"})
    os.utime(small, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
    assert set(read_camera_parameters(directory, tmp_path).values()) == {"wide"}
    with pytest.raises(FileNotFoundError, match="complete camera"):
        read_camera_parameters(tmp_path / "task_999/source_parameters/episode_123/parameters/camera", tmp_path)


def test_duplicate_camera_member_is_rejected(tmp_path: Path) -> None:
    """Ambiguous archive records cannot silently select another camera input."""
    path = tmp_path / "100-200.tar"
    with tarfile.open(path, "w") as archive:
        for _ in range(2):
            member = tarfile.TarInfo("327/123/parameters/camera/rs_camera_info.json")
            member.size = 2
            archive.addfile(member, io.BytesIO(b"{}"))
    with pytest.raises(ValueError, match="duplicate"):
        read_camera_parameters(tmp_path / "task_327/source_parameters/episode_123/parameters/camera", tmp_path)


def test_parameter_lookup_stops_after_requested_episode(tmp_path: Path) -> None:
    """A cold lookup does not index or retain the rest of a huge mounted archive."""
    from unittest.mock import patch
    from dap.annotations.robot_camera_calibration.g1.parameters import _camera_offsets

    prefix = "327/123/parameters/camera/"
    archive_path = tmp_path / "100-200.tar"
    write_tar(archive_path, {**{prefix + name: {} for name in CAMERA_FILES},
                            "999/199/parameters/camera/unrelated.json": {}})
    original = tarfile.TarFile.next
    visited = []

    def visit(archive: tarfile.TarFile) -> tarfile.TarInfo | None:
        """Record real header iteration without replacing archive IO."""
        member = original(archive)
        if member is not None:
            visited.append(member.name)
        return member

    _camera_offsets.cache_clear()
    with patch.object(tarfile.TarFile, "next", visit):
        read_camera_parameters(tmp_path / "task_327/source_parameters/episode_123/parameters/camera", tmp_path)
    assert not any("unrelated" in name for name in visited)
    assert _camera_offsets.cache_info().currsize == 1


def test_disk_index_is_reused_after_resident_cache_clear(tmp_path: Path) -> None:
    """A new resident reads indexed earlier episodes without opening the tar parser."""
    from unittest.mock import patch
    from dap.annotations.robot_camera_calibration.g1.parameters import _camera_offsets

    archive = tmp_path / "100-200.tar"
    write_tar(archive, {f"327/{episode}/parameters/camera/{name}": episode
                        for episode in (123, 124) for name in CAMERA_FILES})
    directory = tmp_path / "task_327/source_parameters/episode_124/parameters/camera"
    assert set(read_camera_parameters(directory, tmp_path).values()) == {124}
    _camera_offsets.cache_clear()
    directory = tmp_path / "task_327/source_parameters/episode_123/parameters/camera"
    with patch.object(tarfile, "open", side_effect=AssertionError("archive rescanned")):
        assert set(read_camera_parameters(directory, tmp_path).values()) == {123}


def test_disk_cursor_resumes_without_revisiting_previous_members(tmp_path: Path) -> None:
    """Another worker continues at the saved header and retains earlier offsets."""
    from unittest.mock import patch
    from dap.annotations.robot_camera_calibration.g1.parameters import _camera_offsets

    archive = tmp_path / "100-200.tar"
    write_tar(archive, {f"327/{episode}/parameters/camera/{name}": episode
                        for episode in (123, 124) for name in CAMERA_FILES})
    directory = tmp_path / "task_327/source_parameters/episode_123/parameters/camera"
    read_camera_parameters(directory, tmp_path)
    _camera_offsets.cache_clear()
    original = tarfile.TarFile.next
    visited = []

    def visit(stream: tarfile.TarFile) -> tarfile.TarInfo | None:
        """Track headers parsed while continuing the second episode lookup."""
        member = original(stream)
        if member is not None:
            visited.append(member.name)
        return member

    directory = tmp_path / "task_327/source_parameters/episode_124/parameters/camera"
    with patch.object(tarfile.TarFile, "next", visit):
        assert set(read_camera_parameters(directory, tmp_path).values()) == {124}
    # tarfile.open reads one initial header; the saved cursor bypasses the rest.
    assert sum("/123/" in name for name in visited) <= 1
    assert any("/124/" in name for name in visited)
