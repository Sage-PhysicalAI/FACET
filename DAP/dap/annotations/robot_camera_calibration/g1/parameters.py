"""Read episode camera JSON from a directory or mounted, uncompressed tar files."""

from __future__ import annotations

import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tempfile
import tarfile
import time
from typing import Any

from loguru import logger

CAMERA_FILES = ("head_intrinsic_params.json", "head_extrinsic_params_aligned.json", "rs_camera_info.json")
SUBSTITUTION_FILE = "initialization_substitution.json"


def read_initialization_substitution(directory: Path) -> dict[str, Any] | None:
    """Read an explicitly recorded neighboring-episode initialization prior.

    The copied donor sequence is not a frame-aligned measurement of the target.
    Only its first transform may initialize the target's calibration.
    """
    path = directory / SUBSTITUTION_FILE
    if not path.exists():
        return None
    record = json.loads(path.read_bytes())
    task = directory.parents[3].name.removeprefix("task_")
    episode = directory.parents[1].name.removeprefix("episode_")
    if (
        record.get("schema_version") != 1
        or record.get("usage") != "first_pose_initialization_only"
        or str(record.get("target_task")) != task
        or str(record.get("donor_task")) != task
        or str(record.get("target_source_episode_id")) != episode
        or record.get("donor_source_episode_id") == record.get("target_source_episode_id")
    ):
        raise ValueError("Invalid neighboring-episode initialization provenance")
    checksum = hashlib.sha256((directory / CAMERA_FILES[1]).read_bytes()).hexdigest()
    if checksum != record.get("donor_sha256"):
        raise ValueError("Substituted initialization prior checksum mismatch")
    return record


@lru_cache(maxsize=128)
def _camera_offsets(path: Path, size: int, mtime_ns: int, prefix: str) -> dict[str, tuple[int, int]]:
    """Locate only the assigned episode and stop once its camera inputs are found.

    Save encountered camera offsets and the scan cursor on local disk so other
    workers never rescan the same archive prefix. File identity changes select
    a fresh index; the in-process cache retains only three offsets per episode.
    """
    identity = hashlib.sha256(f"{path.resolve()}:{size}:{mtime_ns}".encode()).hexdigest()
    cache_root = Path(tempfile.gettempdir()) / "dap-g1-camera-index"
    cache_root.mkdir(parents=True, exist_ok=True)
    # All resident processes on this host share the cursor and disk index.
    with (cache_root / f"{identity}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with sqlite3.connect(cache_root / f"{identity}.sqlite3") as database:
            database.execute("CREATE TABLE IF NOT EXISTS members (name TEXT PRIMARY KEY, offset INTEGER, size INTEGER)")
            database.execute("CREATE TABLE IF NOT EXISTS cursor (id INTEGER PRIMARY KEY, offset INTEGER, complete INTEGER)")
            database.execute("INSERT OR IGNORE INTO cursor VALUES (1, 0, 0)")
            offsets = _indexed_offsets(database, prefix)
            cursor, complete = database.execute("SELECT offset, complete FROM cursor WHERE id=1").fetchone()
            if len(offsets) == len(CAMERA_FILES) or complete:
                return offsets
            with tarfile.open(path, mode="r:") as archive:
                if cursor:
                    archive.firstmember = None
                    archive.members.clear()
                    archive.offset = cursor
                    archive.fileobj.seek(cursor)
                for count, member in enumerate(archive, start=1):
                    name = PurePosixPath(member.name).as_posix()
                    archive.members.clear()
                    if name.endswith(tuple("/parameters/camera/" + filename for filename in CAMERA_FILES)):
                        if not member.isfile():
                            raise ValueError(f"Invalid camera member in {path}: {name}")
                        try:
                            database.execute("INSERT INTO members VALUES (?, ?, ?)",
                                             (name, member.offset_data, member.size))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"Invalid or duplicate camera member in {path}: {name}") from exc
                        if name.startswith(prefix):
                            offsets[name] = (member.offset_data, member.size)
                    database.execute("UPDATE cursor SET offset=? WHERE id=1", (archive.offset,))
                    if len(offsets) == len(CAMERA_FILES):
                        break
                    if count % 1000 == 0:
                        database.commit()
                else:
                    database.execute("UPDATE cursor SET complete=1 WHERE id=1")
            return offsets


def _indexed_offsets(database: sqlite3.Connection, prefix: str) -> dict[str, tuple[int, int]]:
    """Read the three exact member offsets from the shared disk index."""
    offsets = {}
    for filename in CAMERA_FILES:
        name = prefix + filename
        row = database.execute("SELECT offset, size FROM members WHERE name=?", (name,)).fetchone()
        if row is not None:
            offsets[name] = (row[0], row[1])
    return offsets


def read_camera_parameters(directory: Path, archive_root: Path | None = None) -> dict[str, Any]:
    """Read the three head camera inputs without extracting archive members.

    Args:
        directory: Original task_N/source_parameters/episode_N/parameters/camera path.
        archive_root: Mounted directory containing episode-range .tar files. When
            omitted, read the existing unpacked directory contract.

    Returns:
        JSON values keyed by the three required filenames.

    Raises:
        ValueError: Source identity or archive members are malformed.
        FileNotFoundError: No archive contains all required episode camera inputs.
    """
    if archive_root is None:
        return {name: json.loads((directory / name).read_bytes()) for name in CAMERA_FILES}
    task = re.fullmatch(r"task_(\d+)", directory.parents[3].name)
    episode = re.fullmatch(r"episode_(\d+)", directory.parents[1].name)
    if task is None or episode is None:
        raise ValueError("Archive camera parameters require task and original episode identity")
    source_id = int(episode[1])
    candidates = []
    for path in archive_root.glob("*.tar"):
        match = re.fullmatch(r"(\d+)-(\d+)\.tar", path.name)
        if match and int(match[1]) <= source_id <= int(match[2]):
            candidates.append((int(match[2]) - int(match[1]), path))
    prefix = f"{task[1]}/{source_id}/parameters/camera/"
    for _, path in sorted(candidates):
        started = time.monotonic()
        identity = path.stat()
        offsets = _camera_offsets(path, identity.st_size, identity.st_mtime_ns, prefix)
        logger.info("Camera parameter lookup archive={} episode={} members={} seconds={:.3f}",
                    path.name, source_id, len(offsets), time.monotonic() - started)
        if not all(prefix + name in offsets for name in CAMERA_FILES):
            continue
        values = {}
        with path.open("rb") as stream:
            for name in CAMERA_FILES:
                offset, size = offsets[prefix + name]
                stream.seek(offset)
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError(f"Truncated camera parameters in {path}: {prefix + name}")
                values[name] = json.loads(data)
        return values
    raise FileNotFoundError(f"No complete camera parameters for {prefix} in {archive_root}")
