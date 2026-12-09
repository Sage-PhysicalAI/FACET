"""Validated, persistent worklists for collection-level processing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..io.results import write_json_atomic
from ..storage import canonicalize_root_uri, join_root_uri, validate_relpath
from ..utils.names import has_portable_dataset_component_chars
from ..utils.validation import is_strict_int, require_strict_int_at_least

WORKLIST_FORMAT_VERSION = 1

# Every directory discovery declines to enrol lands in exactly one counter, so
# a worklist always accounts for what a scan chose not to process.
SKIP_COUNTER_KEYS = (
    "skipped_v2",
    "skipped_other_versions",
    "skipped_missing_info",
    "skipped_invalid_info",
    "skipped_unportable_names",
)

_TOP_LEVEL_KEYS = {"format_version", "root_uri", "discovery", "datasets"}
_DISCOVERY_KEYS = {"discovered_v3", *SKIP_COUNTER_KEYS}
_DATASET_KEYS = {
    "index",
    "relative_path",
    "root_uri",
    "dataset_name",
    "total_episodes",
    "total_frames",
}


def dataset_name_from_relative_path(relative_path: str) -> str:
    """Return the dataset name a relative path implies: its last component."""

    return relative_path.rsplit("/", 1)[-1]


def require_replaceable(path: Path, overwrite: bool) -> None:
    """Refuse to replace an existing path unless overwriting was requested.

    ``exists()`` alone would miss a dangling symlink, whose eventual write
    would land at the symlink target instead of replacing the entry itself.
    """

    if not overwrite and (path.exists() or path.is_symlink()):
        raise FileExistsError(path)


def validate_collection_relative_path(relative_path: str) -> str:
    """Validate a portable, canonical dataset-relative path."""

    if not isinstance(relative_path, str):
        raise ValueError("collection relative path must be a string")
    validate_relpath(relative_path)
    if any(
        not has_portable_dataset_component_chars(component)
        for component in relative_path.split("/")
    ):
        raise ValueError(f"non-portable collection relative path: {relative_path!r}")
    return relative_path


def _require_exact_keys(value: Any, expected: set[str], label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"{label} keys must be exact; missing={missing}, unexpected={unexpected}"
        )
    return value


def validate_worklist(payload: object) -> dict:
    """Validate an untrusted worklist payload and return it unchanged."""

    payload = _require_exact_keys(payload, _TOP_LEVEL_KEYS, "worklist")
    version = payload["format_version"]
    # The strict-int guard is what rejects JSON ``true``, which would otherwise
    # compare equal to version 1.
    if not is_strict_int(version) or version != WORKLIST_FORMAT_VERSION:
        raise ValueError("unsupported collection worklist format version")

    root_uri = payload["root_uri"]
    if not isinstance(root_uri, str):
        raise ValueError("worklist root URI must be a string")
    if canonicalize_root_uri(root_uri) != root_uri:
        raise ValueError("worklist root URI is non-canonical; discover again")

    discovery = _require_exact_keys(payload["discovery"], _DISCOVERY_KEYS, "discovery")
    for key in sorted(_DISCOVERY_KEYS):
        require_strict_int_at_least(discovery[key], f"discovery.{key}", 0)

    datasets = payload["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("worklist datasets must be a non-empty list")
    if discovery["discovered_v3"] != len(datasets):
        raise ValueError("discovery.discovered_v3 must equal the dataset count")

    relative_paths: list[str] = []
    for position, item in enumerate(datasets):
        item = _require_exact_keys(item, _DATASET_KEYS, f"dataset at index {position}")
        require_strict_int_at_least(item["index"], f"dataset index {position}", 0)
        if item["index"] != position:
            raise ValueError("worklist dataset indices must be contiguous from zero")

        relative_path = validate_collection_relative_path(item["relative_path"])
        relative_paths.append(relative_path)
        if item["dataset_name"] != dataset_name_from_relative_path(relative_path):
            raise ValueError(f"dataset name mismatch at index {position}")
        require_strict_int_at_least(
            item["total_episodes"], f"dataset total_episodes at index {position}", 1
        )
        require_strict_int_at_least(
            item["total_frames"], f"dataset total_frames at index {position}", 0
        )

        item_root = item["root_uri"]
        if not isinstance(item_root, str):
            raise ValueError(f"dataset root URI must be a string at index {position}")
        # The join is injective for validated relative paths, so this equality
        # plus the unique-relative-path check below also rules out duplicate
        # dataset root URIs.
        if item_root != join_root_uri(root_uri, relative_path):
            raise ValueError(f"dataset root URI mismatch at index {position}")

    if relative_paths != sorted(relative_paths):
        raise ValueError("worklist datasets must be sorted by relative_path")
    if len(relative_paths) != len(set(relative_paths)):
        raise ValueError("duplicate dataset relative paths")
    return payload


def load_worklist(path: Path) -> dict:
    """Load and validate a worklist JSON document."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_worklist(payload)


def write_worklist(path: Path, payload: dict, *, overwrite: bool = False) -> None:
    """Validate and atomically persist a worklist without accidental replacement."""

    validate_worklist(payload)
    path = Path(path)
    require_replaceable(path, overwrite)
    write_json_atomic(path, payload)


def resolve_output_mapping(mirror_root: Path, relative_path: str) -> tuple[Path, str]:
    """Map a validated dataset path below an absolute mirror root safely."""

    mirror_root = Path(mirror_root)
    if not mirror_root.is_absolute():
        raise ValueError(f"mirror root must be an absolute path: {mirror_root}")
    root = mirror_root.resolve()
    relative_path = validate_collection_relative_path(relative_path)
    components = relative_path.split("/")
    name = dataset_name_from_relative_path(relative_path)
    parent = root.joinpath(*components[:-1]).resolve()
    candidate = (parent / name).resolve()
    if not parent.is_relative_to(root) or not candidate.is_relative_to(root):
        raise ValueError(f"dataset output path escapes mirror root: {relative_path!r}")
    return parent, name
