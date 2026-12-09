"""Deterministic, backend-neutral discovery of nested LeRobot datasets."""

from __future__ import annotations

import sys
from pathlib import Path

from ..lerobot.meta import (
    INFO_PATH,
    META_DIR,
    V3_CODEBASE_MAJOR,
    codebase_version_major,
)
from ..storage import (
    ObjectMissingError,
    Storage,
    canonicalize_root_uri,
    join_root_uri,
    open_storage,
)
from ..utils.names import has_portable_dataset_component_chars
from ..utils.validation import require_strict_int_at_least
from .worklist import (
    SKIP_COUNTER_KEYS,
    WORKLIST_FORMAT_VERSION,
    dataset_name_from_relative_path,
    require_replaceable,
    write_worklist,
)

# A collection is a shallow tree of grouping directories above each dataset.
# Anything deeper is a malformed tree -- in practice a directory symlink that
# points back at one of its own ancestors, which ``list_dirs`` follows.
_MAX_COLLECTION_DEPTH = 32


def _join_relative(parent: str, child: object) -> str | None:
    """Join one traversed directory name, or None when it is not usable."""

    if not has_portable_dataset_component_chars(child):
        return None
    # The parent is empty or was built from portable components itself, so the
    # join always satisfies whole-path validation by construction.
    return f"{parent}/{child}" if parent else str(child)


def _warn(message: str) -> None:
    print(f"collection discover: {message}", file=sys.stderr, flush=True)


def _require_v3_count(info: dict, key: str, minimum: int) -> int:
    value = info.get(key)
    require_strict_int_at_least(value, key, minimum)
    return value


def _codebase_major(info: object) -> int:
    """Return the LeRobot major version an info.json payload declares.

    Raises ``ValueError`` -- path-free, because the caller owns the path -- for
    a payload no version can be read from.
    """

    if not isinstance(info, dict):
        raise ValueError("must be an object")
    major = codebase_version_major(info.get("codebase_version"))
    if major is None:
        raise ValueError("has invalid codebase_version")
    return major


def _dataset_entry(root_uri: str, relative_path: str, info: dict) -> dict:
    return {
        "relative_path": relative_path,
        "root_uri": join_root_uri(root_uri, relative_path),
        "dataset_name": dataset_name_from_relative_path(relative_path),
        "total_episodes": _require_v3_count(info, "total_episodes", 1),
        "total_frames": _require_v3_count(info, "total_frames", 0),
    }


def format_discovery_summary(discovery: dict) -> str:
    """Render the one-line scan summary a discover invocation reports."""

    skipped = sum(discovery[key] for key in SKIP_COUNTER_KEYS)
    breakdown = ", ".join(
        f"{key.removeprefix('skipped_')}={discovery[key]}" for key in SKIP_COUNTER_KEYS
    )
    return (
        f"collection discovered={discovery['discovered_v3']} "
        f"skipped={skipped} ({breakdown})"
    )


def discover_collection(root_uri: str, *, storage: Storage | None = None) -> dict:
    """Discover V3 datasets below a collection root without listing objects.

    The root is always a collection container, not a candidate dataset.  Each
    descendant is identified only by an immediate ``meta/info.json`` probe;
    once a valid LeRobot version is found, that path is a traversal boundary.

    A directory that cannot be enrolled is skipped and counted rather than
    aborting the scan, so one foreign sibling directory or one dataset that is
    still uploading cannot cost the operator every other dataset in the root.
    """

    root_uri = canonicalize_root_uri(root_uri)
    if storage is None:
        storage = open_storage(root_uri)

    discovered: list[dict] = []
    skipped = dict.fromkeys(SKIP_COUNTER_KEYS, 0)

    def visit(relative_path: str, depth: int) -> None:
        if depth > _MAX_COLLECTION_DEPTH:
            raise ValueError(
                f"{relative_path}: collection nesting exceeds "
                f"{_MAX_COLLECTION_DEPTH} levels; check for a directory "
                "symlink pointing back at one of its own ancestors"
            )
        info_path = f"{relative_path}/{INFO_PATH}"
        try:
            info = storage.get_json(info_path)
        except ObjectMissingError:
            # Only a directory without readable dataset metadata can be a
            # grouping level, so the listing is paid for those alone; a dataset
            # costs the metadata read it needs anyway and nothing more.
            descend(relative_path, depth)
            return
        try:
            major = _codebase_major(info)
            entry = (
                _dataset_entry(root_uri, relative_path, info)
                if major == V3_CODEBASE_MAJOR
                else None
            )
        except ValueError as error:
            # An info.json that is present but unusable -- an empty dataset, a
            # writer that omitted a count, a foreign JSON object -- is one
            # directory this scan declines to enrol, not a reason to lose every
            # other dataset under the root.
            skipped["skipped_invalid_info"] += 1
            _warn(f"{info_path} {error}; skipped")
            return
        if entry is not None:
            discovered.append(entry)
        elif major == 2:
            skipped["skipped_v2"] += 1
        else:
            skipped["skipped_other_versions"] += 1

    def descend(relative_path: str, depth: int) -> None:
        children = sorted(storage.list_dirs(relative_path))
        if META_DIR in children:
            # A ``meta/`` directory marks a dataset boundary even when its
            # info.json has not landed yet (a partially uploaded dataset).
            # Descending would enrol its chunk directories as collections.
            skipped["skipped_missing_info"] += 1
            _warn(f"{relative_path}: no readable {INFO_PATH}; skipped")
            return
        visit_children(relative_path, children, depth + 1)

    def visit_children(parent: str, children: list[str], depth: int) -> None:
        for child in children:
            child_path = _join_relative(parent, child)
            if child_path is None:
                skipped["skipped_unportable_names"] += 1
                _warn(
                    f"{parent or '<root>'}: directory name {child!r} is not a "
                    "portable path component; skipped"
                )
                continue
            visit(child_path, depth)

    visit_children("", sorted(storage.list_dirs("")), 1)

    if not discovered:
        raise ValueError("collection contains no LeRobot V3 datasets")

    discovered.sort(key=lambda item: item["relative_path"])
    datasets = [{"index": index, **item} for index, item in enumerate(discovered)]
    return {
        "format_version": WORKLIST_FORMAT_VERSION,
        "root_uri": root_uri,
        "discovery": {"discovered_v3": len(datasets), **skipped},
        "datasets": datasets,
    }


def discover_to_worklist(
    root_uri: str,
    output: Path,
    *,
    force: bool = False,
    storage: Storage | None = None,
) -> dict:
    """Discover a collection and atomically publish its validated worklist."""

    output = Path(output)
    # Checked again inside write_worklist; this early guard fails before the
    # whole collection is traversed.
    require_replaceable(output, force)
    payload = discover_collection(root_uri, storage=storage)
    write_worklist(output, payload, overwrite=force)
    return payload
