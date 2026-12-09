"""Shared, deterministic root-to-device selection for statistics and filters."""

from dataclasses import dataclass, field
from pathlib import Path

from ..storage import is_s3_uri, canonicalize_root_uri
from ..storage.s3 import parse_storage_uri


@dataclass
class GroupingSchema:
    mode: str = "single"
    devices: list[str] = field(default_factory=list)


def validate_grouping(grouping):
    mode, devices = grouping["mode"], grouping["devices"]
    if mode not in ("single", "path_component"):
        raise ValueError("grouping.mode must be single|path_component")
    if mode == "single":
        if devices:
            raise ValueError("single grouping cannot declare devices")
        return
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("grouping.devices must be nonempty and unique")
    if any(
        not d
        or d in (".", "..")
        or any(c in d for c in "/\\:")
        or any(c.isspace() for c in d)
        for d in devices
    ):
        raise ValueError("device names must be single path components")


def select_group(root_uri, grouping):
    validate_grouping(grouping)
    if grouping["mode"] == "single":
        return "default"
    root = canonicalize_root_uri(root_uri)
    # Match the object prefix, never the bucket name or credential section.
    components = (
        set(parse_storage_uri(root)[2].split("/"))
        if is_s3_uri(root)
        else set(Path(root).parts)
    )
    matches = [name for name in grouping["devices"] if name in components]
    if len(matches) != 1:
        raise ValueError(
            f"device path must match exactly one group: {root_uri}; matches={matches}"
        )
    return matches[0]
