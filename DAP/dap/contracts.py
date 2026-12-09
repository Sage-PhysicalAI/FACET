"""JSON-compatible contracts shared by the controller and model runtimes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


def canonical_json(value: object) -> bytes:
    """Serialize identity-bearing data deterministically, rejecting NaN."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value: object) -> str:
    """Return a stable identity independent of process and dictionary order."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def relative_key(value: str) -> str:
    """Validate a portable relative artifact or dataset path at the boundary."""
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Invalid relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"Invalid relative path: {value!r}")
    return value


@dataclass(frozen=True)
class ObjectRef:
    """A source object pinned to its storage identity, never a worker path."""

    key: str
    etag: str
    size: int
    version_id: str | None = None


def video_identity_matches(recorded: dict[str, Any], reference: dict[str, Any]) -> bool:
    """Match sidecar provenance under the declared immutable-video contract.

    Historical SHA/ETag references retain exact matching. New local-video
    references trust unchanged media and bind sidecars by path and byte size.
    """
    return (recorded.get('size') == reference['size']
            and recorded.get('key', reference.get('key')) == reference.get('key')
            and isinstance(recorded.get('etag'), str)
            and (reference['etag'].startswith('local-video:') or recorded['etag'] == reference['etag']))


@dataclass
class ArtifactWriter:
    """Allocate local attempt paths without granting access to published output.

    Example:
        segment = output.path("segments/episode-000001.mp4")
    """

    root: Path

    def path(self, relative: str) -> Path:
        """Create the parent directory for an attempt-local artifact."""
        path = self.root / relative_key(relative)
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Artifact path escapes the attempt directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
