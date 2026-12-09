from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from enum import Enum
from pathlib import Path, PurePosixPath

from dap.annotations.visual_features.constants import SAMPLE_ID_VERSION

_DATASET_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class MediaType(str, Enum):
    """Supported LeRobot source-media category."""

    VIDEO = "video"


def validate_dataset_id(value: str) -> str:
    """Validate a stable, path-safe dataset namespace."""

    if not isinstance(value, str):
        raise TypeError("dataset_id must be a string")
    if _DATASET_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "dataset_id must contain 1-128 ASCII letters, "
            "digits, dots, underscores, or hyphens"
        )

    return value


def normalize_source_relpath(value: str | Path) -> str:
    """Return a stable POSIX-style relative path."""

    text = unicodedata.normalize(
        "NFC",
        str(value).replace("\\", "/"),
    )
    path = PurePosixPath(text)

    if path.is_absolute():
        raise ValueError("source path must be relative")
    if ".." in path.parts:
        raise ValueError("source path must not contain parent traversal")

    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise ValueError("source path must not be empty")

    return normalized


def make_media_id(
    dataset_id: str,
    source_relpath: str | Path,
    media_type: MediaType,
) -> str:
    """Create a deterministic identifier for source media."""

    validated_dataset_id = validate_dataset_id(dataset_id)
    normalized = normalize_source_relpath(source_relpath)
    return _make_identifier(
        "vid",
        validated_dataset_id,
        media_type.value,
        normalized,
    )


def make_video_sample_id(
    media_id: str,
    source_timestamp_us: int,
    *,
    sample_id_version: str = SAMPLE_ID_VERSION,
) -> str:
    """Create an ID from a physical source timestamp."""

    if not media_id.startswith("vid_"):
        raise ValueError("video sample requires a video media_id")
    if isinstance(source_timestamp_us, bool) or not isinstance(
        source_timestamp_us, int
    ):
        raise TypeError("source_timestamp_us must be an integer")
    if source_timestamp_us < 0:
        raise ValueError("source_timestamp_us must not be negative")

    return _make_identifier(
        "frm",
        _validate_sample_id_version(sample_id_version),
        media_id,
        source_timestamp_us,
    )


def _validate_sample_id_version(value: str) -> str:
    """Validate the version namespace used in sample identifiers."""

    if not isinstance(value, str):
        raise TypeError("sample_id_version must be a string")
    if not value.strip():
        raise ValueError("sample_id_version must not be empty")

    return value


def _make_identifier(prefix: str, *parts: object) -> str:
    """Hash structured identity components without ambiguity."""

    payload = json.dumps(
        [prefix, *parts],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    return f"{prefix}_{digest}"
