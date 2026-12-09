"""Portable name validation shared by configuration and signal domains."""

from __future__ import annotations

import re
from typing import Any

_PORTABLE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_PORTABLE_DATASET_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_.=-]+$")


def has_portable_name_chars(value: Any) -> bool:
    """Return whether a non-empty string uses the portable name character set."""

    return isinstance(value, str) and _PORTABLE_NAME_RE.fullmatch(value) is not None


def has_portable_dataset_component_chars(value: Any) -> bool:
    """Return whether a string is a safe portable dataset path component."""

    return (
        isinstance(value, str)
        and value not in (".", "..")
        and _PORTABLE_DATASET_COMPONENT_RE.fullmatch(value) is not None
    )
