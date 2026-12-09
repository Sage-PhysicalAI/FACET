"""Deterministic serialization primitives shared across pipeline domains."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any


def canonical_json(obj: Any) -> str:
    """Serialize JSON with the pipeline's canonical byte-level contract."""

    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode canonical JSON as UTF-8 without a trailing newline."""

    return canonical_json(obj).encode("utf-8")


def canonical_json_line_bytes(obj: Any) -> bytes:
    """Encode one canonical JSON value followed by a single line feed."""

    return canonical_json_bytes(obj) + b"\n"


def canonical_jsonl_bytes(rows: Iterable[Any]) -> bytes:
    """Encode values as canonical JSON Lines with a final line feed."""

    return b"".join(canonical_json_line_bytes(row) for row in rows)
