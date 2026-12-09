"""Output schemas, result sanitization, and atomic writers."""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.serialization import (
    canonical_json_bytes,
    canonical_json_line_bytes,
    canonical_jsonl_bytes,
)

OUTPUT_SCHEMA_VERSION = 9
PREFIX_FIELDS = ("episode_index", "frame_index", "stage", "signal", "dim", "event_type")


def sanitize_nonfinite(obj: Any, path: str = "") -> tuple[Any, list[str]]:
    fields: list[str] = []
    if isinstance(obj, np.generic):
        return sanitize_nonfinite(obj.item(), path)
    if isinstance(obj, np.ndarray):
        return sanitize_nonfinite(obj.tolist(), path)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None, [path]
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            sub_path = f"{path}.{key}" if path else str(key)
            cleaned, sub = sanitize_nonfinite(value, sub_path)
            out[key] = cleaned
            fields.extend(sub)
        return out, fields
    if isinstance(obj, (list, tuple)):
        out_list = []
        for i, item in enumerate(obj):
            cleaned, sub = sanitize_nonfinite(item, f"{path}[{i}]")
            out_list.append(cleaned)
            fields.extend(sub)
        return out_list, fields
    return obj, fields


def redact_persisted_text(obj: Any) -> Any:
    """Apply the single config/CLI redaction policy to every persisted string.

    Errors can be nested in stage metrics or event payloads, so redacting only
    the top-level ``error`` field is insufficient.  Non-sensitive strings are
    returned byte-for-byte unchanged.
    """
    from ..security import CREDENTIAL_KEY_RE, REDACTION_MARKER, redact_error

    if isinstance(obj, str):
        return redact_error(obj)
    if isinstance(obj, dict):
        return {
            key: (
                REDACTION_MARKER
                if CREDENTIAL_KEY_RE.search(str(key))
                else redact_persisted_text(value)
            )
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [redact_persisted_text(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(redact_persisted_text(value) for value in obj)
    return obj


def assign_event_seq(events: list[dict]) -> list[dict]:
    # Sanitize nonfinite payloads before sorting because canonical JSON rejects NaN.
    cleaned: list[dict] = []
    for event in events:
        # Video locations live in episodes.jsonl. Keep internal media resolution
        # intact, but omit the redundant event field for both shards and merges.
        payload = {k: v for k, v in event.items() if k != "video_uri"}
        row, fields = sanitize_nonfinite(redact_persisted_text(payload))
        if fields:
            row["nonfinite_fields"] = sorted(fields)
        cleaned.append(row)
    groups: dict[tuple, list[dict]] = {}
    for event in cleaned:
        key = tuple(event[f] for f in PREFIX_FIELDS)
        groups.setdefault(key, []).append(event)
    out: list[dict] = []
    for key in sorted(groups):
        bodies = sorted(
            groups[key],
            key=lambda e: canonical_json_bytes(
                {k: v for k, v in e.items() if k != "seq"}
            ),
        )
        for seq, event in enumerate(bodies):
            row = {k: v for k, v in event.items() if k != "seq"}
            row["seq"] = seq
            out.append(row)
    out.sort(key=lambda e: tuple(e[f] for f in PREFIX_FIELDS) + (e["seq"],))
    return out


def episode_row(outcome) -> dict:
    row = {
        "episode_index": outcome.episode_index,
        "status": outcome.status,
        "keep_segments": outcome.keep_segments,
        "source": dict(outcome.source),
        "video_segments": getattr(outcome, "video_segments", []),
        "preprocess": outcome.preprocess,
        "stages": outcome.stages,
        "groups": outcome.groups,
    }
    if getattr(outcome, "video_error", None):
        row["video_error"] = outcome.video_error
    if outcome.status == "failed":
        row["error"] = outcome.error or "unknown"
        row["errors"] = outcome.errors or [
            {"scope": "unknown", "error": outcome.error or "unknown"}
        ]
    cleaned, fields = sanitize_nonfinite(redact_persisted_text(row))
    if fields:
        cleaned["nonfinite_fields"] = sorted(fields)
    return cleaned


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    # A unique temporary file prevents concurrent writers from truncating one
    # another; syncing the parent makes the replacement durable.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    _atomic_write_bytes(Path(path), canonical_jsonl_bytes(rows))


def read_jsonl(path: Path) -> list[dict]:
    """Read back a file written by write_jsonl_atomic.

    Iterating the handle splits on "\\n" alone. str.splitlines() would also
    split on U+2028/U+2029/U+0085, which canonical_json writes literally
    because it encodes with ensure_ascii=False -- one such character inside an
    episode row or event message would break the line into two invalid JSON
    fragments. Lives beside the writer so reader and writer of this format
    cannot drift apart.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path: Path, obj: Any, indent: bool = True) -> None:
    if indent:
        data = (
            json.dumps(
                obj,
                sort_keys=True,
                ensure_ascii=False,
                indent=4,
                separators=(",", ": "),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    else:
        data = canonical_json_line_bytes(obj)
    _atomic_write_bytes(Path(path), data)


def summarize(episode_rows: list[dict]) -> dict:
    rows = sorted(episode_rows, key=lambda r: r["episode_index"])
    summary: dict = {
        "total": 0,
        "kept": 0,
        "filtered": 0,
        "failed": 0,
        "kept_frames": 0,
        "per_stage": {},
    }
    for row in rows:
        summary["total"] += 1
        summary[row["status"]] += 1
        summary["kept_frames"] += sum(e - s for s, e in row.get("keep_segments", []))
        for stage_name in sorted(row.get("stages", {})):
            status = row["stages"][stage_name].get("status", "unknown")
            bucket = summary["per_stage"].setdefault(stage_name, {})
            bucket[status] = bucket.get(status, 0) + 1
    return summary
