"""Row-to-physical-frame mapping declared by the dataset's source sidecars."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dap.contracts import video_identity_matches
from dap.lerobot.reader import read_episode_index

ROW_MAPPING_FIELDS = {"version", "row", "sidecar"}
ROW_FIELDS = {"timestamp", "frame_index", "valid"}
SIDECAR_FIELDS = {"timestamp", "frame_index", "status", "confirmed", "fallback"}
FALLBACK_FIELDS = {"status", "frame_index"}


def validate_row_mapping(value: Any) -> dict[str, Any]:
    """Validate the ``source.row_mapping`` declaration of a dataset.

    Args:
        value: The ``row_mapping`` mapping of a dataset YAML, or ``None``.

    Returns:
        The normalized declaration.

    Raises:
        ValueError: A required field is missing, unknown or has the wrong type.
    """
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) != ROW_MAPPING_FIELDS:
        raise ValueError(f"row_mapping requires exactly {sorted(ROW_MAPPING_FIELDS)}")
    if not isinstance(value["version"], str) or not value["version"].strip():
        raise ValueError("row_mapping.version must be a nonempty string")

    def names(item: Any, context: str, single: bool) -> list[str]:
        if single:
            item = [item]
        if not isinstance(item, list) or not item or any(not isinstance(name, str) or not name for name in item):
            raise ValueError(f"row_mapping.{context} must name source columns")
        return item

    row = value["row"]
    if not isinstance(row, dict) or set(row) != ROW_FIELDS:
        raise ValueError(f"row_mapping.row requires exactly {sorted(ROW_FIELDS)}")
    sidecar = value["sidecar"]
    if not isinstance(sidecar, dict) or set(sidecar) - SIDECAR_FIELDS or not {"timestamp", "frame_index", "status", "confirmed"} <= set(sidecar):
        raise ValueError("row_mapping.sidecar requires timestamp, frame_index, status and confirmed")
    fallback = sidecar.get("fallback")
    if fallback is not None and (not isinstance(fallback, dict) or set(fallback) != FALLBACK_FIELDS):
        raise ValueError("row_mapping.sidecar.fallback requires exactly status and frame_index")
    return {
        "version": value["version"],
        "row": {"timestamp": names(row["timestamp"], "row.timestamp", True)[0],
                "frame_index": names(row["frame_index"], "row.frame_index", True)[0],
                "valid": names(row["valid"], "row.valid", False)},
        "sidecar": {"timestamp": names(sidecar["timestamp"], "sidecar.timestamp", True)[0],
                    "frame_index": names(sidecar["frame_index"], "sidecar.frame_index", True)[0],
                    "status": names(sidecar["status"], "sidecar.status", True)[0],
                    "confirmed": sidecar["confirmed"],
                    "fallback": None if fallback is None else {
                        "status": fallback["status"], "frame_index": names(fallback["frame_index"], "fallback.frame_index", True)[0]}},
    }


def sidecar_path(video: str) -> str:
    """Return the row-mapping sidecar that accompanies a physical video."""
    return video.removesuffix(".mp4") + ".parquet"


def preserved_columns(mapping: dict[str, Any] | None) -> tuple[str, ...]:
    """Return the data columns that describe how rows correspond to video frames."""
    if not mapping:
        return ()
    return (mapping["row"]["timestamp"], mapping["row"]["frame_index"], *mapping["row"]["valid"])


def row_mapping(work: dict[str, Any]) -> tuple[Any, list[int]]:
    """Join integer source timestamps to one pinned camera's physical frames.

    Payloads are kept on invalid rows when their mapping can be established. The
    fallback link is restricted to rows whose validity flags are not all true and
    to a unique candidate source frame; it never proves usable coverage.

    Args:
        work: A task carrying ``row_mapping``, ``local_source``, ``files`` or
            ``source_versions``, and one episode with its camera.

    Returns:
        The episode's index rows with the declared columns, and for every row
        the ordinal of its physical frame inside the episode's video spans.

    Raises:
        ValueError: A declared column is missing or mistyped, a sidecar does not
            identify the pinned video, or a row has no unique physical frame.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    mapping = work["row_mapping"]
    episode = work["episodes"][0]
    root = Path(work["local_source"])
    timestamp, source_index, valid = (mapping["row"][name] for name in ("timestamp", "frame_index", "valid"))
    source = read_episode_index(root, episode, optional_columns=preserved_columns(mapping))
    if not {timestamp, source_index, *valid} <= set(source.column_names):
        raise ValueError(f"Source rows lack the declared row-mapping columns: {preserved_columns(mapping)}")
    if not pa.types.is_integer(source[timestamp].type) or source[timestamp].null_count:
        raise ValueError("Row-mapping source timestamps must be non-null integers")
    if (not pa.types.is_integer(source[source_index].type) or source[source_index].null_count
            or any(not pa.types.is_boolean(source[name].type) or source[name].null_count for name in valid)):
        raise ValueError("Row-mapping source indices must be integers and validity flags booleans, all non-null")
    version = mapping["version"].encode()
    for span in episode["data_spans"]:
        if (pq.ParquetFile(root / span["path"]).schema_arrow.metadata or {}).get(b"sync_version") != version:
            raise ValueError(f"Source data does not carry the declared row-mapping version: {mapping['version']}")
    sidecar = mapping["sidecar"]
    fallback = sidecar["fallback"]
    lookup: dict[int, list[int]] = {}
    candidates: dict[int, list[int]] = {}
    offset = 0
    for span in episode["videos"][work["camera"]]:
        table = pq.ParquetFile(root / sidecar_path(span["path"])).read()
        metadata = table.schema.metadata or {}
        identity = json.loads(metadata.get(b"output_identity", b"{}"))
        reference = work["files"][span["path"]] if "files" in work else work["source_versions"][span["path"]]
        if metadata.get(b"version") != version or not video_identity_matches(identity, reference):
            raise ValueError(f"Video sidecar does not carry the declared version or identify the pinned video: {span['path']}")
        rows = [row for row in table.to_pylist() if span["start"] <= row[sidecar["frame_index"]] < span["stop"]]
        if [row[sidecar["frame_index"]] for row in rows] != list(range(span["start"], span["stop"])):
            raise ValueError(f"Video sidecar does not cover its episode span: {span['path']}")
        for row in rows:
            if row["episode_index"] != episode["episode_index"]:
                raise ValueError(f"Video sidecar span belongs to another episode: {span['path']}")
            frame = offset + row[sidecar["frame_index"]] - span["start"]
            if row[sidecar["status"]] == sidecar["confirmed"] and type(row[sidecar["timestamp"]]) is int:
                lookup.setdefault(row[sidecar["timestamp"]], []).append(frame)
            elif (fallback is not None and row[sidecar["status"]] == fallback["status"]
                  and row[sidecar["timestamp"]] is None and type(row.get(fallback["frame_index"])) is int):
                candidates.setdefault(row[fallback["frame_index"]], []).append(frame)
        offset += span["stop"] - span["start"]
    frames_of: list[int] = []
    for row in source.to_pylist():
        frames = lookup.get(row[timestamp], [])
        if not frames and not all(row[name] for name in valid):
            frames = candidates.get(row[source_index], [])
        if len(frames) != 1:
            raise ValueError(f"Row-to-video mapping is missing or ambiguous: episode={episode['episode_index']} index={row['index']}")
        frames_of.append(frames[0])
    return source, frames_of


def usable_frames(work: dict[str, Any]) -> dict[str, Any]:
    """Map rows to physical video frames and mark the rows usable as observations.

    A row is usable when every declared validity flag is true. Every row keeps
    its physical frame, addressed from the start of its video file;
    ``eligible_rows`` holds the first row of each distinct usable frame.

    Args:
        work: The task description accepted by :func:`row_mapping`.

    Returns:
        ``video_frame_indices`` per row, ``eligible_rows`` and the declared
        source frame index of every row.
    """
    mapping = work["row_mapping"]
    source, ordinals = row_mapping(work)
    # Rows may share a frame; address each ordinal by the span that holds it.
    span_of = []
    offset = 0
    for span in work["episodes"][0]["videos"][work["camera"]]:
        span_of.extend([span["start"] - offset] * (span["stop"] - span["start"]))
        offset += span["stop"] - span["start"]
    physical = [ordinal + span_of[ordinal] for ordinal in ordinals]
    eligible = []
    seen = set()
    for index, row in enumerate(source.to_pylist()):
        if all(row[name] for name in mapping["row"]["valid"]) and physical[index] not in seen:
            eligible.append(index)
            seen.add(physical[index])
    indices = source[mapping["row"]["frame_index"]].to_pylist()
    if any(index < 0 for index in indices):
        raise ValueError("Source frame indices must be nonnegative")
    return {"video_frame_indices": physical, "eligible_rows": eligible, "source_frame_indices": indices}
