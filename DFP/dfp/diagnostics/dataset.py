"""Read the video index and row timebase the FK diagnostic needs.

DatasetMeta carries neither the video path template nor the per-episode video
index, and load_meta's snapshot covers only meta/ and data/. Reading them here
keeps the run-critical reader untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Container, Mapping

import numpy as np

from ..lerobot.meta import (
    EPISODES_PREFIX,
    VIDEO_PATH_FIELDS,
    render_data_path,
    render_path_template,
)
from ..utils.validation import (
    coerce_integral_at_least,
    is_finite_number,
    is_strict_int_at_least,
)

# Column-name fallbacks, in the order the upstream LeRobot loader tries them.
_INDEX_PREFIXES = ("videos/{video_key}/", "video/", "")
_INDEX_COLUMNS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")


@dataclass(frozen=True)
class EpisodeVideoRef:
    """Where one episode's frames live inside a shared video file."""

    episode_index: int
    relpath: str
    from_timestamp: float
    to_timestamp: float | None


def render_video_path(
    template: str, video_key: str, chunk_index: int, file_index: int
) -> str:
    """Render and path-validate one video relpath."""
    return render_path_template(
        template,
        VIDEO_PATH_FIELDS,
        "video_path",
        video_key=video_key,
        chunk_index=chunk_index,
        file_index=file_index,
    )


def _column(table: Mapping[str, Any], video_key: str, name: str):
    for prefix in _INDEX_PREFIXES:
        key = prefix.format(video_key=video_key) + name
        if key in table:
            return table[key]
    return None


def _finite_float(value: Any, field: str) -> float:
    """Validate a parquet-sourced scalar as a finite, non-boolean number.

    Values come straight from parquet with no dtype guarantee, so a corrupt
    shard can carry NaN or Infinity; both must be rejected before any cast,
    with a message naming the field.
    """
    if not is_finite_number(value):
        raise ValueError(f"{field} must be a finite number, got {value!r}")
    return float(value)


def read_video_index(
    storage: Any,
    info: Mapping[str, Any],
    video_key: str,
    wanted: Container[int] | None = None,
) -> dict[int, EpisodeVideoRef]:
    """Map episode index to its video file and offset inside that file.

    Only ``wanted`` episodes are materialized when given: a diagnostic run
    renders a handful of episodes, while the index covers every episode in the
    dataset, which for a 100k-episode dataset is the difference between a few
    entries and a few hundred thousand.
    """
    template = info.get("video_path")
    if not isinstance(template, str) or not template:
        raise ValueError("info.json has no video_path template")
    chunks_size = info.get("chunks_size")
    if not is_strict_int_at_least(chunks_size, 1):
        raise ValueError(
            f"info.json chunks_size must be a positive integer, got {chunks_size!r}"
        )

    out: dict[int, EpisodeVideoRef] = {}
    relpaths = sorted(
        obj.relpath
        for obj in storage.list_objects(EPISODES_PREFIX)
        if obj.relpath.endswith(".parquet")
    )
    if not relpaths:
        raise ValueError(f"no episode metadata found under {EPISODES_PREFIX}")
    # meta/episodes/*.parquet also carries a per-feature stats block; naming the
    # columns keeps that out of the decode, which dominates the read on a large
    # dataset. Every index column is optional -- read_video_index falls back to
    # chunks_size arithmetic and a zero offset -- so none may be required here.
    columns = [
        prefix.format(video_key=video_key) + name
        for prefix in _INDEX_PREFIXES
        for name in _INDEX_COLUMNS
    ]
    for relpath in relpaths:
        table = storage.read_parquet(
            relpath, columns=[], optional_columns=["episode_index", *columns]
        ).to_pydict()
        if "episode_index" not in table:
            raise ValueError(f"{relpath}: missing episode_index column")
        chunk_col = _column(table, video_key, "chunk_index")
        file_col = _column(table, video_key, "file_index")
        from_col = _column(table, video_key, "from_timestamp")
        to_col = _column(table, video_key, "to_timestamp")
        for position, raw_index in enumerate(table["episode_index"]):
            prefix = f"{relpath} row {position}"
            # Parquet values arrive with no dtype guarantee, so every cast
            # from raw table data goes through a guard that names the
            # offending column instead of a bare int()/float() that can
            # raise an unlabeled ValueError (NaN) or OverflowError (Infinity).
            index = coerce_integral_at_least(
                raw_index, f"{prefix} episode_index", minimum=0
            )
            if wanted is not None and index not in wanted:
                continue
            chunk = (
                coerce_integral_at_least(
                    chunk_col[position], f"{prefix} chunk_index", minimum=0
                )
                if chunk_col is not None
                else index // chunks_size
            )
            file_index = (
                coerce_integral_at_least(
                    file_col[position], f"{prefix} file_index", minimum=0
                )
                if file_col is not None
                else index % chunks_size
            )
            from_timestamp = (
                _finite_float(from_col[position], f"{prefix} from_timestamp")
                if from_col is not None
                else 0.0
            )
            to_timestamp = (
                _finite_float(to_col[position], f"{prefix} to_timestamp")
                if to_col is not None and to_col[position] is not None
                else None
            )
            if index in out:
                raise ValueError(f"duplicate episode video index {index}: explicit cross-file mapping required")
            out[index] = EpisodeVideoRef(
                episode_index=index,
                relpath=render_video_path(template, video_key, chunk, file_index),
                from_timestamp=from_timestamp,
                to_timestamp=to_timestamp,
            )
    return out


def _validate_monotonic_finite(values: np.ndarray, relpath: str, column: str) -> None:
    """Reject a non-finite or out-of-order row-time column, naming the value.

    A corrupt row-time column silently produces a NaN or reordered query time
    downstream: decode_frames' cursor advances only when a target is strictly
    exceeded, which is False for NaN, so it stalls on the bad target forever
    and reports every later (perfectly good) frame as unmatched. That must be
    caught here instead, where the offending relpath and value can be named.
    """
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        index = int(bad[0])
        raise ValueError(
            f"{relpath}: {column} column must be finite, "
            f"got {values[index]!r} at row {index}"
        )
    decreasing = np.flatnonzero(np.diff(values) < 0.0)
    if decreasing.size:
        index = int(decreasing[0]) + 1
        raise ValueError(
            f"{relpath}: {column} column must be non-decreasing, "
            f"got {values[index]!r} after {values[index - 1]!r} at row {index}"
        )


def read_row_times(
    storage: Any, data_path_template: str, row: Any, fps: float
) -> tuple[np.ndarray, str]:
    """Return (row_time seconds, provenance) for one episode's rows.

    Prefers the parquet timestamp column, which is the data clock. video_fps is
    the stream's own rate and must never drive this conversion.
    """
    relpath = render_data_path(data_path_template, row.chunk_index, row.file_index)
    table = storage.read_parquet(
        relpath,
        columns=["frame_index"],
        optional_columns=["timestamp", "episode_index", "index"],
    )
    names = set(table.column_names)
    # "index" is the dataset-global row offset -- the same basis
    # dataset_from_index/dataset_to_index are expressed in -- so it takes
    # priority over episode_index, mirroring reader._episode_table. A
    # file-local np.arange(len(table)) is NOT interchangeable with it: the
    # two only coincide for the dataset's first data file.
    if "index" in names:
        idx = np.asarray(table.column("index"))
        mask = (idx >= row.dataset_from_index) & (idx < row.dataset_to_index)
    elif "episode_index" in names:
        mask = np.asarray(table.column("episode_index")) == row.episode_index
    else:
        raise ValueError(f"{relpath}: neither index nor episode_index column present")
    if int(mask.sum()) != row.length:
        raise ValueError(
            f"{relpath}: episode {row.episode_index} has {int(mask.sum())} rows, "
            f"expected {row.length}"
        )
    if "timestamp" in names:
        times = np.asarray(table.column("timestamp"), dtype=np.float64)[mask]
        _validate_monotonic_finite(times, relpath, "timestamp")
        return times, "timestamp_column"
    # frame_index gets the same finiteness/monotonicity guard as timestamp
    # above: it drives the identical downstream query-time computation, and a
    # corrupt value here is exactly as capable of stalling decode_frames.
    frames = np.asarray(table.column("frame_index"), dtype=np.float64)[mask]
    _validate_monotonic_finite(frames, relpath, "frame_index")
    return frames / float(fps), "frame_index_over_fps"
