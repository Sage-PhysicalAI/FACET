"""Episode selection and construction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ..storage.base import (
    DatasetChangedError,
    ObjectMissingError,
    Storage,
    StorageAuthError,
)
from ..utils.validation import is_strict_int
from .meta import DatasetMeta, EpisodeRow, render_data_path
from .signals import SignalLayout, SignalSpec, build_signal


class EpisodeReadError(Exception):
    pass


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    raw: Mapping[str, np.ndarray]
    signals: Mapping[str, np.ndarray]
    finite_mask: Mapping[str, np.ndarray]
    valid_dims: Mapping[str, np.ndarray]
    dim_names: Mapping[str, Sequence[str]]
    roles: Mapping[str, Sequence[str]]
    preprocess_metrics: dict
    fps: float
    frame_offset: int = 0
    row_times: np.ndarray | None = None
    task_indices: np.ndarray | None = None


def _episode_table(table, row: EpisodeRow):
    cols = table.column_names
    if "index" in cols:
        idx = np.asarray(table.column("index"))
        mask = (idx >= row.dataset_from_index) & (idx < row.dataset_to_index)
    else:
        mask = np.asarray(table.column("episode_index")) == row.episode_index
    sub = table.filter(np.asarray(mask))
    if sub.num_rows != row.length:
        raise EpisodeReadError(
            f"episode {row.episode_index}: rows {sub.num_rows} != length {row.length}"
        )
    frame_index = np.asarray(sub.column("frame_index"))
    if not np.array_equal(frame_index, np.arange(row.length)):
        raise EpisodeReadError(
            f"episode {row.episode_index}: frame_index not contiguous from 0"
        )
    return sub


def _column_matrix(table, key: str, length: int) -> np.ndarray:
    col = table.column(key).to_pylist()
    return np.asarray(col, dtype=np.float64).reshape(length, -1)


def _build_episode(
    *,
    index: int,
    raw_by_signal: Mapping[str, np.ndarray],
    specs: Mapping[str, SignalSpec],
    layouts: Mapping[str, SignalLayout],
    fps: float,
) -> Episode:
    if set(raw_by_signal) != set(specs) or set(specs) != set(layouts):
        raise ValueError("raw, specs, and layouts must have identical signal names")
    lengths = {np.asarray(value).shape[0] for value in raw_by_signal.values()}
    if len(lengths) != 1:
        raise ValueError("all raw signals must have the same length")
    length = lengths.pop()
    if length < 1:
        raise ValueError("episode length must be positive")

    frozen_raw: dict[str, np.ndarray] = {}
    signals: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    valids: dict[str, np.ndarray] = {}
    names: dict[str, Sequence[str]] = {}
    roles: dict[str, Sequence[str]] = {}
    preprocess: dict = {"signals": {}}
    for signal_name in sorted(specs):
        raw = np.asarray(raw_by_signal[signal_name], dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != length:
            raise ValueError(f"raw signal {signal_name!r} must be [T, D]")
        data = build_signal(raw, specs[signal_name], layouts[signal_name])
        raw.setflags(write=False)
        data.values.setflags(write=False)
        data.finite_mask.setflags(write=False)
        data.valid_dims.setflags(write=False)
        frozen_raw[signal_name] = raw
        signals[signal_name] = data.values
        masks[signal_name] = data.finite_mask
        valids[signal_name] = data.valid_dims
        names[signal_name] = tuple(layouts[signal_name].final_names)
        roles[signal_name] = tuple(layouts[signal_name].final_roles)
        preprocess["signals"][signal_name] = data.metrics
    return Episode(
        index=index,
        length=length,
        raw=MappingProxyType(frozen_raw),
        signals=MappingProxyType(signals),
        finite_mask=MappingProxyType(masks),
        valid_dims=MappingProxyType(valids),
        dim_names=MappingProxyType(names),
        roles=MappingProxyType(roles),
        preprocess_metrics=preprocess,
        fps=fps,
    )


def make_slice(
    episode: Episode,
    start: int,
    end: int,
    specs: Mapping[str, SignalSpec],
    layouts: Mapping[str, SignalLayout],
) -> Episode:
    if not is_strict_int(start) or not is_strict_int(end):
        raise TypeError("slice bounds must be strict ints")
    if start < 0 or start >= end or end > episode.length:
        raise ValueError(
            f"invalid non-empty slice [{start}, {end}) for length {episode.length}"
        )
    if start == 0 and end == episode.length:
        return episode
    raw_by_signal = {name: episode.raw[name][start:end] for name in sorted(specs)}
    sliced = _build_episode(
        index=episode.index,
        raw_by_signal=raw_by_signal,
        specs=specs,
        layouts=layouts,
        fps=episode.fps,
    )

    return replace(
        sliced,
        frame_offset=episode.frame_offset + start,
        row_times=None if episode.row_times is None else episode.row_times[start:end],
        task_indices=(
            None if episode.task_indices is None else episode.task_indices[start:end]
        ),
    )


def read_file_episodes(
    storage: Storage,
    meta: DatasetMeta,
    signal_specs: dict[str, SignalSpec],
    layouts: dict[str, SignalLayout],
    rows: list[EpisodeRow],
    *,
    with_context: bool = False,
    strict_context: bool = True,
) -> dict[int, "Episode | EpisodeReadError"]:
    out: dict[int, Episode | EpisodeReadError] = {}
    by_file: dict[tuple[int, int], list[EpisodeRow]] = {}
    for row in rows:
        by_file.setdefault((row.chunk_index, row.file_index), []).append(row)
    source_keys = sorted({s.source_key for s in signal_specs.values()})
    for (chunk, file_i), file_rows in sorted(by_file.items()):
        relpath = render_data_path(meta.data_path_template, chunk, file_i)
        if relpath not in meta.snapshot:
            raise DatasetChangedError(f"{relpath}: rendered data path not in snapshot")
        try:
            required = list(dict.fromkeys(["frame_index"] + source_keys))
            table = storage.read_parquet(
                relpath,
                columns=required,
                optional_columns=["index", "episode_index"]
                + (["timestamp", "task_index"] if with_context else []),
                expect=meta.snapshot[relpath],
            )
            available = set(table.column_names)
            missing = [k for k in source_keys if k not in available]
            if missing:
                raise EpisodeReadError(f"{relpath}: missing columns {missing}")
            if not ({"index", "episode_index"} & available):
                raise EpisodeReadError(
                    f"{relpath}: neither index nor episode_index column is present"
                )
        except EpisodeReadError as err:
            for row in file_rows:
                out[row.episode_index] = err
            continue
        except ObjectMissingError as err:
            # Storage implementations should already translate a conditional
            # read of a vanished snapshot object, but preserve the run-level
            # invariant for third-party Storage implementations too.
            raise DatasetChangedError(
                f"{relpath}: snapshot object disappeared before read"
            ) from err
        except (DatasetChangedError, StorageAuthError):
            raise
        except Exception as err:
            # A file-level failure marks only episodes stored in that file.
            wrapped = EpisodeReadError(f"{relpath}: {err}")
            for row in file_rows:
                out[row.episode_index] = wrapped
            continue
        for row in file_rows:
            try:
                sub = _episode_table(table, row)
                raw_by_signal = {
                    signal_name: _column_matrix(sub, spec.source_key, row.length)
                    for signal_name, spec in sorted(signal_specs.items())
                }
                out[row.episode_index] = _build_episode(
                    index=row.episode_index,
                    raw_by_signal=raw_by_signal,
                    specs=signal_specs,
                    layouts=layouts,
                    fps=meta.fps,
                )
                if with_context:
                    try:
                        times = (
                            np.asarray(sub.column("timestamp"), dtype=np.float64)
                            if "timestamp" in sub.column_names
                            else np.arange(row.length) / meta.fps
                        )
                        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
                            raise EpisodeReadError("invalid episode timestamp sequence")
                        times.setflags(write=False)
                        tasks = (
                            np.asarray(sub.column("task_index"))
                            if "task_index" in sub.column_names
                            else None
                        )
                        if tasks is not None:
                            tasks.setflags(write=False)
                    except (ValueError, TypeError, EpisodeReadError):
                        if strict_context:
                            raise
                        # NaN preserves "invalid" rather than inventing FPS-based
                        # timestamps. Review enrichment reports missing positioning.
                        times = np.full(row.length, np.nan)
                        times.setflags(write=False)
                        tasks = None
                    out[row.episode_index] = replace(
                        out[row.episode_index], row_times=times, task_indices=tasks
                    )
            except EpisodeReadError as err:
                out[row.episode_index] = err
            except Exception as err:
                out[row.episode_index] = EpisodeReadError(
                    f"episode {row.episode_index}: {err}"
                )
    return out
