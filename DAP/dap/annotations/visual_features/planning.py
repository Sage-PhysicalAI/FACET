"""Sample the controller's episode mappings without rediscovering the dataset."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from dap.lerobot.reader import INDEX_COLUMNS, read_episode_index, read_tasks
from dap.annotations.visual_features.constants import MICROSECONDS_PER_SECOND, SAMPLE_ID_VERSION
from dap.annotations.visual_features.identity import MediaType, make_media_id, make_video_sample_id
from dap.annotations.visual_features.records import FrameContext, FrameRequest, MediaItem, MediaSamplePlan
from dap.annotations.visual_features.sampling import build_timestamp_grid

_TIMESTAMP_TOLERANCE_SECONDS = 1e-4


@dataclass(frozen=True, slots=True)
class _FrameIndex:
    """Validated source row indices and their episode-relative timestamps."""

    timestamp_us: int
    timestamp: float
    frame_index: int
    episode_index: int
    index: int
    task_index: int


@dataclass(frozen=True, slots=True)
class _EpisodeSegment:
    """One camera episode segment with selected rows and physical video bounds."""

    episode_index: int
    camera_key: str
    video_path: Path
    source_relpath: str
    data_relpath: str
    source_start_us: int
    source_end_us: int
    frames: tuple[_FrameIndex, ...]


def build_work_plans(work: dict[str, Any], *, dataset_id: str, sample_fps: float,
                     sample_all_frames: bool = False) -> tuple[MediaSamplePlan, ...]:
    """Build source-indexed requests, optionally retaining every selected frame.

    Args:
        work: Selected episode and camera mappings from the controller.
        dataset_id: Stable dataset identity for sample identifiers.
        sample_fps: Timestamp-grid frequency when sampling is enabled.
        sample_all_frames: Retain every source row instead of using a time grid.

    Returns:
        Ordered media plans preserving source indices and timestamps.
    """
    root = Path(work["local_source"]).resolve()
    source_fps = float(work["info"]["fps"])
    camera = work["camera"]
    tasks = read_tasks(root)
    if not tasks or len(set(tasks.values())) != len(tasks):
        raise ValueError("LeRobot tasks must have unique indices and text")
    segments: dict[Path, list[_EpisodeSegment]] = defaultdict(list)
    for episode in work["episodes"]:
        if len(episode["data_spans"]) != 1 or len(episode["videos"][camera]) != 1:
            raise ValueError("Feature decoder requires one data/video span per episode")
        table = read_episode_index(root, episode)
        frames = _episode_frames(table, source_fps=source_fps, task_lookup=tasks,
                                 episode_tasks=_required_tasks(episode["metadata_row"], episode_index=episode["episode_index"]))
        selected = tuple(frames) if sample_all_frames else _sample_frames(
            frames, source_fps=source_fps, sample_fps=sample_fps)
        if work.get("row_mapping"):
            from dap.media.row_mapping import row_mapping

            _, mapping = row_mapping({**work, 'episodes': [episode]})
            mapped = []
            seen = set()
            for frame in selected:
                physical = mapping[frame.frame_index]
                if physical in seen:
                    continue
                seen.add(physical)
                # Only the decode request uses physical video time. Source
                # timestamp/frame_index/index remain in the output context.
                mapped.append(replace(frame, timestamp_us=round(physical / source_fps * MICROSECONDS_PER_SECOND)))
            if not mapped or any(left.timestamp_us >= right.timestamp_us for left, right in zip(mapped, mapped[1:])):
                raise ValueError('Mapped physical frame samples must be nonempty and ordered')
            selected = tuple(mapped)
        video = episode["videos"][camera][0]
        path = root / video["path"]
        segments[path].append(_EpisodeSegment(
            episode_index=episode["episode_index"], camera_key=camera, video_path=path,
            source_relpath=f"{work['dataset_key']}/{video['path']}",
            data_relpath=episode["data_spans"][0]["path"],
            source_start_us=round(video["start"] / source_fps * MICROSECONDS_PER_SECOND),
            source_end_us=round(video["stop"] / source_fps * MICROSECONDS_PER_SECOND),
            frames=selected,
        ))
    if not segments:
        raise ValueError("LeRobot selection produced no video plans")
    return tuple(_build_video_plan(items, dataset_id=dataset_id, sample_id_version=SAMPLE_ID_VERSION)
                 for _, items in sorted(segments.items()))


def _episode_frames(table: pa.Table, *, source_fps: float, task_lookup: dict[int, str],
                    episode_tasks: tuple[str, ...]) -> tuple[_FrameIndex, ...]:
    """Validate feature-specific time and instruction semantics on aligned rows."""
    expected_types = (pa.float32(), pa.int64(), pa.int64(), pa.int64(), pa.int64())
    for name, expected in zip(INDEX_COLUMNS, expected_types, strict=True):
        if table[name].type != expected:
            raise ValueError(f"LeRobot {name} index must use Arrow type {expected}")
    episode_index = table["episode_index"][0].as_py()
    length = table.num_rows
    frame_indices = _numpy(table, "frame_index", dtype=np.int64)
    expected_indices = _numpy(table, "index", dtype=np.int64)
    timestamps = _numpy(table, "timestamp", dtype=np.float64)
    expected_timestamps = frame_indices / source_fps
    if not np.isfinite(timestamps).all() or not np.allclose(
        timestamps,
        expected_timestamps,
        rtol=0.0,
        atol=_TIMESTAMP_TOLERANCE_SECONDS,
    ):
        raise ValueError(f"episode {episode_index} timestamp values differ")
    fps = Fraction(str(source_fps))
    timestamp_us = (
        frame_indices
        * MICROSECONDS_PER_SECOND
        * fps.denominator
        // fps.numerator
    )
    if timestamp_us[0] != 0 or np.any(np.diff(timestamp_us) <= 0):
        raise ValueError(f"episode {episode_index} timestamps must be increasing")

    task_indices = _numpy(table, "task_index", dtype=np.int64)
    unknown_tasks = set(task_indices.tolist()) - set(task_lookup)
    if unknown_tasks:
        raise ValueError(
            f"episode {episode_index} has unknown task indices {sorted(unknown_tasks)}"
        )
    resolved_tasks = {task_lookup[int(value)] for value in task_indices}
    if resolved_tasks != set(episode_tasks):
        raise ValueError(f"episode {episode_index} task_index values differ")
    return tuple(
        _FrameIndex(
            timestamp_us=int(timestamp_us[row]),
            timestamp=float(timestamps[row]),
            frame_index=int(frame_indices[row]),
            episode_index=episode_index,
            index=int(expected_indices[row]),
            task_index=int(task_indices[row]),
        )
        for row in range(length)
    )


def _sample_frames(
    frames: Sequence[_FrameIndex],
    *,
    source_fps: float,
    sample_fps: float,
) -> tuple[_FrameIndex, ...]:
    """Select distinct source frames nearest to the requested timestamp grid."""

    duration_us = round(len(frames) / source_fps * 1_000_000)
    targets = build_timestamp_grid(
        duration_us=duration_us,
        sample_fps=sample_fps,
    )
    timestamps = np.asarray(
        [frame.timestamp_us for frame in frames],
        dtype=np.int64,
    )
    selected: list[_FrameIndex] = []
    previous = -1
    for target in targets:
        right = int(np.searchsorted(timestamps, target))
        candidates = [
            index
            for index in (right - 1, right)
            if 0 <= index < len(frames)
        ]
        index = min(
            candidates,
            key=lambda value: (abs(int(timestamps[value]) - target), value),
        )
        if index != previous:
            selected.append(frames[index])
            previous = index
    if not selected:
        raise ValueError("sampling produced no LeRobot frames")
    return tuple(selected)


def _build_video_plan(
    segments: Sequence[_EpisodeSegment],
    *,
    dataset_id: str,
    sample_id_version: str,
) -> MediaSamplePlan:
    """Combine non-overlapping episode segments into ordered video requests."""

    ordered = tuple(
        sorted(
            segments,
            key=lambda item: (
                item.source_start_us,
                item.source_end_us,
                item.episode_index,
            ),
        )
    )
    first = ordered[0]
    for previous, current in zip(ordered, ordered[1:]):
        if current.video_path != first.video_path:
            raise ValueError("segments must share one physical video")
        if current.source_start_us < previous.source_end_us:
            raise ValueError("LeRobot episode video intervals overlap")
    media_id = make_media_id(dataset_id, first.source_relpath, MediaType.VIDEO)
    media = MediaItem(
        path=first.video_path,
        dataset_id=dataset_id,
        source_relpath=first.source_relpath,
        media_type=MediaType.VIDEO,
        media_id=media_id,
    )
    requests: list[FrameRequest] = []
    for segment in ordered:
        for frame in segment.frames:
            source_timestamp_us = segment.source_start_us + frame.timestamp_us
            requests.append(
                FrameRequest(
                    sample_id=make_video_sample_id(
                        media_id,
                        source_timestamp_us,
                        sample_id_version=sample_id_version,
                    ),
                    media_id=media_id,
                    dataset_id=dataset_id,
                    source_relpath=first.source_relpath,
                    media_type=MediaType.VIDEO,
                    sample_index=len(requests),
                    requested_timestamp_us=frame.timestamp_us,
                    source_timestamp_us=source_timestamp_us,
                    source_start_timestamp_us=segment.source_start_us,
                    source_end_timestamp_us=segment.source_end_us,
                    context=FrameContext(
                        data_relpath=segment.data_relpath,
                        camera_key=segment.camera_key,
                        timestamp=frame.timestamp,
                        frame_index=frame.frame_index,
                        episode_index=frame.episode_index,
                        index=frame.index,
                        task_index=frame.task_index,
                    ),
                )
            )
    return MediaSamplePlan(media, tuple(requests))


def _required_tasks(
    row: dict[str, object],
    *,
    episode_index: int,
) -> tuple[str, ...]:
    """Read unique nonempty task names associated with an episode."""

    value = row.get("tasks")
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ValueError(f"episode {episode_index} tasks must contain text")
    if len(set(value)) != len(value):
        raise ValueError(f"episode {episode_index} tasks must be unique")
    return tuple(value)


def _numpy(
    table: pa.Table,
    name: str,
    *,
    dtype: object,
) -> np.ndarray:
    """Read an Arrow table column as a NumPy array with the requested dtype."""

    return np.asarray(
        table.column(name).to_numpy(zero_copy_only=False),
        dtype=dtype,
    )
