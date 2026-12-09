"""Read independently mapped data/video spans without loading model code."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dap.contracts import relative_key
from dap.storage.objects import ObjectStore

INDEX_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def validate_spans(spans: list[dict[str, Any]], length: int) -> None:
    """Require explicit, ordered, gap-free mappings covering a logical episode."""
    cursor = 0
    for span in spans:
        relative_key(span["path"])
        for name in ("start", "stop", "episode_start"):
            if isinstance(span[name], bool) or not isinstance(span[name], int):
                raise ValueError(f"Span {name} must be an integer")
        if span["start"] < 0 or span["stop"] <= span["start"] or span["episode_start"] != cursor:
            raise ValueError("Episode spans contain a gap, overlap or invalid interval")
        cursor += span["stop"] - span["start"]
    if cursor != length:
        raise ValueError(f"Episode spans cover {cursor} frames, expected {length}")


def validate_video_spans(spans: list[tuple[int, int, int]], expected_frames: int | None = None) -> None:
    """Require ordered, complete, episode-unique coverage of one physical video.

    Args:
        spans: Tuples of episode index, physical start frame and exclusive stop.
        expected_frames: Decoded frame count when it is known.
    """
    if not spans:
        raise ValueError("Video has no mapped episodes")
    cursor = 0
    seen = set()
    for episode, start, stop in spans:
        if episode in seen:
            raise ValueError(f"Video has duplicate episode {episode}")
        if start != cursor or stop <= start:
            raise ValueError(f"Video has non-contiguous coverage at frame {cursor}")
        cursor = stop
        seen.add(episode)
    if expected_frames is not None and cursor != expected_frames:
        raise ValueError(f"Mapped frame total differs from video: {cursor} != {expected_frames}")


def read_dataset(store: ObjectStore, info: dict[str, Any], *,
                 include_statistics: bool = True,
                 episode_indices: set[int] | None = None,
                 camera_names: list[str] | None = None,
                                  should_capture_episode_schemas: bool = False) -> dict[str, Any]:
    """Read standard v3 mappings or explicit custom data/video span lists.

    Custom `data/spans` and `videos/<camera>/spans` use dictionaries with
    path, start, stop and episode_start. Data start/stop are global `index`
    values; video start/stop are physical decoded frame positions.

    Args:
        store: Source dataset containing pinned metadata files.
        info: Dataset information and video/data path templates.
        include_statistics: Whether to load optional stats/* arrays.
        episode_indices: Selected episodes, or None to read all mappings.
        camera_names: Selected cameras, or None to read all video mappings.
        should_capture_episode_schemas: Capture projected Arrow schemas and source versions
            for episode input preparation, using pinned random source reads.

    Returns:
        Dataset layout with source references and the requested episode mappings.
        Explicit channel-first RGB shapes are adapted to HWC in the returned
        info without modifying the source metadata or the caller's dictionary.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    fps = float(info["fps"])
    if isinstance(info["fps"], bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Dataset fps must be positive and finite")
    cameras = sorted(key for key, feature in info["features"].items()
                     if feature.get("dtype") == "video" and ".images." in key)
    if not cameras:
        raise ValueError("Dataset has no RGB video cameras")
    if camera_names is not None:
        if set(camera_names) - set(cameras):
            raise ValueError("Unknown camera selection")
        cameras = sorted(camera_names)
    info = {**info, "features": dict(info["features"])}
    for camera in cameras:
        feature = info["features"][camera]
        shape = feature["shape"]
        names = feature.get("names")
        if names in (["channels", "height", "width"], ["channel", "height", "width"]):
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"Invalid RGB shape for {camera}")
            shape = [shape[1], shape[2], shape[0]]
            info["features"][camera] = {**feature, "shape": shape,
                                         "names": ["height", "width", names[0]]}
        if len(shape) != 3 or any(type(value) is not int for value in shape) or shape[2] != 3 or min(shape[:2]) <= 0:
            raise ValueError(f"Invalid RGB shape for {camera}")
    metadata = sorted(key for key in store.list("meta/episodes") if key.endswith(".parquet"))
    if not metadata:
        raise ValueError("Missing meta/episodes Parquet files")
    episodes = []
    seen = set()
    references = {}
    episode_metadata: dict[str, dict[str, Any]] = {}
    for key in metadata:
        reference = store.stat(key)
        references[key] = asdict(reference)
        with (store.open_reader(reference) if should_capture_episode_schemas
              else pa.BufferReader(store.read(key, reference))) as stream:
            parquet = pq.ParquetFile(stream)
            columns = None if include_statistics else [name for name in parquet.schema_arrow.names
                                                        if not name.startswith("stats/")]
            table = parquet.read(columns=columns)
        if should_capture_episode_schemas:
            episode_metadata[key] = {
                'source': asdict(reference),
                'arrow_schema': base64.b64encode(table.schema.serialize().to_pybytes()).decode('ascii'),
            }
        if episode_indices is not None:
            import pyarrow.compute as pc

            table = table.filter(pc.is_in(table["episode_index"], value_set=pa.array(sorted(episode_indices), type=pa.int64())))
        for row in table.to_pylist():
            if any(type(row[name]) is not int for name in ("episode_index", "length", "dataset_from_index", "dataset_to_index")):
                raise ValueError("Episode identifiers and ranges must be integers")
            episode = int(row["episode_index"])
            length = int(row["length"])
            first = int(row["dataset_from_index"])
            if episode < 0 or episode in seen or first < 0 or length <= 0 or int(row["dataset_to_index"]) - first != length:
                raise ValueError(f"Duplicate or invalid episode: {episode}")
            seen.add(episode)
            data_spans = row.get("data/spans") or [{
                "path": info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]),
                "start": first, "stop": first + length, "episode_start": 0,
            }]
            validate_spans(data_spans, length)
            if any(span["start"] != first + span["episode_start"] for span in data_spans):
                raise ValueError("Data spans disagree with global episode index range")
            videos = {}
            for camera in cameras:
                prefix = f"videos/{camera}"
                spans = row.get(f"{prefix}/spans")
                if spans is None:
                    start = float(row[f"{prefix}/from_timestamp"]) * fps
                    stop = float(row[f"{prefix}/to_timestamp"]) * fps
                    if (not math.isfinite(start) or not math.isfinite(stop)
                            or abs(start - round(start)) > .05 or abs(stop - round(stop)) > .05):
                        raise ValueError(f"Invalid video timestamps: episode={episode} camera={camera}")
                    spans = [{"path": info["video_path"].format(video_key=camera, chunk_index=row[f"{prefix}/chunk_index"], file_index=row[f"{prefix}/file_index"]),
                              "start": round(start), "stop": round(stop), "episode_start": 0}]
                # Physical video intervals are validated independently of the data-row count;
                # episode-indexed nodes check row alignment when they plan their tasks.
                validate_spans(spans, sum(span["stop"] - span["start"] for span in spans))
                videos[camera] = spans
            episodes.append({"episode_index": episode, "length": length, "first_index": first,
                             "data_spans": data_spans, "videos": videos, "metadata_row": row, "metadata_file": key})
    result = {"info": info, "episodes": sorted(episodes, key=lambda item: item["episode_index"]), "cameras": cameras,
              "metadata_files": metadata, "metadata_refs": references}
    if should_capture_episode_schemas:
        result['episode_metadata'] = episode_metadata
    return result


def read_episode_index(root: Path, episode: dict[str, Any], *, optional_columns: tuple[str, ...] = ()) -> Any:
    """Read validated source indices, retaining available optional state columns."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    chunks = []
    for span in episode["data_spans"]:
        parquet = pq.ParquetFile(root / span["path"])
        columns = list(INDEX_COLUMNS) + [name for name in optional_columns if name not in INDEX_COLUMNS and name in parquet.schema_arrow.names]
        table = parquet.read(columns=columns)
        selected = table.filter(pc.and_(pc.greater_equal(table["index"], span["start"]), pc.less(table["index"], span["stop"])))
        if not pa.types.is_floating(selected["timestamp"].type) or any(not pa.types.is_integer(selected[name].type) for name in INDEX_COLUMNS[1:]):
            raise ValueError("Source alignment dtypes must be float timestamps and integer indices")
        if any(value is None or not math.isfinite(value) or value < 0 for value in selected["timestamp"].to_pylist()):
            raise ValueError("Source timestamps must be nonnegative and finite")
        length = span["stop"] - span["start"]
        if (any(selected[name].null_count for name in INDEX_COLUMNS)
                or selected["index"].to_pylist() != list(range(span["start"], span["stop"]))
                or selected["episode_index"].to_pylist() != [episode["episode_index"]] * length
                or selected["frame_index"].to_pylist() != list(range(span["episode_start"], span["episode_start"] + length))):
            raise ValueError(f"Source index mapping mismatch: episode={episode['episode_index']} data={span['path']}")
        chunks.append(selected)
    return pa.concat_tables(chunks)


TASKS_METADATA = "meta/tasks.parquet"


def pin_tasks_metadata(pin: Callable[[str], dict[str, Any]]) -> tuple[str, ...]:
    """Pin the dataset's task text when it exists, so nodes may treat it as optional.

    Args:
        pin: Resolves and records the pinned reference of one dataset-relative key.

    Returns:
        The task-text metadata key, or an empty tuple for datasets without it.
    """
    try:
        pin(TASKS_METADATA)
    except FileNotFoundError:
        return ()
    return (TASKS_METADATA,)


def read_tasks(root: Path) -> dict[int, str]:
    """Read explicit task text or the named/unnamed pandas index used by LeRobot."""
    import pyarrow.parquet as pq

    path = root / TASKS_METADATA
    table = pq.ParquetFile(path).read()
    if "task_index" not in table.column_names:
        raise ValueError(f"missing task_index in {path}")
    text_column = "task"
    if text_column not in table.column_names:
        metadata = json.loads((table.schema.metadata or {}).get(b"pandas", b"{}"))
        candidates = [name for name in metadata.get("index_columns", [])
                      if isinstance(name, str) and name in table.column_names]
        if len(candidates) == 1:
            text_column = candidates[0]
        elif "__index_level_0__" in table.column_names:
            text_column = "__index_level_0__"
        else:
            raise ValueError(f"missing task text column or pandas string index in {path}")
    tasks = {}
    for row in table.to_pylist():
        index, text = row["task_index"], row[text_column]
        if type(index) is not int or index < 0 or not isinstance(text, str) or not text.strip():
            raise ValueError(f"task_index and task text must be valid non-null values in {path}")
        if index in tasks:
            raise ValueError(f"duplicate task_index {index} in {path}")
        tasks[index] = text
    return tasks
