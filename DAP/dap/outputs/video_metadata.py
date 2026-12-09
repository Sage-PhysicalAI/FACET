"""Retain source indices while publishing compact selected video timelines."""

from __future__ import annotations

from typing import Any

import pyarrow as pa


def retain_keys(info: dict[str, Any], keys: set[str]) -> None:
    """Keep the declared top-level keys of a copied dataset ``meta/info.json``."""
    for name in set(info) - keys:
        del info[name]


def selected_video_columns(
    table: pa.Table, camera: str, feature: str, episode_ids: set[int],
    artifacts: dict[str, dict[str, Any]], fps: float,
) -> pa.Table:
    """Rewrite covered episode video pointers from accepted source-frame mappings.

    Args:
        table: Source episode metadata with unchanged global data indices.
        camera: Source RGB feature.
        feature: Published video feature.
        episode_ids: Episodes with validated output for this camera.
        artifacts: Current native files and their accepted mapping metadata.
        fps: Source and output frames per second.

    Returns:
        Metadata with compact video timestamps and null uncovered pointers.
    """
    mappings: dict[int, list[dict[str, Any]]] = {}
    for artifact in artifacts.values():
        metadata = artifact.get("metadata", {})
        if metadata.get("kind") != "video" or metadata.get("camera") != camera:
            continue
        for span in metadata["frame_mapping"]:
            mappings.setdefault(span["episode_index"], []).append({
                "path": metadata["source_video"].replace(camera, feature, 1),
                "start": span["output_start"], "stop": span["output_stop"],
                "episode_start": span["episode_start"],
            })
    episodes = table["episode_index"].to_pylist()
    for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp", "spans"):
        source_column = f"videos/{camera}/{suffix}"
        if source_column not in table.column_names:
            continue
        column = table[source_column]
        values = []
        for episode, value in zip(episodes, column.to_pylist()):
            if episode not in episode_ids:
                values.append(None)
                continue
            spans = sorted(mappings[episode], key=lambda item: item["episode_start"])
            if suffix == "from_timestamp":
                value = spans[0]["start"] / fps
            elif suffix == "to_timestamp":
                value = spans[-1]["stop"] / fps
            elif suffix == "spans":
                value = spans
            values.append(value)
        target = f"videos/{feature}/{suffix}"
        array = pa.array(values, type=column.type)
        if target in table.column_names:
            table = table.set_column(table.column_names.index(target), target, array)
        else:
            table = table.append_column(target, array)
    return table
