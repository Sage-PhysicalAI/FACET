"""Build work items by grouping episodes stored in the same data file."""

from __future__ import annotations

from dataclasses import dataclass

from ..lerobot.meta import DatasetMeta, EpisodeRow, render_data_path


@dataclass(frozen=True)
class WorkItem:
    file_key: tuple[int, int]
    relpath: str
    episode_rows: tuple[EpisodeRow, ...]


def build_work_items(meta: DatasetMeta) -> list[WorkItem]:
    grouped: dict[tuple[int, int], list[EpisodeRow]] = {}
    for row in meta.episodes:
        grouped.setdefault((row.chunk_index, row.file_index), []).append(row)
    items = []
    rendered_paths: dict[str, tuple[int, int]] = {}
    for key in sorted(grouped):
        relpath = render_data_path(meta.data_path_template, key[0], key[1])
        previous = rendered_paths.setdefault(relpath, key)
        if previous != key:
            raise ValueError(
                f"data_path template collision: file keys {previous} and {key} "
                f"both render to {relpath!r}"
            )
        if relpath not in meta.snapshot:
            raise ValueError(
                f"episode data path {relpath!r} is not present in dataset snapshot"
            )
        items.append(
            WorkItem(file_key=key, relpath=relpath, episode_rows=tuple(grouped[key]))
        )
    items.sort(key=lambda w: w.relpath)
    return items
