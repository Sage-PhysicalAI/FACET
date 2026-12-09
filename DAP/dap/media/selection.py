"""Compact selected video spans while retaining their source-frame mapping."""

from __future__ import annotations

from typing import Any


def video_frame_mapping(
    episodes: list[dict[str, Any]], camera: str, video_path: str,
) -> list[dict[str, int]]:
    """Map selected source intervals to consecutive output frame intervals.

    Args:
        episodes: Selected episodes with validated source video spans.
        camera: Source camera feature name.
        video_path: Physical source video shared by this work unit.

    Returns:
        Ordered mappings with zero-based, left-closed, right-open intervals.

    Raises:
        ValueError: Selection is empty or spans overlap or have invalid bounds.
    """
    spans = sorted(
        (span["start"], span["stop"], episode["episode_index"], span["episode_start"])
        for episode in episodes for span in episode["videos"][camera]
        if span["path"] == video_path
    )
    mapping = []
    cursor = 0
    previous_stop = 0
    for start, stop, episode_index, episode_start in spans:
        if start < previous_stop or stop <= start:
            raise ValueError("Video selection contains overlapping or invalid frame ranges")
        mapping.append(dict(episode_index=episode_index, episode_start=episode_start,
                            source_start=start, source_stop=stop,
                            output_start=cursor, output_stop=cursor + stop - start))
        cursor += stop - start
        previous_stop = stop
    if not mapping:
        raise ValueError("Video selection must contain at least one frame range")
    return mapping
