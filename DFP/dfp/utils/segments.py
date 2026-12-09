"""Segment operations."""

from __future__ import annotations

import numpy as np


def true_runs(flags: np.ndarray) -> list[list[int]]:
    """Return half-open intervals for consecutive true values."""

    flags = np.asarray(flags, dtype=bool)
    segments: list[list[int]] = []
    start = None
    for index, enabled in enumerate(flags):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            segments.append([start, index])
            start = None
    if start is not None:
        segments.append([start, len(flags)])
    return segments


def flags_to_keep_segments(flags: np.ndarray) -> list[list[int]]:
    return true_runs(~np.asarray(flags, dtype=bool))


def normalize_segments(segments: list[list[int]], length: int) -> list[list[int]]:
    cleaned: list[list[int]] = []
    for seg in segments:
        start, end = int(seg[0]), int(seg[1])
        if start < 0 or end > length or start >= end:
            raise ValueError(f"invalid segment {seg!r} for length {length}")
        cleaned.append([start, end])
    cleaned.sort()
    merged: list[list[int]] = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _intersect_two(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if start < end:
            out.append([start, end])
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def intersect_many(seg_lists: list[list[list[int]]], length: int) -> list[list[int]]:
    result = [[0, length]]
    for segs in seg_lists:
        result = _intersect_two(result, normalize_segments(segs, length))
        if not result:
            return []
    return result
