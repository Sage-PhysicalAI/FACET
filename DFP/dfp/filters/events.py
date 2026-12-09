"""Small, shared review-event contract. Frame positions are slice-local here."""

from __future__ import annotations

import numpy as np


def number(value):
    if value is None:
        return "未提供"
    if not np.isfinite(value):
        return str(float(value))
    return format(float(value), ".9g")


def review_event(
    episode,
    stage,
    event_type,
    reason,
    *,
    start=0,
    length=None,
    signal="",
    dim=-1,
    video_key=None,
):
    return {
        "episode_index": episode.index,
        "frame_index": int(start),
        "length": int(episode.length - start if length is None else length),
        "stage": stage,
        "signal": signal,
        "dim": int(dim),
        "event_type": event_type,
        "error_reason": reason,
        "video_uri": None,
        "video_key": video_key,
        "video_time_range": None,
    }


def unavailable_event(episode, stage, result):
    """NA is reviewable evidence insufficiency, never a claimed measurement failure."""
    reason = result.metrics.get("na_reason", "unspecified")
    return review_event(
        episode,
        stage,
        "evaluation_unavailable",
        f"无法完成有效判定：{reason}；不是已确认的质量异常。",
    )
