"""Attach review addresses without downloading or decoding video objects."""

from __future__ import annotations

import numpy as np

from ..storage import join_root_uri


def attach_review_media(events, episode, media, default_key=None):
    # Resolve once per camera / episode, even for thousands of signal events.
    resolved = {}
    for event in events:
        event.setdefault("video_uri", None)
        event.setdefault("video_time_range", None)
        key = event.get("video_key") or default_key
        event["video_key"] = key
        if key is None or media is None:
            event[
                "error_reason"
            ] += " 视频定位不可用：未配置复核视角或未提供媒体上下文。"
            continue
        if key not in resolved:
            try:
                ref, times = media.times(episode, key)
                resolved[key] = (join_root_uri(media.root_uri, ref.relpath), times)
            except Exception as error:
                # Review metadata must not change filtering decisions. Persisted
                # messages go through the same credential redaction as all output.
                resolved[key] = f"{type(error).__name__}: {error}"
        value = resolved[key]
        if isinstance(value, str):
            event["error_reason"] += f" 视频定位不可用：{value}"
            continue
        uri, times = value
        start = event["frame_index"]
        last = start + event.get("length", 1) - 1
        if not 0 <= start <= last < len(times):
            event["error_reason"] += " 视频定位不可用：帧范围超出原始时间索引。"
            continue
        bounds = [float(times[start]), float(times[last])]
        if not np.isfinite(bounds).all() or bounds[0] < 0 or bounds[1] < bounds[0]:
            event["error_reason"] += " 视频定位不可用：时间范围无效。"
            continue
        event["video_uri"] = uri
        event["video_time_range"] = bounds
    return events


def episode_video_segments(episode, media, video_key):
    """Full episode bounds, not the union of flagged events. End is exclusive.

    Current LeRobot scalar video indices describe one file per episode/camera.
    The list contract permits multiple source pieces without changing consumers.
    Never infer neighbouring files when source metadata is incomplete.
    """
    if media is None or not video_key:
        return [], "未配置复核视频视角或媒体上下文"
    try:
        ref, times = media.times(episode, video_key)
        if not len(times):
            raise ValueError("empty episode timestamps")
        start = float(times[0])
        end = ref.to_timestamp
        if end is None:
            raise ValueError("missing exclusive video to_timestamp")
        end = float(end)
        if not np.isfinite([start, end]).all() or start < 0 or end <= float(times[-1]):
            raise ValueError("video bounds do not contain all episode timestamps")
        return [{
            "uri": join_root_uri(media.root_uri, ref.relpath),
            "frame_range": [0, episode.length],
            "time_range": [start, end],
        }], None
    except Exception as error:
        return [], f"{type(error).__name__}: {error}"
