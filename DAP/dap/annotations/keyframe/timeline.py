"""Invert source-time video matches into sparse numeric subtask intervals."""
from __future__ import annotations

from typing import Any

from dap.media.time_policy import TimePolicy, VideoMatcher


def numeric_subtasks(numeric: list[dict[str, Any]], video: list[dict[str, Any]],
                     segments: list[dict[str, Any]], policy: TimePolicy,
                     episode_index: int, video_start: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Invert numeric-to-video matches, preserving holes and half-open endpoints.

    Segment bounds are inclusive physical-video ordinals relative to video_start.
    Published bounds are episode-local numeric frame_index, with end exclusive.
    """
    matcher = VideoMatcher(video, policy)
    owners = {}
    for event, segment in enumerate(segments):
        for index in range(segment['start_frame'] + video_start, segment['end_frame'] + video_start + 1):
            if index in owners:
                raise ValueError('Overlapping Flora intervals cannot be published')
            owners[index] = event
    records, audit = [], []
    previous_event = None
    for row in numeric:
        match, error = matcher.match(policy.queries(row))
        frame = row['frame_index']
        event = owners.get(match['video_frame_index']) if match else None
        audit.append({'frame_index': frame, 'video_frame_index': match['video_frame_index'] if match else None,
                      'video_timestamp': match['video_timestamp'] if match else None,
                      'queries_ns': policy.queries(row),
                      'matched_source_ns': policy.nanoseconds(match[policy.video_key]) if match else None, 'error_ns': error, 'annotation_id': event,
                      'status': 'matched' if event is not None else 'unmatched'})
        if event is None:
            previous_event = None
            continue
        if records and previous_event == event and records[-1]['end_frame'] == frame:
            records[-1]['end_frame'] = frame + 1
        else:
            records.append({'episode_index': episode_index, 'subtask_index': len(records),
                            'label': segments[event]['name'], 'start_frame': frame, 'end_frame': frame + 1})
        previous_event = event
    if not records:
        raise ValueError('No numeric frames match captioned video intervals')
    return records, audit
