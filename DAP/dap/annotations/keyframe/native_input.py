"""Episode-video input; dataset source clocks are used only when publishing labels."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from dap.annotations.keyframe.episode import EpisodeInput
from dap.annotations.keyframe.video import EpisodeVideo, PyavEpisodeVideo
from dap.lerobot.reader import read_episode_index
from dap.media.input import video_uri
from dap.media.time_policy import TimePolicy

READERS = {"opencv": EpisodeVideo, "pyav": PyavEpisodeVideo}
# Without a declared policy, rows and physical frames coincide one to one.
ALIGNED = TimePolicy("timestamp", "episode_timestamp", 100_000, unit="s")


@dataclass
class NativeEpisodeInput(EpisodeInput):
    """Describe episode clips independently of action/state source timestamps."""

    camera_keys: list[str]
    time_policy: TimePolicy | None
    frame_count_source: str
    video_decoder: str
    video_lengths: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_work(cls, work: dict[str, Any]) -> NativeEpisodeInput:
        """Read episode metadata without reading numeric rows or clock sidecars."""
        base = EpisodeInput.from_work(work)
        params = work["params"]
        cameras = params.get("camera_keys") or [base.camera_key]
        for camera in cameras:
            if len(base.episode["videos"][camera]) != 1:
                raise ValueError("Native Flora requires one physical video span per camera")
        policy = TimePolicy.from_declaration(work["time_policy"]) if work.get("time_policy") else None
        lengths = container_video_lengths(base, cameras) if params["frame_count_source"] == "container" else {}
        return cls(**vars(base), camera_keys=cameras, time_policy=policy,
                   frame_count_source=params["frame_count_source"], video_decoder=params["video_decoder"],
                   video_lengths=lengths)

    @property
    def video_length(self) -> int:
        """Return physical frame count, independently of numeric row count."""
        span = self.episode['videos'][self.camera_key][0]
        return self.video_lengths.get(self.camera_key, span['stop'] - span['start'])

    @contextmanager
    def frame_source(self, image_max_width: int | None) -> Iterator[MultiViewVideo]:
        """Open configured episode clips with bounded-memory decoding."""
        with ExitStack() as stack:
            videos = {}
            for camera in self.camera_keys:
                span = self.episode['videos'][camera][0]
                length = self.video_lengths.get(camera, span['stop'] - span['start'])
                videos[camera] = stack.enter_context(READERS[self.video_decoder](
                    self.root / span['path'], length, span['start']))
            yield MultiViewVideo(self, videos)


def container_video_lengths(source: EpisodeInput, cameras: list[str]) -> dict[str, int]:
    """Bound clips by MP4 frame counts, allowing only one-frame EOF drift.

    Original planned spans stay intact for provenance and numeric inversion.
    This reads container metadata, never source clocks or neighboring episodes.
    """
    import av

    lengths = {}
    for camera in cameras:
        span = source.episode['videos'][camera][0]
        with av.open(video_uri(source.root / span['path'])) as container:
            count = container.streams.video[0].frames
        stop = min(span['stop'], count) if count else span['stop']
        if stop <= span['start'] or span['stop'] - stop > 1:
            raise ValueError(f'Video ends before its planned episode span: {camera}')
        lengths[camera] = stop - span['start']
        if stop != span['stop']:
            logger.warning('Clip stops at physical EOF episode={} camera={} planned_stop={} actual_stop={}',
                           source.episode['episode_index'], camera, span['stop'], stop)
    return lengths


def read_source_mapping(source: NativeEpisodeInput) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read output-only numeric/video clocks for datasets with independent video clocks.

    Some datasets resample video independently of action/state rows. Their labels
    need source-time inversion after both models finish. These clocks must never
    select, reject or replace model input images. Auxiliary sidecars are unused.
    """
    base = source
    policy = base.time_policy or ALIGNED
    camera = base.camera_key
    spans = base.episode['videos'][camera]
    if len(spans) != 1:
        raise ValueError('Native Flora requires one physical video span per camera')
    span = spans[0]
    if base.time_policy is None:
        if span['stop'] - span['start'] != base.episode['length']:
            raise ValueError('Rows without a time_policy require one video frame per numeric row')
        selected = [{'episode_index': base.episode['episode_index'],
                     'video_frame_index': span['start'] + index,
                     'video_timestamp': (span['start'] + index) / base.fps,
                     'episode_timestamp': index / base.fps} for index in range(base.episode['length'])]
    else:
        parquet = pq.ParquetFile(base.root / Path(span['path']).with_suffix('.parquet'))
        required = {'episode_index', 'video_frame_index', 'video_timestamp', policy.video_key}
        if policy.statuses:
            required.add('mapping_status')
        if required - set(parquet.schema_arrow.names):
            raise ValueError(f'Video sidecar missing columns: {sorted(required - set(parquet.schema_arrow.names))}')
        if any(not pa.types.is_integer(parquet.schema_arrow.field(name).type)
               for name in ('episode_index', 'video_frame_index')):
            raise ValueError('Video sidecar episode/frame identifiers must be integers')
        table = parquet.read(columns=sorted(required))
        selected = table.filter(pc.equal(table['episode_index'], base.episode['episode_index']))
        selected = selected.sort_by('video_frame_index').to_pylist()
        frame_ids = [row['video_frame_index'] for row in selected]
        expected_ids = list(range(span['start'], span['stop']))
        if frame_ids != expected_ids:
            # A clip bounded by its container may end before the sidecar's final
            # index. Keep the actual source-time matches; do not synthesize an
            # index or fill the numeric label gap.
            if base.frame_count_source != 'container' or not frame_ids or frame_ids != expected_ids[:-1]:
                raise ValueError(f'Video sidecar does not match episode span: {camera}')
            logger.warning('Video mapping has no final video index episode={} camera={} frame={}',
                           base.episode['episode_index'], camera, span['stop'] - 1)
        if any(not isinstance(row['video_timestamp'], (float, int)) or
               not np.isfinite(row['video_timestamp']) or
               abs(row['video_timestamp'] - row['video_frame_index'] / base.fps) > .001
               for row in selected):
            raise ValueError('Native Flora currently requires CFR video PTS matching metadata FPS')
    columns = tuple(key for key in (policy.numeric_key, *policy.fallback_keys) if key)
    numeric = read_episode_index(base.root, base.episode, optional_columns=columns)
    if policy.numeric_key and policy.numeric_key not in numeric.column_names:
        raise ValueError(f'Numeric source clock is missing: {policy.numeric_key}')
    if policy.fallback_keys and set(policy.fallback_keys) - set(numeric.column_names):
        raise ValueError('Numeric fallback source clock columns are missing')
    if base.time_policy is None and any(abs(row['timestamp'] - row['frame_index'] / base.fps) > .0001
                                        for row in numeric.to_pylist()):
        raise ValueError('Rows without a time_policy require a regular numeric timestamp grid')
    return numeric.to_pylist(), selected


class MultiViewVideo:
    """Compose views at the same episode-relative CFR video time."""

    def __init__(self, source: NativeEpisodeInput, videos: dict[str, EpisodeVideo]) -> None:
        """Keep bounded decoders; raw capture clocks do not gate video input."""
        self.source = source
        self.videos = videos
        self.has_missing_views = any(len(video) < source.video_length for video in videos.values())

    def write_alignment_audit(self, path: Path) -> None:
        """Record clip coordinates and genuine auxiliary clip coverage gaps."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            'policy': 'episode_clip_cfr', 'fps': self.source.fps,
            'videos': self.source.episode['videos'],
            **({'physical_video_lengths': self.source.video_lengths} if self.source.video_lengths else {}),
            'time_basis': 'episode-relative video time; source clocks are output-only',
            'unavailable_frames_by_camera': {
                camera: max(0, len(self) - len(self.videos[camera]))
                for camera in self.source.camera_keys[1:]},
        }, indent=2))

    def __len__(self) -> int:
        """Return primary episode video frame count."""
        return self.source.video_length

    def __getitem__(self, index: int) -> np.ndarray:
        """Decode episode-local frames using each camera's own physical offset."""
        source = self.source
        main = self.videos[source.camera_key][index]
        if len(source.camera_keys) == 1:
            return main
        panels = [main]
        for camera in source.camera_keys[1:]:
            if index < len(self.videos[camera]):
                panels.append(self.videos[camera][index])
            else:
                panel = np.zeros_like(main)
                cv2.putText(panel, 'VIEW UNAVAILABLE', (8, max(16, panel.shape[0] // 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                panels.append(panel)
        height, width = main.shape[:2]
        canvas = np.zeros((height * 3, width * 2, 3), dtype=np.uint8)
        for panel, left, top, panel_width, panel_height in (
                (panels[0], 0, 0, width * 2, height * 2),
                (panels[1], 0, height * 2, width, height),
                (panels[2], width, height * 2, width, height)):
            scale = min(panel_width / panel.shape[1], panel_height / panel.shape[0])
            resized = cv2.resize(panel, (max(1, round(panel.shape[1] * scale)), max(1, round(panel.shape[0] * scale))))
            y = top + (panel_height - resized.shape[0]) // 2
            x = left + (panel_width - resized.shape[1]) // 2
            canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        return canvas
