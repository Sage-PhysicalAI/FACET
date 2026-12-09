from __future__ import annotations

from bisect import bisect_left
from contextlib import ExitStack
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path

import av
import numpy as np
from av.video.frame import VideoFrame
from av.video.stream import VideoStream
from dap.annotations.visual_features.constants import MICROSECONDS_PER_SECOND
from dap.annotations.visual_features.records import DecodedFrame, FrameRequest, MediaSamplePlan


@dataclass(slots=True)
class _Candidate:
    """A decoded video frame with its timestamp and optional cached RGB pixels."""

    frame: VideoFrame
    frame_index: int
    timestamp_us: int
    rgb: np.ndarray | None = None


def decode_plan(plan: MediaSamplePlan, *, source_fps: float | None = None) -> Iterator[DecodedFrame]:
    """Seek before the first request and decode using original presentation times.

    Args:
        plan: Ordered requests with physical source times and logical row identity.
        source_fps: Dataset's physical video clock. Matching constant-rate MP4s
            use container seeking without scanning packets. Other streams retain
            the indexed or sequential path, including variable-rate inputs.

    Yields:
        Selected images with original source timestamps and absolute video ordinals.

    Raises:
        ValueError: The video, requested clock or decoded frame timing is invalid.
    """

    if source_fps is not None and (not math.isfinite(source_fps) or source_fps <= 0):
        raise ValueError("source_fps must be finite and positive")
    media, requests = plan.media, plan.requests
    from dap.media.input import video_input, video_uri

    prepared = video_input(media.path)
    with ExitStack() as resources:
        container = resources.enter_context(av.open(video_uri(media.path), mode="r"))
        if not container.streams.video:
            raise ValueError(f"video has no stream: {media.path}")

        stream = container.streams.video[0]
        origin = _stream_origin(stream)
        rate = _episode_clock(stream, source_fps) if origin is not None else None
        if prepared is not None and rate is None:
            raise ValueError(f"Episode input requires a matching video clock; full scans are disabled: {media.path}")
        timestamps: tuple[int, ...] = ()
        if origin is not None and requests[0].source_timestamp_us > 0:
            if rate is not None:
                target = origin + Fraction(requests[0].source_timestamp_us, MICROSECONDS_PER_SECOND)
                # Include the predecessor for nearest-frame selection, even
                # when the request is itself a keyframe.
                target = max(origin, target - 1 / rate)
                container.seek(int(target / stream.time_base), stream=stream, backward=True, any_frame=False)
            else:
                stat = media.path.stat()
                timestamps = _packet_timestamps(media.path, stat.st_size, stat.st_mtime_ns)
            if timestamps:
                target = origin + Fraction(requests[0].source_timestamp_us, MICROSECONDS_PER_SECOND)
                # Start before the request so nearest-frame selection still sees
                # its predecessor even when the request falls on a keyframe.
                position = max(0, bisect_left(timestamps, target / stream.time_base) - 1)
                container.seek(timestamps[position], stream=stream, backward=True, any_frame=False)
        previous: _Candidate | None = None
        request_index = 0
        last_emitted_frame_index: int | None = None

        for frame_index, frame in enumerate(container.decode(stream)):
            seconds = _frame_seconds(frame, stream)
            if seconds is None:
                continue
            if timestamps:
                pts = seconds / stream.time_base
                frame_index = bisect_left(timestamps, pts)
                if frame_index == len(timestamps) or timestamps[frame_index] != pts:
                    raise ValueError(f"decoded PTS is absent from MP4 packet index: {media.path}")
            if origin is None:
                origin = seconds

            timestamp_us = round((seconds - origin) * MICROSECONDS_PER_SECOND)
            if timestamp_us < 0:
                continue
            if prepared is not None:
                position = (seconds - origin) * rate
                if not any(start <= position < stop for start, stop in prepared["spans"]):
                    if position >= prepared["spans"][-1][1]:
                        break
                    continue

            if rate is not None:
                position = (seconds - origin) * rate
                frame_index = round(position)
                if abs(position - frame_index) > stream.time_base * rate / 2:
                    raise ValueError(f"decoded PTS differs from dataset video clock: {media.path}")
                if previous is not None and frame_index != previous.frame_index + 1:
                    raise ValueError(f"decoded frame gap or duplicate in episode: {media.path}")

            current = _Candidate(frame, frame_index, timestamp_us)
            if previous and current.timestamp_us < previous.timestamp_us:
                raise ValueError(f"non-monotonic video PTS: {media.path}")

            while request_index < len(requests):
                request = requests[request_index]
                if request.source_timestamp_us > current.timestamp_us:
                    break

                candidate = _nearest(previous, current, request)

                if candidate.frame_index != last_emitted_frame_index:
                    yield _decoded_frame(request, candidate)
                    last_emitted_frame_index = candidate.frame_index

                request_index += 1

            previous = current
            if request_index == len(requests):
                return

        if previous is None:
            raise ValueError(f"video contains no frames: {media.path}")
        # Do not extend a truncated video to the duration declared by metadata.
        time_base = previous.frame.time_base or stream.time_base
        duration_us = (
            round(previous.frame.duration * time_base * MICROSECONDS_PER_SECOND)
            if previous.frame.duration and time_base is not None
            else 0
        )
        content_end_us = previous.timestamp_us + duration_us
        for request in requests[request_index:]:
            if request.source_timestamp_us >= content_end_us:
                break
            candidate = _nearest(None, previous, request)

            if candidate.frame_index != last_emitted_frame_index:
                yield _decoded_frame(request, candidate)
                last_emitted_frame_index = candidate.frame_index


def _episode_clock(stream: VideoStream, source_fps: float | None) -> Fraction | None:
    """Use the dataset clock only when container rate and duration agree.

    Decoded timestamps and consecutive frame positions are checked separately
    within the selected span. No full-file constant-rate validation is implied.
    """
    if source_fps is None or not stream.time_base or not stream.frames or stream.duration is None:
        return None
    rate = Fraction(str(source_fps))
    if stream.average_rate != rate or stream.base_rate != rate:
        return None
    if abs(stream.duration * stream.time_base - stream.frames / rate) > stream.time_base:
        return None
    return rate


@lru_cache(maxsize=4)
def _packet_timestamps(path: Path, size: int, mtime_ns: int) -> tuple[int, ...]:
    """Cache presentation ordinals for MP4 codecs with one frame per access unit.

    Compressed packets are scanned once; no pixels are decoded. File size and
    modification time bind the bounded worker-local cache to the local artifact.
    Missing, duplicate or inconsistent timestamps disable seeking.
    """
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        if ("mp4" not in container.format.name.split(",")
                or stream.codec_context.name not in {"h264", "hevc", "mpeg4"}
                or not stream.frames):
            return ()
        timestamps = []
        for packet in container.demux(stream):
            if not packet.size:
                continue
            if packet.pts is None:
                return ()
            timestamps.append(packet.pts)
        if len(timestamps) != stream.frames or len(set(timestamps)) != len(timestamps):
            return ()
        return tuple(sorted(timestamps))


def _nearest(
    previous: _Candidate | None,
    current: _Candidate,
    request: FrameRequest,
) -> _Candidate:
    """Choose the nearest candidate inside the requested episode interval."""

    candidates = [
        candidate
        for candidate in (previous, current)
        if candidate is not None
        and request.source_start_timestamp_us
        <= candidate.timestamp_us
        < request.source_end_timestamp_us
    ]
    if not candidates:
        raise ValueError(f"no frame inside episode: {request.sample_id}")
    return min(
        candidates,
        key=lambda item: (
            abs(item.timestamp_us - request.source_timestamp_us),
            item.timestamp_us,
        ),
    )


def _decoded_frame(request: FrameRequest, candidate: _Candidate) -> DecodedFrame:
    """Attach a decoded candidate to its request and materialize RGB pixels."""

    if candidate.rgb is None:
        candidate.rgb = _rgb(candidate.frame)

    return DecodedFrame(
        request=request,
        actual_timestamp_us=(
            candidate.timestamp_us - request.source_start_timestamp_us
        ),
        actual_source_timestamp_us=candidate.timestamp_us,
        video_frame_index=candidate.frame_index,
        source_width=candidate.rgb.shape[1],
        source_height=candidate.rgb.shape[0],
        rgb=candidate.rgb,
    )


def _rgb(frame: VideoFrame) -> np.ndarray:
    """Convert a video frame to contiguous RGB and apply supported rotation."""

    rgb = frame.to_ndarray(format="rgb24")
    rotation = int(round(getattr(frame, "rotation", 0) or 0))
    if rotation % 90:
        raise ValueError(f"unsupported rotation: {rotation}")
    if rotation:
        rgb = np.rot90(rgb, k=-rotation // 90)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _stream_origin(stream: VideoStream) -> Fraction | None:
    """Return the stream start time in seconds when timing metadata is present."""

    if stream.start_time is None or stream.time_base is None:
        return None
    return stream.start_time * stream.time_base


def _frame_seconds(
    frame: VideoFrame,
    stream: VideoStream,
) -> Fraction | None:
    """Return frame presentation time in seconds using the available time base."""

    time_base = frame.time_base or stream.time_base
    if frame.pts is None or time_base is None:
        return None
    return frame.pts * time_base
