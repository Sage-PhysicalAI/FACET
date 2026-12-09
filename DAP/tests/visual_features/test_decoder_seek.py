"""Real MP4 seeking preserves sampling while avoiding prefix decoding."""

from fractions import Fraction
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import av
import numpy as np
import pytest

from dap.annotations.visual_features.decoder import decode_plan
from dap.annotations.visual_features import decoder
from dap.annotations.visual_features.identity import MediaType
from dap.annotations.visual_features.records import FrameContext, FrameRequest, MediaItem, MediaSamplePlan


@pytest.fixture(params=["cfr", "vfr", "offset", "hevc", "mpeg4"])
def video(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Encode inter-frame video with B frames and multiple keyframes."""
    path = tmp_path / "source.mp4"
    with av.open(str(path), "w") as container:
        codec = {"hevc": "libx265", "mpeg4": "mpeg4"}.get(request.param, "libx264")
        stream = container.add_stream(codec, rate=10)
        stream.width, stream.height = 32, 24
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "20", "bf": "2", "sc_threshold": "0"}
        if codec == "libx265":
            stream.options = {"x265-params": "keyint=20:min-keyint=20:scenecut=0:pools=1:frame-threads=1:log-level=error"}
        for index in range(240):
            image = np.full((24, 32, 3), index % 220, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.time_base = Fraction(1, 1000)
            frame.pts = index * 100
            if request.param == "vfr":
                frame.pts += (index // 5) * 100
            elif request.param == "offset":
                frame.pts += 5000
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def make_plan(path: Path, targets: tuple[int, ...]) -> MediaSamplePlan:
    """Build episode requests in microseconds, retaining an absolute source offset."""
    media = MediaItem(path, "fixture", "videos/source.mp4", MediaType.VIDEO, "media")
    start = targets[0]
    requests = tuple(
        FrameRequest(
            sample_id=f"sample-{index}", media_id="media", dataset_id="fixture",
            source_relpath=media.source_relpath, media_type=MediaType.VIDEO,
            sample_index=index, requested_timestamp_us=target - start,
            source_timestamp_us=target, source_start_timestamp_us=start,
            source_end_timestamp_us=targets[-1] + 500_000,
            context=FrameContext("data/file.parquet", "observation.images.top",
                                 (target - start) / 1_000_000, index, 0, index, 0),
        ) for index, target in enumerate(targets)
    )
    return MediaSamplePlan(media, requests)


class CountingContainer:
    """Delegate real I/O and count frames actually decoded by the sampler."""

    def __init__(self, container: Any, counts: list[int], should_seek: bool) -> None:
        """Keep the real container and benchmark controls."""
        self.container = container
        self.counts = counts
        self.should_seek = should_seek

    def __enter__(self) -> "CountingContainer":
        """Enter the real container's lifetime."""
        self.container.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the real container."""
        self.container.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        """Forward stream metadata and packet demuxing unchanged."""
        return getattr(self.container, name)

    def seek(self, *args: Any, **kwargs: Any) -> None:
        """Optionally suppress seeking for a sequential reference run."""
        if self.should_seek:
            self.container.seek(*args, **kwargs)

    def decode(self, *args: Any) -> Any:
        """Count actual codec output, including skipped prefix frames."""
        for frame in self.container.decode(*args):
            self.counts[0] += 1
            yield frame


@pytest.mark.parametrize("targets", [(0, 500_000), (10_050_000, 10_550_000),
                                     (21_000_000, 21_500_000)])
def test_seek_matches_sequential_decode_and_skips_prefix(
    video: Path, targets: tuple[int, ...],
) -> None:
    """Start/middle/end sampling retains pixels, nearest PTS and absolute indices."""
    plan = make_plan(video, targets)
    real_open = av.open
    real_index = decoder._packet_timestamps
    results = []
    decoded_counts = []
    for should_seek in (False, True):
        counts = [0]
        with patch("dap.annotations.visual_features.decoder._packet_timestamps", side_effect=lambda *a: (
            real_index(*a) if should_seek else ()
        )), patch("dap.annotations.visual_features.decoder.av.open", side_effect=lambda *a, **k: (
            CountingContainer(real_open(*a, **k), counts, should_seek)
        )):
            results.append(list(decode_plan(plan)))
        decoded_counts.append(counts[0])
    expected, actual = results
    assert len(actual) == len(expected) == len(targets)
    for before, after in zip(expected, actual, strict=True):
        assert before.request == after.request
        assert before.video_frame_index == after.video_frame_index
        assert before.actual_source_timestamp_us == after.actual_source_timestamp_us
        assert before.actual_timestamp_us == after.actual_timestamp_us
        np.testing.assert_array_equal(before.rgb, after.rgb)
    if targets[0] > 0:
        assert decoded_counts[1] < decoded_counts[0] / 2


def test_multiple_episodes_keep_boundaries(video: Path) -> None:
    """DINOv2-style merged requests keep each episode's local time and identity."""
    first = make_plan(video, (10_000_000, 10_500_000))
    second = make_plan(video, (20_000_000, 20_500_000))
    requests = first.requests + tuple(
        replace(item, sample_index=index + len(first.requests),
                context=replace(item.context, episode_index=1))
        for index, item in enumerate(second.requests)
    )
    plan = replace(first, requests=requests)
    with patch.object(decoder, "_packet_timestamps", return_value=()):
        expected = list(decode_plan(plan))
    actual = list(decode_plan(plan))
    assert len(actual) == len(expected) == 4
    for before, after in zip(expected, actual, strict=True):
        assert before.video_frame_index == after.video_frame_index
        assert before.actual_timestamp_us == after.actual_timestamp_us
        np.testing.assert_array_equal(before.rgb, after.rgb)


def test_requests_after_video_end_do_not_extend_coverage(video: Path) -> None:
    """Seeking never substitutes the final frame for a missing episode."""
    assert list(decode_plan(make_plan(video, (40_000_000,)))) == []


@pytest.mark.parametrize("targets", [(0, 500_000), (10_050_000, 10_550_000),
                                     (21_000_000, 21_500_000), (40_000_000,)])
def test_episode_clock_seeks_without_scanning_packets(
    video: Path, targets: tuple[int, ...],
) -> None:
    """Dataset-clock seeking retains decoded pixels and ordinals without a scan."""
    with av.open(str(video)) as container:
        if container.streams.video[0].average_rate != 10:
            pytest.skip("Variable-rate input uses the existing indexed path")
    plan = make_plan(video, targets)
    with patch.object(decoder, "_packet_timestamps", return_value=()):
        expected = list(decode_plan(plan))
    counts = [0]
    real_open = av.open
    with patch.object(decoder, "_packet_timestamps", side_effect=AssertionError("full scan")), patch.object(
        decoder.av, "open", side_effect=lambda *a, **k: CountingContainer(real_open(*a, **k), counts, True),
    ):
        actual = list(decode_plan(plan, source_fps=10))
    assert len(actual) == len(expected)
    for before, after in zip(expected, actual, strict=True):
        assert before.request == after.request
        assert before.video_frame_index == after.video_frame_index
        assert before.actual_source_timestamp_us == after.actual_source_timestamp_us
        assert before.actual_timestamp_us == after.actual_timestamp_us
        np.testing.assert_array_equal(before.rgb, after.rgb)
    if 0 < targets[0] < 24_000_000:
        assert counts[0] < 40


@pytest.mark.parametrize("source_fps", [0, -1, float("nan"), float("inf")])
def test_invalid_episode_clock_fails_before_opening_video(
    tmp_path: Path, source_fps: float,
) -> None:
    """Invalid external dataset rates cannot enable timestamp-derived ordinals."""
    plan = make_plan(tmp_path / "absent.mp4", (0,))
    with pytest.raises(ValueError, match="source_fps must be finite and positive"):
        list(decode_plan(plan, source_fps=source_fps))


@pytest.mark.parametrize("field,value", [
    ("average_rate", Fraction(9)), ("base_rate", Fraction(9)),
    ("duration", 242), ("duration", None), ("frames", 0),
    ("time_base", None),
])
def test_inconsistent_container_clock_keeps_indexed_path(field: str, value: object) -> None:
    """Container metadata alone must agree before the fast path is selected."""
    stream = SimpleNamespace(average_rate=Fraction(10), base_rate=Fraction(10),
                             frames=240, duration=240, time_base=Fraction(1, 10))
    assert decoder._episode_clock(stream, 10) == 10
    setattr(stream, field, value)
    assert decoder._episode_clock(stream, 10) is None


def test_nonmatching_clock_preserves_indexed_sampling(video: Path) -> None:
    """Variable rates and differing dataset clocks retain exact old frame selection."""
    plan = make_plan(video, (10_050_000, 10_550_000))
    expected = list(decode_plan(plan))
    with patch.object(decoder, "_packet_timestamps", wraps=decoder._packet_timestamps) as indexed:
        actual = list(decode_plan(plan, source_fps=15))
    indexed.assert_called_once()
    for before, after in zip(expected, actual, strict=True):
        assert before.video_frame_index == after.video_frame_index
        assert before.actual_source_timestamp_us == after.actual_source_timestamp_us
        np.testing.assert_array_equal(before.rgb, after.rgb)


@pytest.mark.parametrize("fault,message", [("off_grid", "differs from dataset video clock"),
                                         ("gap", "gap or duplicate")])
def test_fast_path_rejects_broken_decoded_clock(video: Path, fault: str, message: str) -> None:
    """A plausible container header cannot hide local PTS drift or missing frames."""
    with av.open(str(video)) as container:
        if decoder._episode_clock(container.streams.video[0], 10) is None:
            pytest.skip("Variable-rate input uses the existing indexed path")
    real_seconds = decoder._frame_seconds
    calls = 0

    def broken_seconds(frame: av.VideoFrame, stream: av.VideoStream) -> Fraction | None:
        """Inject a codec timestamp fault while retaining real decoded images."""
        nonlocal calls
        calls += 1
        seconds = real_seconds(frame, stream)
        if seconds is not None and calls == 2:
            seconds += Fraction(1, 100) if fault == "off_grid" else Fraction(1, 10)
        return seconds

    with patch.object(decoder, "_frame_seconds", side_effect=broken_seconds):
        with pytest.raises(ValueError, match=message):
            list(decode_plan(make_plan(video, (0, 500_000)), source_fps=10))


def test_packet_index_is_reused_and_invalidated(video: Path) -> None:
    """Repeated tasks reuse headers but a changed local artifact is reindexed."""
    decoder._packet_timestamps.cache_clear()
    stat = video.stat()
    with patch.object(decoder.av, "open", wraps=av.open) as opened:
        first = decoder._packet_timestamps(video, stat.st_size, stat.st_mtime_ns)
        assert first
        assert decoder._packet_timestamps(video, stat.st_size, stat.st_mtime_ns) == first
        assert opened.call_count == 1
        decoder._packet_timestamps(video, stat.st_size, stat.st_mtime_ns + 1)
        assert opened.call_count == 2


@pytest.mark.parametrize("timestamps,frame_count", [
    ([0, None, 2], 3), ([0, 0, 2], 3), ([0, 1, 2], 4),
])
def test_unusable_packet_index_disables_seek(
    tmp_path: Path, timestamps: list[int | None], frame_count: int,
) -> None:
    """Malformed external packet metadata cannot produce guessed frame ordinals."""
    stream = SimpleNamespace(codec_context=SimpleNamespace(name="h264"), frames=frame_count)
    packets = [SimpleNamespace(size=10, pts=pts) for pts in timestamps]
    with patch.object(decoder.av, "open") as opened:
        container = opened.return_value.__enter__.return_value
        container.streams.video = [stream]
        container.format.name = "mov,mp4"
        container.demux.return_value = iter(packets)
        assert decoder._packet_timestamps(tmp_path / "invalid.mp4", 1, 1) == ()
