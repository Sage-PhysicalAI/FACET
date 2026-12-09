"""Review evidence covers every builtin, without changing filtering decisions."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from dfp.filters.extreme_value import ExtremeValueFilter
from dfp.filters.fk_consistency import FKConsistencyFilter
from dfp.filters.events import review_event
from dfp.filters.base import validate_stage_result
from dfp.media.review import attach_review_media
from dfp.runner.pipeline import _map_events
from dfp.utils.vlm import VLMResponse
from tests.unit import test_motionless as motion
from tests.unit import test_sudden_change as sudden
from tests.unit import test_trend_alignment as trend
from tests.unit import test_fk_consistency as fk
from tests.unit.test_media_filters import video_dataset, instruction_filter
from dfp.filters.video_quality import VideoQualityFilter, VideoQualitySchema
from dfp.config.source import strict_merge


def check_events(result, episode, filt):
    assert result.events
    validate_stage_result(
        result,
        filt.unit,
        episode.length,
        episode_index=episode.index,
        stage_name=filt.stage_name,
    )
    for event in result.events:
        assert event["error_reason"]
        assert {"video_uri", "video_key", "video_time_range"} <= event.keys()
    # These filters add evidence around an unchanged core decision.
    if hasattr(filt, "_evaluate"):
        original = filt._evaluate(episode)
        assert result.status == original.status
        assert result.keep_segments == original.keep_segments
        assert result.metrics == original.metrics


def test_extreme_value_evidence_and_absolute_frame():
    ep = replace(sudden._episode([[0], [5], [7], [0]]), frame_offset=10)
    filt = ExtremeValueFilter(
        "extreme",
        dict(
            alpha=0.5,
            filter_nonfinite=True,
            statistics={
                "state": {"dims": [0], "quantiles": {"0": {"q1": 0, "q99": 2}}}
            },
            statistics_sha256="fixture",
            statistics_group=None,
            statistics_dataset="fixture",
        ),
    )
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    event = result.events[0]
    assert (event["frame_index"], event["length"]) == (1, 2)
    for text in [
        "alpha=0.5",
        "q1=0",
        "q99=2",
        "允许范围=[-1, 3]",
        "起始帧11的值=5",
        "最大超限帧12，值=7",
    ]:
        assert text in event["error_reason"]
    assert result.keep_segments == [[0, 1], [3, 4]]


def test_sudden_change_evidence():
    values = np.zeros((50, 1))
    values[25] = 5
    ep, filt = sudden._episode(values), sudden._filter()
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    assert all(event["length"] == 1 for event in result.events)
    assert "残差" in result.events[0]["error_reason"]


def test_motionless_trim_evidence():
    ep, filt = (
        motion._episode({"state": motion._static_move_static()}),
        motion._filter(),
    )
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    assert {e["event_type"] for e in result.events} == {
        "motionless_trim_head",
        "motionless_trim_tail",
    }
    head, tail = result.events
    assert head["frame_index"] == 0
    assert tail["frame_index"] + tail["length"] == ep.length


def test_motionless_default_evidence_covers_the_removed_frames():
    # The head/tail trims and the interior span of one default stage together
    # cover exactly the frames that are not kept.
    filt = motion._default(["state"])
    ep = motion._episode({"state": motion._block_signal(0.02, *motion.BLOCKS)[:, None]})
    result = filt.evaluate(ep)
    validate_stage_result(
        result,
        filt.unit,
        ep.length,
        episode_index=ep.index,
        stage_name=filt.stage_name,
    )
    assert [
        (event["event_type"], event["frame_index"], event["length"])
        for event in result.events
    ] == [
        ("motionless_trim_head", 0, 77),
        ("motionless_trim_tail", 342, 78),
        ("motionless_full_static_span", 162, 115),
    ]
    [span] = [
        event
        for event in result.events
        if event["event_type"].startswith("motionless_full")
    ]
    assert span["stage"] == "motionless"
    assert "静止段检测" in span["error_reason"]
    removed = set()
    for event in result.events:
        removed |= set(
            range(event["frame_index"], event["frame_index"] + event["length"])
        )
    kept = {f for start, end in result.keep_segments for f in range(start, end)}
    assert removed == set(range(ep.length)) - kept


def test_trend_evidence_is_aggregate():
    x = np.sin(np.arange(80) * 0.2)
    ep = trend._episode(x, -x)
    filt = trend._filter([trend._comparison()], max_lag=0)
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    reason = result.events[0]["error_reason"]
    assert "DA=" in reason and "非逐帧异常" in reason
    assert result.events[0]["length"] == ep.length


def test_fk_evidence_is_aggregate(tmp_path):
    filt = FKConsistencyFilter(
        "fk", fk.fk_config(fk.write_urdf(tmp_path / "robot.urdf"))
    )
    ep = fk.episode(np.tile([1.2, 0.5, 0.0], (4, 1)))
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    assert "位置误差=" in result.events[0]["error_reason"]
    assert "不表示范围内每一帧均异常" in result.events[0]["error_reason"]


def test_video_evidence_and_shared_video_time(video_dataset, tmp_path):
    media, episodes, _, _ = video_dataset
    filt = VideoQualityFilter(
        "video",
        strict_merge(
            VideoQualitySchema,
            {
                "video_keys": ["observation.images.top"],
                "cache_dir": str(tmp_path / "cache"),
                "static_scope": "off",
            },
        ),
    )
    filt.media = media
    result = filt.evaluate(episodes[0])
    check_events(result, episodes[0], filt)
    assert "亮度" in result.events[0]["error_reason"]
    # Original episode 1 starts four seconds into the shared MP4. A slice's
    # local frame 2 at offset 10 must become original frame 12 -> 5.2 seconds.
    event = review_event(episodes[1], "test", "interval", "reason", start=2, length=3)
    mapped = _map_events([event], 10)
    attach_review_media(mapped, episodes[1], media, "observation.images.top")
    assert mapped[0]["frame_index"] == 12
    assert mapped[0]["video_time_range"] == [5.2, 5.4]
    assert mapped[0]["video_uri"].endswith(
        "videos/observation.images.top/chunk-000/file-000.mp4"
    )


def test_instruction_evidence_first_frame(video_dataset, tmp_path, monkeypatch):
    media, episodes, _, _ = video_dataset
    filt = instruction_filter(tmp_path, monkeypatch, media)
    monkeypatch.setattr(
        "dfp.utils.vlm.VLMClient.chat",
        lambda self, prompt, *, model, image_urls: VLMResponse(
            model, '{"verdict":"misaligned","reason":"object mismatch"}', "stop", None
        ),
    )
    result = filt.evaluate(episodes[1])
    check_events(result, episodes[1], filt)
    event = result.events[0]
    assert event["length"] == 1 and event["frame_index"] == 0
    assert (
        "object mismatch" in event["error_reason"]
        and "pick and place" in event["error_reason"]
    )
    attach_review_media(result.events, episodes[1], media)
    assert event["video_time_range"] == [4.0, 4.0]


def test_missing_media_stays_reviewable():
    ep = sudden._episode([[0], [1]])
    event = review_event(ep, "test", "test", "signal failure")
    attach_review_media([event], ep, None)
    assert event["video_uri"] is None and event["video_time_range"] is None
    assert event["error_reason"].startswith("signal failure")
    assert "视频定位不可用" in event["error_reason"]


def test_media_resolution_once_and_nonuniform_timestamps():
    ep = sudden._episode([[0], [1], [2]])
    calls = []

    def times(*args):
        calls.append(args)
        return SimpleNamespace(relpath="videos/a.mp4"), np.array([4, 4.13, 4.29])

    media = SimpleNamespace(root_uri="mys3:s3://bucket/dataset", times=times)
    events = [
        review_event(ep, "test", "test", "reason", start=1, length=2) for _ in range(10)
    ]
    attach_review_media(events, ep, media, "top")
    assert len(calls) == 1
    assert events[0]["video_uri"] == "mys3:s3://bucket/dataset/videos/a.mp4"
    assert events[0]["video_time_range"] == [4.13, 4.29]


def test_bad_review_timestamps_do_not_fail_numeric_episode(video_dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dfp.lerobot.reader import read_file_episodes, EpisodeReadError

    media, episodes, specs, layouts = video_dataset
    path = Path(media.root_uri) / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path).to_pydict()
    table["timestamp"][2] = float("nan")
    pq.write_table(pa.table(table), path)
    from dfp.lerobot.meta import load_meta

    meta = load_meta(media.storage)
    strict = read_file_episodes(
        media.storage, meta, specs, layouts, meta.episodes, with_context=True
    )
    assert isinstance(strict[0], EpisodeReadError)
    review = read_file_episodes(
        media.storage,
        meta,
        specs,
        layouts,
        meta.episodes,
        with_context=True,
        strict_context=False,
    )
    assert not isinstance(review[0], EpisodeReadError)
    event = review_event(review[0], "test", "test", "signal failure")
    attach_review_media([event], review[0], media, "observation.images.top")
    assert event["video_time_range"] is None
    assert "视频定位不可用" in event["error_reason"]


def test_all_static_reason_has_actual_measurement():
    ep = motion._episode({"state": np.zeros((100, 1))})
    filt = motion._filter(drop_all_static=True)
    result = filt.evaluate(ep)
    check_events(result, ep, filt)
    assert "最大相邻变化=0" in result.events[0]["error_reason"]


@pytest.mark.parametrize(
    "patch",
    [
        {"length": 0},
        {"length": 3},
        {"error_reason": ""},
        {"video_time_range": [2, 1]},
        {"video_time_range": [float("nan"), 2]},
        {"video_time_range": [True, 2]},
        {"video_key": ""},
    ],
)
def test_invalid_event_contract_rejected(patch):
    from dfp.filters.base import StageResult, StageStatus

    ep = sudden._episode([[0], [1]])
    event = review_event(ep, "test", "test", "reason")
    event.update(patch)
    with pytest.raises(ValueError):
        validate_stage_result(
            StageResult(StageStatus.PASS, [[0, 2]], {}, events=[event]),
            "frame",
            2,
            episode_index=0,
            stage_name="test",
        )
