import pytest

from dfp.filters.base import (
    BaseFilter,
    StageResult,
    StageStatus,
    resolve_not_applicable,
    validate_stage_result,
)


def _validate(result, unit="frame", length=10):
    return validate_stage_result(
        result,
        unit,
        length,
        episode_index=7,
        stage_name="quality",
    )


def test_truth_table_frame_rows():
    ok = StageResult(StageStatus.PASS, [[0, 10]], {})
    _validate(ok)
    _validate(StageResult(StageStatus.FILTER, [], {}))
    _validate(StageResult(StageStatus.NOT_APPLICABLE, [[0, 10]], {}))
    _validate(StageResult(StageStatus.FAILED, [], {}, error="boom"))

    with pytest.raises(ValueError):
        _validate(StageResult(StageStatus.PASS, [], {}))
    with pytest.raises(ValueError):
        _validate(StageResult(StageStatus.FILTER, [[0, 5]], {}))
    with pytest.raises(ValueError):
        _validate(StageResult(StageStatus.NOT_APPLICABLE, [[0, 5]], {}))


def test_truth_table_episode_rows():
    _validate(StageResult(StageStatus.PASS, None, {}), unit="episode")
    with pytest.raises(ValueError):
        _validate(StageResult(StageStatus.PASS, [[0, 10]], {}), unit="episode")


@pytest.mark.parametrize(
    "segments",
    [
        [[-1, 2]],
        [[2, 2]],
        [[0, 11]],
        [[5, 8], [4, 6]],
        [[0.0, 2]],
        [[False, 2]],
        [[0, 2, 3]],
        [(0, 2)],
    ],
)
def test_frame_segments_are_strict_and_canonical(segments):
    with pytest.raises((TypeError, ValueError)):
        _validate(StageResult(StageStatus.PASS, segments, {}))


def test_stage_result_payload_types_are_checked():
    with pytest.raises(TypeError, match="status"):
        _validate(StageResult("pass", [[0, 10]], {}))
    with pytest.raises(TypeError, match="metrics"):
        _validate(StageResult(StageStatus.PASS, [[0, 10]], []))
    with pytest.raises(TypeError, match="events"):
        _validate(StageResult(StageStatus.PASS, [[0, 10]], {}, events=["bad"]))


def test_na_factory_and_resolution_keep():
    raw = StageResult.na("too_short", length=10)
    assert raw.status is StageStatus.NOT_APPLICABLE
    assert raw.keep_segments == [[0, 10]]
    resolved = resolve_not_applicable(raw, "keep")
    assert resolved.status is StageStatus.PASS
    assert resolved.keep_segments == [[0, 10]]
    assert resolved.metrics["na_reason"] == "too_short"
    assert resolved.metrics["na_resolved"] == "keep"


def test_na_resolution_filter():
    resolved = resolve_not_applicable(StageResult.na("all_static", 10), "filter")
    assert resolved.status is StageStatus.FILTER
    assert resolved.keep_segments == []


def test_na_resolution_rejects_unknown_policy():
    with pytest.raises(ValueError, match="keep\\|filter"):
        resolve_not_applicable(StageResult.na("all_static", 10), "typo")


def test_non_na_passthrough():
    r = StageResult(StageStatus.PASS, [[0, 5]], {})
    assert resolve_not_applicable(r, "filter") is r


def test_base_filter_is_abstract():
    with pytest.raises(TypeError):
        BaseFilter("x", {})


def test_builtin_interpolation_declarations_are_exact():
    from dfp.filters.motionless import MotionlessTrimFilter
    from dfp.filters.sudden_change import SuddenChangeFilter
    from dfp.filters.trend_alignment import TrendAlignmentFilter

    assert BaseFilter.INTERPOLATION == "none"
    assert MotionlessTrimFilter.INTERPOLATION == "none"
    assert SuddenChangeFilter.INTERPOLATION == "linear_nonfinite"
    assert TrendAlignmentFilter.INTERPOLATION == "linear_nonfinite"


def _event(**overrides):
    value = {
        "episode_index": 7,
        "frame_index": 0,
        "stage": "quality",
        "signal": "state",
        "dim": 0,
        "event_type": "flag",
        "payload": {"score": 1.0},
    }
    value.update(overrides)
    return value


@pytest.mark.parametrize(
    "event",
    [
        {"episode_index": 7},
        _event(episode_index=8),
        _event(episode_index=True),
        _event(stage="other"),
        _event(frame_index=True),
        _event(frame_index=-1),
        _event(frame_index=10),
        _event(dim=False),
        _event(signal=4),
        _event(event_type=None),
    ],
)
def test_event_prefix_is_strict_and_local(event):
    result = StageResult(
        StageStatus.PASS,
        [[0, 10]],
        {},
        events=[event],
    )
    with pytest.raises((TypeError, ValueError), match="event"):
        _validate(result)


def test_event_boundaries_extra_payload_and_input_immutability():
    first = _event(frame_index=0)
    last = _event(frame_index=9, payload={"nested": [1, 2]})
    before = [dict(first), dict(last)]
    result = StageResult(
        StageStatus.PASS,
        [[0, 10]],
        {},
        events=[first, last],
    )
    _validate(result)
    assert result.events == before
