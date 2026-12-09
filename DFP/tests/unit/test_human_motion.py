from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pytest
from dfp.config import load_run_config
from dfp.filters.base import StageStatus, validate_stage_result
from dfp.filters.human_motion import (
    HumanMotionSchema,
    HumanMotionTrimFilter,
    _validate_config,
)
from dfp.lerobot.reader import Episode


def _config(**kw):
    c = asdict(HumanMotionSchema())
    c["inputs"].update(right_pose="right", left_pose="left", validity=["valid"])
    c.update(kw)
    return c


def _episode(runs=((3, 5),), fps=25, kind="walk"):
    t = np.arange(round(10 * fps)) / fps
    r = np.zeros((len(t), 3))
    for begin, end in runs:
        r[:, 1] += 0.2 * np.clip(t - begin, 0, end - begin)
    l = r + [0.3, 0, 0]
    if kind == "single":
        l[:, 1] = 0
    if kind == "vertical":
        r[:, 2] = r[:, 1]
        l[:, 2] = l[:, 1]
        r[:, 1] = 0
        l[:, 1] = 0
    if kind == "reach":
        l[:, 0] += 0.2 * np.clip(t - 5, 0, 1)
    if kind == "turn":
        theta = 0.6 * np.minimum(t, 3)
        offset = np.column_stack(
            (0.3 * np.cos(theta), 0.3 * np.sin(theta), np.zeros(len(t)))
        )
        r[:] = 0
        l = offset
    identity = np.tile([1.0, 0, 0, 0, 1.0, 0], (len(t), 1))
    signals = {
        "right": np.column_stack((r, identity)),
        "left": np.column_stack((l, identity)),
        "valid": np.ones((len(t), 1)),
    }
    return Episode(
        index=7,
        length=len(t),
        raw=signals,
        signals=signals,
        finite_mask={k: np.isfinite(v) for k, v in signals.items()},
        valid_dims={k: np.ones(v.shape[1], bool) for k, v in signals.items()},
        dim_names={},
        roles={},
        preprocess_metrics={},
        fps=float(fps),
    )


def _evaluate(ep=None, **kw):
    return HumanMotionTrimFilter("human_motion", _config(**kw)).evaluate(
        ep or _episode()
    )


def test_delayed_walk_after_initial_pause_trims_to_walk_end():
    ep = _episode()
    r = _evaluate(ep)
    assert r.status is StageStatus.PASS
    assert 4.7 <= r.metrics["trimmed_head"] / ep.fps <= 5.3
    assert r.metrics["common_motion_start_frame"] / ep.fps > 2
    validate_stage_result(
        r, "frame", ep.length, episode_index=7, stage_name="human_motion"
    )


def test_last_run_is_selected_after_a_real_pause():
    r = _evaluate(_episode(runs=((0.5, 1.7), (3, 5))))
    assert r.metrics["motion_run_count"] == 2
    assert 4.7 <= r.metrics["trimmed_head"] / 25 <= 5.3


@pytest.mark.parametrize("fps", [10, 25, 30, 50])
def test_motion_continuing_at_six_seconds_cuts_exactly_six(fps):
    r = _evaluate(_episode(runs=((3, 8),), fps=fps))
    assert r.metrics["trimmed_head"] == 6 * fps
    assert r.metrics["trigger"] == "moving_at_cap"


def test_first_second_is_included():
    r = _evaluate(_episode(runs=((0, 1.2),)))
    assert r.status is StageStatus.PASS
    assert 1 <= r.metrics["trimmed_head"] / 25 <= 1.5


def test_later_brief_spike_does_not_replace_last_sustained_run():
    r = _evaluate(_episode(runs=((1, 3), (5, 5.12))))
    assert 2.7 <= r.metrics["trimmed_head"] / 25 <= 3.3


@pytest.mark.parametrize("kind", ["single", "vertical", "turn"])
def test_nonwalking_motion_is_preserved(kind):
    assert _evaluate(_episode(kind=kind)).status is StageStatus.NOT_APPLICABLE


def test_stationary_and_reaching_without_shared_motion_are_preserved():
    assert _evaluate(_episode(runs=())).status is StageStatus.NOT_APPLICABLE


def test_read_only_inputs_and_no_read_after_six_seconds():
    ep = _episode(runs=((3, 8),))
    expected = _evaluate(ep).keep_segments
    for k, v in ep.signals.items():
        v[151:] = np.nan
        ep.finite_mask[k][151:] = False
        v.setflags(write=False)
    assert _evaluate(ep).keep_segments == expected


@pytest.mark.parametrize("kind", ["nan", "mask", "dimension", "valid"])
def test_invalid_samples_including_first_second_do_not_supply_evidence(kind):
    ep = _episode()
    if kind == "nan":
        ep.signals["right"][10, 0] = np.nan
    elif kind == "mask":
        ep.finite_mask["right"][10, 0] = False
    elif kind == "dimension":
        ep.valid_dims["right"][0] = False
    else:
        ep.signals["valid"][10] = 0
    assert _evaluate(ep).metrics["na_reason"] == "invalid_prefix_samples"


def _set_z_rotation(ep, key, degrees):
    angle = np.deg2rad(np.broadcast_to(degrees, ep.length))
    ep.signals[key][:, 3:] = np.column_stack(
        (
            np.cos(angle),
            -np.sin(angle),
            np.zeros(ep.length),
            np.sin(angle),
            np.cos(angle),
            np.zeros(ep.length),
        )
    )


def test_large_shared_rotation_does_not_exclude_translation():
    ep = _episode(runs=((0, 8),))
    t = np.arange(ep.length) / ep.fps
    # Both hands rotate together: relative angle remains zero, single-hand
    # excursion exceeds the previous world-frame limit, which is no longer used.
    for key in ("right", "left"):
        _set_z_rotation(ep, key, 60 * t)
    result = _evaluate(ep)
    assert result.status is StageStatus.PASS
    assert result.metrics["trimmed_head"] == 150
    assert result.metrics["relative_rotation_rejected_windows"] == 0


def test_relative_rotation_can_reject_when_each_hand_is_below_single_limit():
    ep = _episode(runs=((0, 8),))
    t = np.arange(ep.length) / ep.fps
    _set_z_rotation(ep, "left", 30 * t)
    result = _evaluate(ep)
    assert result.status is StageStatus.NOT_APPLICABLE
    assert result.metrics["relative_rotation_rejected_windows"] > 0


def test_small_shared_rotation_and_angle_wrap_do_not_break_walk():
    ep = _episode(runs=((0, 8),))
    t = np.arange(ep.length) / ep.fps
    for key in ("right", "left"):
        _set_z_rotation(ep, key, 179 + 10 * t)
    assert _evaluate(ep).metrics["trimmed_head"] == 150


def test_rotation_rejects_later_operation_run_but_keeps_earlier_walk():
    ep = _episode(runs=((1, 3), (4, 8)))
    t = np.arange(ep.length) / ep.fps
    _set_z_rotation(ep, "left", 60 * np.maximum(t - 3.5, 0))
    result = _evaluate(ep)
    assert 2.7 <= result.metrics["trimmed_head"] / ep.fps <= 3.3


def test_degenerate_rotations_preserve_without_inventing_identity():
    ep = _episode()
    ep.signals["right"][80, 3:] = 0
    assert _evaluate(ep).metrics["na_reason"] == "invalid_rotation"


def test_missing_rotation_dimensions_preserve():
    ep = _episode()
    ep.signals["right"] = ep.signals["right"][:, :3]
    assert _evaluate(ep).metrics["na_reason"] == "invalid_dimensions"


def test_nan_gripper_is_not_read():
    ep = _episode()
    expected = _evaluate(ep).keep_segments
    ep.signals["unused_gripper"] = np.full((ep.length, 1), np.nan)
    assert _evaluate(ep).keep_segments == expected


def test_length_and_original_prefix_guards():
    ep = _episode()
    assert (
        _evaluate(replace(ep, frame_offset=10)).metrics["na_reason"]
        == "not_original_prefix"
    )
    assert _evaluate(ep, min_kept_frames=300).metrics["na_reason"] == "too_short"
    assert (
        _evaluate(ep, min_kept_frames=200).metrics["na_reason"]
        == "too_short_after_trim"
    )


@pytest.mark.parametrize(
    "kw",
    [
        dict(max_trim_seconds=6.1),
        dict(max_trim_seconds=float("nan")),
        dict(vertical_axis=True),
        dict(vertical_axis=3),
        dict(lag_seconds=0.4),
        dict(min_motion_seconds=0.2),
        dict(max_gap_seconds=0.8),
        dict(max_relative_rotation_deg=181),
        dict(max_relative_rotation_deg=-1),
        dict(max_relative_rotation_deg=True),
    ],
)
def test_invalid_configuration(kw):
    with pytest.raises(ValueError):
        _validate_config("human_motion", _config(**kw), _episode().signals)


def test_run_config_has_only_this_filter_and_no_media():
    cfg = load_run_config(
        Path(__file__).resolve().parents[2]
        / "configs/runs/hifi_umi_2k_v3_human_motion.yaml"
    )
    stages = list(cfg.iter_stages())
    assert [s.type for s in stages] == ["HumanMotionTrimFilter"]
    assert stages[0].config["max_trim_seconds"] == 6
    assert HumanMotionTrimFilter.REQUIRES_MEDIA is False


def test_time_varying_shared_world_rotation_cancels_from_relative_check():
    ep = _episode(runs=((0, 8),))
    t = np.arange(ep.length) / ep.fps
    _set_z_rotation(ep, "left", 30 * t)
    before = _evaluate(ep)
    # Apply an arbitrary, changing shared world rotation about x. Positions are
    # held fixed to isolate the orientation condition from translation checks.
    angle = np.deg2rad(80 * t)
    common = np.zeros((ep.length, 3, 3))
    common[:, 0, 0] = 1
    common[:, 1, 1] = np.cos(angle)
    common[:, 1, 2] = -np.sin(angle)
    common[:, 2, 1] = np.sin(angle)
    common[:, 2, 2] = np.cos(angle)
    from dfp.filters.human_motion import _rotations

    for key in ("right", "left"):
        transformed = common @ _rotations(ep.signals[key])
        ep.signals[key][:, 3:] = transformed[:, :2, :].reshape(ep.length, 6)
    after = _evaluate(ep)
    assert before.keep_segments == after.keep_segments
    assert (
        before.metrics["rotation_rejected_windows"]
        == after.metrics["rotation_rejected_windows"]
    )
