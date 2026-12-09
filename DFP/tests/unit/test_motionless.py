import numpy as np
import pytest

from dfp.filters.base import StageStatus
from dfp.filters.motionless import MotionlessTrimFilter


def _episode(signals: dict, roles: dict | None = None, fps: float = 30.0):
    from dfp.lerobot.reader import Episode

    sig0 = next(iter(signals.values()))
    T = len(sig0)
    return Episode(
        index=0,
        length=T,
        raw={
            name: np.asarray(values, np.float64).copy()
            for name, values in signals.items()
        },
        signals={k: np.asarray(v, np.float64) for k, v in signals.items()},
        finite_mask={
            k: np.isfinite(np.asarray(v, np.float64)) for k, v in signals.items()
        },
        valid_dims={
            k: np.ones(np.asarray(v).shape[1], bool) for k, v in signals.items()
        },
        dim_names={
            k: [f"j{i}" for i in range(np.asarray(v).shape[1])]
            for k, v in signals.items()
        },
        roles=roles
        or {k: ["joint"] * np.asarray(v).shape[1] for k, v in signals.items()},
        preprocess_metrics={},
        fps=fps,
    )


DEFAULTS = dict(
    inputs={"score": ["state"]},
    static_abs_floor=1e-8,
    abs_floor=1e-6,
    frac=0.15,
    floor=0.03,
    ceiling=0.30,
    min_range=0.12,
    min_high=0.20,
    min_active_run=3,
    pre_roll=2,
    post_roll=2,
    min_trim_frames=8,
    min_kept_frames=33,
    drop_all_static=False,
    drop_too_short_after_trim=False,
    scope="full_episode",
    score_mode="relative_quantile",
    min_static_seconds=2.0,
    boundary_keep_seconds=0.1,
    physical_window_seconds=0.4,
    physical_position_m=0.002,
    physical_rotation_rad=0.008726646259971648,
    physical_gripper=0.01,
    physical_joint_rad=0.008726646259971648,
    not_applicable_policy="keep",
)


def _filter(**over):
    """The head/tail pass alone, as Motionless worked before static spans."""
    cfg = dict(DEFAULTS, scope="head_tail")
    cfg.update(over)
    return MotionlessTrimFilter("motionless", cfg)


def _static_move_static(T=100, head=20, tail=20):
    # Begin movement above zero so the first transition is observable.
    x = np.zeros((T, 1))
    x[head : T - tail, 0] = (np.arange(T - head - tail) + 1) * 0.05
    x[T - tail :, 0] = x[T - tail - 1, 0]
    return x


def test_exact_trim_points():
    # Frames 0..19 and 80..99 are static. Active transitions 19..78 plus
    # pre/post roll produce keep=[17,82).
    r = _filter().evaluate(_episode({"state": _static_move_static()}))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[17, 82]]
    assert r.metrics["first_active"] == 19 and r.metrics["last_active"] == 78


def test_post_roll_zero_off_by_one():
    r = _filter(pre_roll=0, post_roll=0).evaluate(
        _episode({"state": _static_move_static()})
    )
    assert r.keep_segments == [[19, 80]]


def test_all_static_default_na_flag_filter():
    x = np.zeros((60, 1))
    r = _filter().evaluate(_episode({"state": x}))
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "all_static"
    r2 = _filter(drop_all_static=True).evaluate(_episode({"state": x}))
    assert r2.status is StageStatus.FILTER
    assert r2.keep_segments == []


def test_too_short_na():
    r = _filter().evaluate(_episode({"state": np.zeros((10, 1))}))
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "too_short"


def test_min_trim_frames_snaps_back_to_endpoint():
    # A three-frame static head is shorter than the minimum trim length.
    x = _static_move_static(T=100, head=3, tail=20)
    r = _filter().evaluate(_episode({"state": x}))
    assert r.keep_segments[0][0] == 0


def test_too_short_after_trim_branches():
    x = _static_move_static(T=60, head=25, tail=25)
    r = _filter().evaluate(_episode({"state": x}))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[0, 60]]
    assert r.metrics.get("too_short_after_trim_kept") is True
    assert r.metrics["candidate_trimmed_head"] > 0
    assert r.metrics["candidate_trimmed_tail"] > 0
    assert r.metrics["trimmed_head"] == r.metrics["trimmed_tail"] == 0
    r2 = _filter(drop_too_short_after_trim=True).evaluate(_episode({"state": x}))
    assert r2.status is StageStatus.FILTER


def test_low_motion_contrast_na():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.01, (100, 1)), axis=0)
    r = _filter().evaluate(_episode({"state": x}))
    # Uniform Brownian motion may have too little static-to-dynamic contrast.
    assert r.status in (StageStatus.NOT_APPLICABLE, StageStatus.PASS)
    if r.status is StageStatus.NOT_APPLICABLE:
        assert r.metrics["na_reason"] == "low_motion_contrast"


def test_invalid_dims_na():
    x = np.full((60, 1), np.nan)
    ep = _episode({"state": np.zeros((60, 1))})
    ep.finite_mask["state"] = np.isfinite(x)
    r = _filter().evaluate(ep)
    assert r.metrics["na_reason"] == "invalid_dimensions"


def test_diagnostic_outputs():
    ep = _episode({"state": _static_move_static(), "action": _static_move_static()})
    r = _filter(inputs={"score": ["state"], "diagnostic": ["action"]}).evaluate(ep)
    diag = r.metrics["diagnostic"]["action"]
    assert set(diag) == {"score_q50", "score_q90"}


def test_diagnostic_invalid_signal_structured_skip():
    # Invalid diagnostic dimensions produce a structured skip.
    ep = _episode({"state": _static_move_static(), "aux": np.zeros((100, 1))})
    ep.valid_dims["aux"] = np.zeros(1, bool)
    r = _filter(inputs={"score": ["state"], "diagnostic": ["aux"]}).evaluate(ep)
    assert r.metrics["diagnostic"]["aux"] == {"skipped": "no_valid_dims"}


def test_degenerate_zero_start_delays_one_frame():
    # When movement begins at the preceding static value, its first detectable
    # transition is delayed by one frame.
    x = np.zeros((100, 1))
    x[20:80, 0] = np.arange(60) * 0.05
    x[80:, 0] = x[79, 0]
    r = _filter().evaluate(_episode({"state": x}))
    assert r.keep_segments == [[18, 82]]
    assert r.metrics["first_active"] == 20 and r.metrics["last_active"] == 78


def test_interpolation_across_long_missing_regions_is_not_motion():
    T = 120
    # Canonical values have already been interpolated, but none of the original
    # finite samples are adjacent.  The interpolated ramp is not evidence.
    ep = _episode({"state": np.linspace(0, 10, T)[:, None]})
    ep.finite_mask["state"][:] = False
    ep.finite_mask["state"][::12] = True
    result = _filter().evaluate(ep)
    assert result.status is StageStatus.NOT_APPLICABLE
    assert result.metrics["na_reason"] == "invalid_dimensions"


def test_motionless_declares_no_interpolation_and_gap_is_not_motion():
    from dfp.filters.base import BaseFilter

    assert BaseFilter.INTERPOLATION == "none"
    assert MotionlessTrimFilter.INTERPOLATION == "none"
    T = 120
    values = np.full((T, 1), np.nan)
    values[::12, 0] = np.linspace(0.0, 10.0, 10)
    result = _filter().evaluate(_episode({"state": values}))
    assert result.status is StageStatus.NOT_APPLICABLE
    assert result.metrics["na_reason"] == "invalid_dimensions"


# ---------- score_mode: physical_window ----------
# The head/tail pass scored by fixed physical excursions instead of quantiles.

EE_ROLES = ["ee_pos"] * 3 + ["ee_rot"] * 3
GRIPPER_ROLES = ["gripper"]


def _physical(score, **over):
    # Tolerances of 8 mm / 3 degrees / 0.03, as the examples below assume.
    cfg = dict(
        DEFAULTS,
        scope="head_tail",
        score_mode="physical_window",
        physical_position_m=0.008,
        physical_rotation_rad=0.05235987755982989,
        physical_gripper=0.03,
        inputs={"score": score},
    )
    cfg.update(over)
    return MotionlessTrimFilter("motionless", cfg)


def _pose_episode(pose):
    return _episode({"ee": pose}, {"ee": EE_ROLES})


def _moving_pose(T=160, head=40, tail=40):
    # At 30 fps the 0.4 s window is lag 12, so one window spans 13 frames.
    pose = np.zeros((T, 6))
    moving = T - head - tail
    pose[head : T - tail, 0] = np.arange(1, moving + 1) * 0.02
    pose[T - tail :, 0] = pose[T - tail - 1, 0]
    return pose


def _opening_gripper(T=160):
    gripper = np.zeros((T, 1))
    gripper[40:120, 0] = np.linspace(0.0, 1.0, 80)
    gripper[120:, 0] = 1.0
    return gripper


def test_physical_window_trims_around_the_active_windows():
    r = _physical(["ee"]).evaluate(_pose_episode(_moving_pose()))
    assert r.status is StageStatus.PASS
    assert r.metrics["score_mode"] == "physical_window"
    # A window becomes active as soon as it reaches the first moving frame 12
    # frames ahead; the last active window starts on the frame before the
    # last step, 118 -> 119.
    assert (r.metrics["first_active"], r.metrics["last_active"]) == (28, 118)
    assert r.keep_segments == [[26, 133]]
    assert (r.metrics["trimmed_head"], r.metrics["trimmed_tail"]) == (26, 27)
    assert r.metrics["window_frames"] == 13
    assert r.metrics["threshold"] == 1.0
    assert r.metrics["assessed_windows"] == 148


def test_physical_window_rotation_alone_is_motion():
    # The position never changes; the orientation turns 0.01 rad per frame.
    pose = np.zeros((160, 6))
    pose[40:120, 5] = np.arange(80) * 0.01
    pose[120:, 5] = pose[119, 5]
    r = _physical(["ee"]).evaluate(_pose_episode(pose))
    # 0.05 rad is still below the 3 degree tolerance, 0.06 rad is not.
    assert (r.metrics["first_active"], r.metrics["last_active"]) == (34, 113)
    assert r.keep_segments == [[32, 128]]


def test_physical_window_loops_do_not_cancel():
    # Frames 61..70 leave the start by up to 0.10 m and come back, so the
    # window starting at 58 returns to where it began: no net displacement.
    pose = np.zeros((160, 6))
    pose[61:66, 0] = np.arange(1, 6) * 0.02
    pose[66:71, 0] = np.arange(4, -1, -1) * 0.02
    r = _physical(["ee"]).evaluate(_pose_episode(pose))
    assert r.status is StageStatus.PASS
    assert r.metrics["first_active"] <= 58 <= r.metrics["last_active"]
    assert r.keep_segments == [[47, 84]]


def test_physical_window_gripper_span():
    r = _physical(["grip"]).evaluate(
        _episode({"grip": _opening_gripper()}, {"grip": GRIPPER_ROLES})
    )
    assert r.status is StageStatus.PASS
    # The opening is 1/79 per frame; 3/79 of it spans the 0.03 threshold.
    assert (r.metrics["first_active"], r.metrics["last_active"]) == (31, 116)
    assert r.keep_segments == [[29, 131]]


def test_physical_window_combines_signals_by_maximum():
    # A static pose next to an opening gripper: the gripper alone decides.
    r = _physical(["ee", "grip"]).evaluate(
        _episode(
            {"ee": np.zeros((160, 6)), "grip": _opening_gripper()},
            {"ee": EE_ROLES, "grip": GRIPPER_ROLES},
        )
    )
    assert r.keep_segments == [[29, 131]]


def test_physical_window_static_episode_is_not_applicable():
    r = _physical(["ee"]).evaluate(_pose_episode(np.zeros((160, 6))))
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "no_sustained_physical_activity"
    assert r.metrics["assessed_windows"] == 148


def test_physical_window_short_inputs_are_not_applicable():
    # Shorter than min_kept_frames ...
    r = _physical(["ee"]).evaluate(_pose_episode(np.zeros((20, 6))))
    assert r.metrics["na_reason"] == "too_short"
    # ... and shorter than one window: 1.0 s at 30 fps needs 31 frames.
    r = _physical(["ee"], physical_window_seconds=1.0).evaluate(
        _pose_episode(np.zeros((30, 6)))
    )
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "too_short"


def test_physical_window_never_bridges_invalid_frames():
    # The values are a ramp, but only every 12th frame is backed by an
    # original finite sample, so no 13-frame window can be assessed.
    pose = np.zeros((160, 6))
    pose[:, 0] = np.linspace(0.0, 1.0, 160)
    ep = _pose_episode(pose)
    ep.finite_mask["ee"][:] = False
    ep.finite_mask["ee"][::12] = True
    r = _physical(["ee"]).evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "no_sustained_physical_activity"
    assert r.metrics["assessed_windows"] == 0


def test_physical_window_skips_windows_that_touch_a_gap():
    pose = _moving_pose()
    pose[45:51] = np.nan
    r = _physical(["ee"]).evaluate(_pose_episode(pose))
    # 18 windows start in [33, 50] and touch the six missing frames.
    assert r.metrics["assessed_windows"] == 130
    assert r.keep_segments == [[26, 133]]


def test_physical_window_min_active_run_counts_windows():
    # One moving frame lights up the 13 windows that reach it.
    pose = np.zeros((160, 6))
    pose[61, 0] = 0.02
    r = _physical(["ee"]).evaluate(_pose_episode(pose))
    assert (r.metrics["first_active"], r.metrics["last_active"]) == (49, 61)
    r = _physical(["ee"], min_active_run=14).evaluate(_pose_episode(pose))
    assert r.metrics["na_reason"] == "no_sustained_physical_activity"


def test_physical_window_keeps_a_short_candidate_without_filtering():
    pose = np.zeros((60, 6))
    pose[25:35, 0] = np.arange(1, 11) * 0.02
    pose[35:, 0] = pose[34, 0]
    r = _physical(["ee"], min_kept_frames=45, drop_too_short_after_trim=True)
    r = r.evaluate(_pose_episode(pose))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[0, 60]]
    assert r.metrics["too_short_after_trim_kept"] is True
    assert (
        r.metrics["candidate_trimmed_head"],
        r.metrics["candidate_trimmed_tail"],
    ) == (
        11,
        12,
    )


def test_physical_window_event_reason_lists_the_thresholds():
    r = _physical(["ee"]).evaluate(_pose_episode(_moving_pose()))
    assert [(e["event_type"], e["frame_index"], e["length"]) for e in r.events] == [
        ("motionless_trim_head", 0, 26),
        ("motionless_trim_tail", 133, 27),
    ]
    reason = r.events[0]["error_reason"]
    for part in ("物理窗口=0.4秒", "位置=8mm", "旋转=3度", "夹爪开度=0.03"):
        assert part in reason


def test_physical_window_scores_joints_like_any_other_dimension():
    # One joint that moves 0.02 rad per frame behaves like the moving pose.
    joints = _moving_pose()[:, 0][:, None]
    r = _physical(["state"], physical_joint_rad=0.008).evaluate(
        _episode({"state": joints})
    )
    assert (r.metrics["first_active"], r.metrics["last_active"]) == (28, 118)
    assert r.keep_segments == [[26, 133]]


def test_physical_window_rejects_unsupported_signal_and_fps():
    with pytest.raises(ValueError, match="cannot be scored by physical tolerances"):
        _physical(["state"]).evaluate(
            _episode({"state": np.zeros((160, 1))}, {"state": ["mystery"]})
        )
    with pytest.raises(ValueError, match="finite positive FPS"):
        _physical(["ee"]).evaluate(
            _episode({"ee": _moving_pose()}, {"ee": EE_ROLES}, fps=0.0)
        )


def test_score_mode_and_physical_thresholds_validation():
    from dfp.filters.motionless import _validate_config

    def validate(**over):
        cfg = dict(DEFAULTS, inputs={"score": ["state"], "diagnostic": []}, **over)
        _validate_config("motionless", cfg, {"state": None})

    # A configuration written before the mode existed still resolves when it
    # trims the head and tail only.
    legacy = {
        key: value
        for key, value in DEFAULTS.items()
        if key != "score_mode" and not key.startswith("physical_")
    }
    _validate_config(
        "motionless",
        dict(legacy, scope="head_tail", inputs={"score": ["state"], "diagnostic": []}),
        {"state": None},
    )
    validate(score_mode="relative_quantile")
    validate(score_mode="physical_window", physical_gripper=0.05)
    for over in (
        {"score_mode": "bogus"},
        {"score_mode": "physical_window", "physical_window_seconds": 0},
        {"score_mode": "physical_window", "physical_position_m": float("nan")},
        {"score_mode": "physical_window", "physical_rotation_rad": -0.1},
    ):
        with pytest.raises(ValueError, match="score_mode|physical_"):
            validate(**over)


def test_physical_window_runtime_validation_checks_roles():
    from types import SimpleNamespace

    from dfp.filters.motionless import _validate_runtime

    layouts = {
        "ee": SimpleNamespace(final_roles=list(EE_ROLES)),
        "grip": SimpleNamespace(final_roles=list(GRIPPER_ROLES)),
        "state": SimpleNamespace(final_roles=["joint"] * 6),
        "mystery": SimpleNamespace(final_roles=["other"]),
    }

    def runtime(score, **over):
        _validate_runtime(
            "motionless", dict(DEFAULTS, inputs={"score": score}, **over), layouts
        )

    # The relative-quantile head/tail pass does not look at the layouts at all.
    runtime(["mystery"], scope="head_tail")
    runtime(["state", "ee", "grip"], score_mode="physical_window", scope="head_tail")
    with pytest.raises(ValueError, match="motionless: 'mystery' cannot be scored"):
        runtime(["ee", "mystery"], score_mode="physical_window", scope="head_tail")


# ---------- default scope: head/tail trim, then the static spans ----------

JOINT_RAD = 0.008726646259971648  # 0.5 degrees

# still 80 | moving 80 | still 120 | moving 60 | still 80 frames at 30 fps.
BLOCKS = (80, 80, 120, 60, 80)


def _default(score, **over):
    """The filter with the schema defaults."""
    cfg = dict(DEFAULTS, inputs={"score": score})
    cfg.update(over)
    return MotionlessTrimFilter("motionless", cfg)


def _block_signal(step, *lengths):
    """Still and moving blocks in turn, the first one still.

    Inside a moving block the value grows by ``step`` per frame.
    """
    increments = np.concatenate(
        [np.full(n, step if i % 2 else 0.0) for i, n in enumerate(lengths)]
    )
    return np.cumsum(increments)


def _x_pose(*lengths):
    """A pose of which only x moves."""
    pose = np.zeros((sum(lengths), 6))
    pose[:, 0] = _block_signal(0.02, *lengths)
    return pose


def _block_pose(*lengths):
    """A pose of which x and y move together."""
    pose = _x_pose(*lengths)
    pose[:, 1] = pose[:, 0]
    return pose


def _outline(result):
    return [(e["event_type"], e["frame_index"], e["length"]) for e in result.events]


def test_default_trims_head_and_tail_then_removes_the_interior_pause():
    r = _default(["ee"]).evaluate(_pose_episode(_block_pose(*BLOCKS)))
    assert r.status is StageStatus.PASS
    # The head/tail pass keeps [77,342) around the first and the last motion.
    assert (r.metrics["trimmed_head"], r.metrics["trimmed_tail"]) == (77, 78)
    assert r.metrics["scope"] == "full_episode"
    # The span pass removes the 4 s pause inside it and keeps 3 frames on
    # both sides of the still frames.
    assert r.keep_segments == [[77, 162], [277, 342]]
    assert _outline(r) == [
        ("motionless_trim_head", 0, 77),
        ("motionless_trim_tail", 342, 78),
        ("motionless_full_static_span", 162, 115),
    ]
    spans = r.metrics["static_spans"]
    assert spans["interval"] == [77, 342]
    assert (spans["window_frames"], spans["boundary_keep_frames"]) == (13, 3)
    assert spans["rejected_segments"] == [[162, 277]]
    assert spans["rejected_frames"] == 115
    assert spans["evaluated_segments"] == [[77, 342]]
    assert spans["protected_candidates"] == []
    # A run of static windows starts on the last moving frame and ends on the
    # first one after the span; its frame numbers are whole-episode frames.
    assert [
        (
            c["start_frame"],
            c["end_frame"],
            c["rejected_start"],
            c["rejected_end"],
            c["seconds"],
        )
        for c in spans["static_candidates"]
    ] == [(159, 280, 162, 277, 4.0)]
    assert spans["static_candidates"][0]["signals"] == {
        "ee": {"excursion_m": 0.0, "excursion_rad": 0.0, "ratio": 0.0}
    }
    assert spans["position_threshold_m"] == 0.002
    assert spans["joint_threshold_rad"] == JOINT_RAD


def test_default_span_event_reason_lists_the_tolerances():
    r = _default(["ee", "grip"]).evaluate(
        _episode(
            {"ee": _block_pose(*BLOCKS), "grip": np.zeros((420, 1))},
            {"ee": EE_ROLES, "grip": GRIPPER_ROLES},
        )
    )
    [span_event] = [
        e for e in r.events if e["event_type"] == "motionless_full_static_span"
    ]
    assert span_event["stage"] == "motionless"
    for part in (
        "窗口=0.4秒",
        "最短持续2秒",
        "两端各保护0.1秒",
        "关节=0.5度",
        "位置=2mm",
        "旋转=0.5度",
        "夹爪=0.01",
    ):
        assert part in span_event["error_reason"]


def test_default_reads_joint_signals():
    x = _block_signal(0.02, *BLOCKS)
    r = _default(["state"]).evaluate(_episode({"state": x[:, None]}))
    assert r.keep_segments == [[77, 162], [277, 342]]
    [candidate] = r.metrics["static_spans"]["static_candidates"]
    assert candidate["signals"]["state"] == {"range_rad": 0.0, "ratio": 0.0}


def test_default_removes_the_pause_between_two_gripper_actions():
    # Closed for 2.7 s, opens to 0.5 in 1.3 s, holds for 4 s, closes in 1.3 s,
    # then rests. The head/tail pass keeps [77,282); the hold goes.
    gripper = np.zeros((360, 1))
    gripper[80:120, 0] = np.arange(1, 41) * 0.0125
    gripper[120:240, 0] = 0.5
    gripper[240:280, 0] = 0.5 - np.arange(1, 41) * 0.0125
    r = _default(["grip"]).evaluate(
        _episode({"grip": gripper}, {"grip": GRIPPER_ROLES})
    )
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[77, 122], [237, 282]]
    assert _outline(r) == [
        ("motionless_trim_head", 0, 77),
        ("motionless_trim_tail", 282, 78),
        ("motionless_full_static_span", 122, 115),
    ]


@pytest.mark.parametrize(
    "pause, expected",
    [
        # 2.0 s exactly is long enough to be removed ...
        (60, [[77, 162], [217, 282]]),
        # ... one frame less is not.
        (59, [[77, 281]]),
    ],
)
def test_default_keeps_a_pause_shorter_than_min_static_seconds(pause, expected):
    # still 80 | moving 80 | pause | moving 60 | still 80
    r = _default(["ee"]).evaluate(_pose_episode(_block_pose(80, 80, pause, 60, 80)))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == expected


def test_default_keeps_a_margin_inside_a_removed_span():
    pose = _block_pose(*BLOCKS)
    assert _default(["ee"]).evaluate(_pose_episode(pose)).keep_segments == [
        [77, 162],
        [277, 342],
    ]
    # A 0.5 s margin keeps 15 frames on both sides of the run.
    r = _default(["ee"], boundary_keep_seconds=0.5).evaluate(_pose_episode(pose))
    assert r.metrics["static_spans"]["boundary_keep_frames"] == 15
    assert r.keep_segments == [[77, 174], [265, 342]]
    # Without a margin the whole run goes.
    r = _default(["ee"], boundary_keep_seconds=0).evaluate(_pose_episode(pose))
    assert r.keep_segments == [[77, 159], [280, 342]]


def test_default_leaves_a_span_whose_removal_would_be_too_short():
    # Once the margins are kept the 2 s pause shrinks to 55 frames.
    r = _default(["ee"], min_trim_frames=56).evaluate(
        _pose_episode(_block_pose(80, 80, 60, 60, 80))
    )
    assert r.keep_segments == [[77, 282]]
    assert r.metrics["static_spans"]["static_candidates"] == []


def test_default_keeps_slow_cumulative_motion():
    # 0.1 mm per frame is below the 2 mm tolerance of every window, but adds
    # up to 3 cm over the episode.
    pose = np.zeros((300, 6))
    pose[:, :2] = (0.0001 * np.arange(300))[:, None]
    r = _default(["ee"]).evaluate(_pose_episode(pose))
    # One constant motion has no contrast for the adaptive head/tail score,
    # so the episode stays flagged for review instead of being cut.
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "low_motion_contrast"
    assert r.keep_segments == [[0, 300]]
    assert r.events == []
    spans = r.metrics["static_spans"]
    assert spans["static_candidates"] == []
    assert spans["rejected_segments"] == []
    [protected] = spans["protected_candidates"]
    assert protected["reason"] == "cumulative_excursion"
    excursion = 0.0299 * np.sqrt(2)  # x and y drift alike
    assert protected["signals"]["ee"]["excursion_m"] == pytest.approx(excursion)
    assert protected["signals"]["ee"]["ratio"] == pytest.approx(excursion / 0.002)


def test_default_keeps_a_gripper_that_closes_slowly():
    # The opening changes by 0.005 inside a window, below the 0.01 tolerance,
    # but the gripper closes 0.3 over the episode. The adaptive head/tail
    # score sees one constant motion, so the episode stays flagged for review.
    gripper = np.linspace(0.7, 0.4, 600)
    r = _default(["grip"]).evaluate(
        _episode({"grip": gripper[:, None]}, {"grip": GRIPPER_ROLES})
    )
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "low_motion_contrast"
    assert r.keep_segments == [[0, 600]]
    assert [
        e for e in r.events if e["event_type"] == "motionless_full_static_span"
    ] == []
    [protected] = r.metrics["static_spans"]["protected_candidates"]
    assert protected["signals"]["grip"]["opening_range"] == pytest.approx(0.3)


def test_default_removes_long_waits_the_head_tail_pass_cannot_judge():
    # Still for 3.3 s, one motion of 10 frames, then still: the adaptive
    # threshold has no contrast to work with, the physical measure has.
    x = np.zeros((330, 1))
    x[100:110, 0] = (np.arange(10) + 1) * 0.02
    x[110:, 0] = x[109, 0]
    r = _default(["state"]).evaluate(_episode({"state": x}))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[97, 112]]
    assert "na_reason" not in r.metrics
    assert r.metrics["head_tail_na_reason"] == "low_motion_contrast"
    assert r.metrics["static_spans"]["interval"] == [0, 330]
    assert _outline(r) == [
        ("motionless_full_static_span", 0, 97),
        ("motionless_full_static_span", 112, 218),
    ]


def test_default_removes_long_waits_the_adaptive_score_does_not_see():
    # Only x of the six pose dimensions moves, so the row-wise q80 score of
    # the head/tail pass stays zero and it cannot judge. Every wait of 2 s or
    # more is still removed, the ones at the head and tail included.
    r = _default(["ee"]).evaluate(_pose_episode(_x_pose(*BLOCKS)))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[77, 162], [277, 342]]
    assert r.metrics["head_tail_na_reason"] == "low_motion_contrast"
    assert r.metrics["static_spans"]["interval"] == [0, 420]
    assert _outline(r) == [
        ("motionless_full_static_span", 0, 77),
        ("motionless_full_static_span", 162, 115),
        ("motionless_full_static_span", 342, 78),
    ]


def test_default_recognizes_a_quiet_episode_the_adaptive_score_calls_active():
    # Sensor noise is scaled up to activity by the adaptive threshold, so the
    # head/tail pass finds motion everywhere; no joint ever leaves 0.5 degrees.
    rng = np.random.default_rng(0)
    ep = _episode({"state": np.cumsum(rng.normal(0, 1e-4, (200, 1)), axis=0)})
    head = _default(["state"], scope="head_tail").evaluate(ep)
    assert head.status is StageStatus.PASS
    r = _default(["state"]).evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "all_static_kept_by_policy"
    assert r.keep_segments == head.keep_segments
    assert r.metrics["static_spans"]["rejected_segments"] == [[0, 200]]
    assert _outline(r) == _outline(head) + [("evaluation_unavailable", 0, 200)]
    # With the policy set to drop, the noise is not kept.
    r = _default(["state"], drop_all_static=True).evaluate(ep)
    assert r.status is StageStatus.FILTER
    assert r.keep_segments == []
    assert r.metrics["filter_reason"] == "all_static"


def test_default_entirely_static_episode():
    ep = _pose_episode(np.zeros((160, 6)))
    r = _default(["ee"]).evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "all_static_kept_by_policy"
    assert r.metrics["head_tail_na_reason"] == "all_static"
    assert r.keep_segments == [[0, 160]]
    # With drop_all_static the head/tail pass already filters the episode.
    r = _default(["ee"], drop_all_static=True).evaluate(ep)
    assert r.status is StageStatus.FILTER
    assert r.keep_segments == []
    assert r.metrics["filter_reason"] == "all_static"
    assert _outline(r) == [("motionless_episode_filter", 0, 160)]


def test_default_keeps_the_head_tail_verdict_when_it_is_final():
    ep = _pose_episode(np.zeros((160, 6)))
    # With the filter policy an NA head/tail verdict ends the episode before
    # any span is looked at.
    r = _default(["ee"], not_applicable_policy="filter").evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "all_static"
    assert "static_spans" not in r.metrics
    # A head/tail pass that filters the episode is returned as it is.
    r = _default(["ee"], drop_too_short_after_trim=True).evaluate(
        _pose_episode(_block_pose(25, 10, 25))
    )
    assert r.status is StageStatus.FILTER
    assert r.metrics["filter_reason"] == "too_short_after_trim"
    assert _outline(r) == [("motionless_episode_filter", 0, 60)]


def test_default_short_inputs_are_not_applicable():
    r = _default(["ee"]).evaluate(_pose_episode(np.zeros((20, 6))))
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "too_short"
    assert "head_tail_na_reason" not in r.metrics
    assert r.metrics["static_spans"]["interval"] == [0, 20]
    # A 1.0 s window at 30 fps needs 31 frames.
    r = _default(["ee"], min_kept_frames=10, physical_window_seconds=1.0).evaluate(
        _pose_episode(np.zeros((30, 6)))
    )
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "too_short_for_physical_window"
    assert r.metrics["head_tail_na_reason"] == "all_static"
    assert r.keep_segments == [[0, 30]]


def test_default_never_rejects_frames_without_evidence():
    ep = _pose_episode(_block_pose(80, 80, 150, 60, 80))
    # Ten frames have no original sample behind them: the canonical values are
    # interpolated and are not evidence. No window that touches them is
    # assessed, which splits the 5 s pause in two; only the part before the
    # gap is long enough to be removed. The frames without evidence are kept,
    # and no margin is taken out next to them.
    ep.finite_mask["ee"][240:250] = False
    r = _default(["ee"]).evaluate(ep)
    assert r.keep_segments == [[77, 162], [240, 372]]
    spans = r.metrics["static_spans"]
    assert spans["rejected_segments"] == [[162, 240]]
    assert spans["evaluated_segments"] == [[77, 240], [250, 372]]
    assert (
        spans["static_candidates"][0]["rejected_start"],
        spans["static_candidates"][0]["rejected_end"],
    ) == (162, 240)


def test_default_rejects_unsupported_signal_and_fps():
    with pytest.raises(ValueError, match="cannot be scored by physical tolerances"):
        _default(["state"]).evaluate(
            _episode({"state": np.zeros((160, 1))}, {"state": ["mystery"]})
        )
    with pytest.raises(ValueError, match="positive finite FPS"):
        _default(["ee"]).evaluate(
            _episode({"ee": _block_pose(*BLOCKS)}, {"ee": EE_ROLES}, fps=0.0)
        )


def test_role_groups_split_the_dimensions_by_role():
    from dfp.filters.motionless import role_groups

    assert role_groups("s", EE_ROLES) == [("pos", [0, 1, 2]), ("rot", [3, 4, 5])]
    assert role_groups("s", ["joint", "joint", "gripper"]) == [
        ("joint", [0]),
        ("joint", [1]),
        ("gripper", [2]),
    ]
    # A pose with its gripper, as in a typical 7-dimensional state.
    assert role_groups("s", EE_ROLES + ["gripper"]) == [
        ("pos", [0, 1, 2]),
        ("rot", [3, 4, 5]),
        ("gripper", [6]),
    ]
    for roles in (
        ["other"],
        ["hand"],
        ["ee_pos", "ee_pos"],
        ["ee_rot"] * 4,
        ["ee_pos"] * 3 + ["ee_pos"],
    ):
        with pytest.raises(ValueError, match="'s' cannot be scored"):
            role_groups("s", roles)


def test_default_scores_a_mixed_signal_dimension_by_dimension():
    # Two joints and a gripper in one signal, as in a typical observation.state.
    joints = _block_signal(0.02, *BLOCKS)
    state = np.column_stack([joints, joints * 0.5, np.zeros(len(joints))])
    roles = {"state": ["joint", "joint", "gripper"]}

    r = _default(["state"]).evaluate(_episode({"state": state}, roles))
    assert r.keep_segments == [[77, 162], [277, 342]]
    [candidate] = r.metrics["static_spans"]["static_candidates"]
    assert candidate["signals"]["state"] == {
        "range_rad": 0.0,
        "opening_range": 0.0,
        "ratio": 0.0,
    }

    # A gripper that opens inside the pause keeps the pause.
    state[:, 2] = 0.0
    state[160:279, 2] = np.arange(119) * 0.02
    r = _default(["state"]).evaluate(_episode({"state": state}, roles))
    assert r.keep_segments == [[77, 342]]
    assert _outline(r) == [
        ("motionless_trim_head", 0, 77),
        ("motionless_trim_tail", 342, 78),
    ]


def test_default_dual_arm_state_matches_the_signals_split_by_kind():
    # Both arms in one signal against the same dimensions as four signals.
    left = _block_pose(*BLOCKS)
    right = np.zeros((420, 6))
    right[:, 0] = _block_signal(0.02, 100, 60, 60, 100, 100)
    right[:, 5] = _block_signal(0.01, 100, 60, 60, 100, 100)
    grippers = np.column_stack(
        [_block_signal(0.02, 80, 80, 80, 40, 140), np.zeros(420)]
    )
    state = np.column_stack([left, grippers[:, :1], right, grippers[:, 1:]])
    state_roles = EE_ROLES + ["gripper"] + EE_ROLES + ["gripper"]

    mixed = _default(["state"]).evaluate(
        _episode({"state": state}, {"state": state_roles})
    )
    split = _default(["left", "left_grip", "right", "right_grip"]).evaluate(
        _episode(
            {
                "left": left,
                "left_grip": grippers[:, :1],
                "right": right,
                "right_grip": grippers[:, 1:],
            },
            {
                "left": EE_ROLES,
                "left_grip": GRIPPER_ROLES,
                "right": EE_ROLES,
                "right_grip": GRIPPER_ROLES,
            },
        )
    )
    assert mixed.status is StageStatus.PASS
    # The left arm pauses while the right one moves, and later the other way
    # round, so only their common stillness can be removed.
    assert len(mixed.keep_segments) >= 2
    assert mixed.keep_segments == split.keep_segments
    assert _outline(mixed) == _outline(split)
    (mixed_candidate, *_), (split_candidate, *_) = (
        mixed.metrics["static_spans"]["static_candidates"],
        split.metrics["static_spans"]["static_candidates"],
    )
    assert mixed_candidate["signals"]["state"]["ratio"] == pytest.approx(
        max(signal["ratio"] for signal in split_candidate["signals"].values())
    )


def test_default_config_validation():
    from dfp.filters.motionless import _validate_config

    def validate(**over):
        cfg = dict(DEFAULTS, inputs={"score": ["state"], "diagnostic": []}, **over)
        _validate_config("motionless", cfg, {"state": None})

    validate()
    # The span keys are not read by the head/tail scope.
    validate(scope="head_tail", min_static_seconds=0.0, physical_joint_rad=0.0)
    for over, message in (
        ({"scope": "bogus"}, "scope must be"),
        ({"min_static_seconds": 0.0}, "min_static_seconds"),
        ({"min_static_seconds": True}, "min_static_seconds"),
        ({"min_static_seconds": float("inf")}, "min_static_seconds"),
        ({"boundary_keep_seconds": -0.1}, "boundary_keep_seconds"),
        ({"physical_joint_rad": 0.0}, "physical_joint_rad"),
        ({"physical_position_m": float("nan")}, "physical_position_m"),
    ):
        with pytest.raises(ValueError, match=message):
            validate(**over)


def test_default_runtime_validation_checks_roles():
    from types import SimpleNamespace

    from dfp.filters.motionless import _validate_runtime

    layouts = {
        "state": SimpleNamespace(final_roles=["joint"] * 6 + ["gripper"]),
        "pose_7": SimpleNamespace(final_roles=list(EE_ROLES) + ["gripper"]),
        "quat": SimpleNamespace(final_roles=["ee_pos"] * 3 + ["ee_rot"] * 4),
        "two_xyz": SimpleNamespace(final_roles=["ee_pos"] * 2),
        "hand": SimpleNamespace(final_roles=["hand"] * 9),
        "other": SimpleNamespace(final_roles=["other"]),
    }

    _validate_runtime(
        "motionless", dict(DEFAULTS, inputs={"score": ["state", "pose_7"]}), layouts
    )
    for name in ("quat", "two_xyz", "hand", "other"):
        with pytest.raises(ValueError, match=f"motionless: '{name}' cannot be scored"):
            _validate_runtime(
                "motionless", dict(DEFAULTS, inputs={"score": [name]}), layouts
            )
