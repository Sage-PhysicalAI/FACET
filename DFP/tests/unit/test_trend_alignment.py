import numpy as np
import pytest

from dfp.filters.base import StageStatus
from dfp.filters.trend_alignment import TrendAlignmentFilter


def _episode(state, action, valid_state=None, valid_action=None):
    from dfp.lerobot.reader import Episode

    state = np.asarray(state, np.float64)
    action = np.asarray(action, np.float64)
    if state.ndim == 1:
        state = state[:, None]
    if action.ndim == 1:
        action = action[:, None]
    Ds, Da = state.shape[1], action.shape[1]
    return Episode(
        index=0,
        length=len(state),
        raw={"state": state.copy(), "action": action.copy()},
        signals={"state": state, "action": action},
        finite_mask={"state": np.isfinite(state), "action": np.isfinite(action)},
        valid_dims={
            "state": valid_state if valid_state is not None else np.ones(Ds, bool),
            "action": valid_action if valid_action is not None else np.ones(Da, bool),
        },
        dim_names={
            "state": [f"j{i}" for i in range(Ds)],
            "action": [f"j{i}" for i in range(Da)],
        },
        roles={"state": ["joint"] * Ds, "action": ["joint"] * Da},
        preprocess_metrics={},
        fps=30.0,
    )


def _comparison(**over):
    comp = dict(
        name="c0",
        state_signal="state",
        action_signal="action",
        dims=[0],
        dim_map=None,
        action_semantics="absolute",
        action_timing="leads_state",
        delta_compare_mode="integrate",
        mandatory_dims=[0],
        optional_dims=[],
        skip_dims=[],
        gripper_dims=[],
        threshold=0.65,
        gripper_threshold=0.65,
        not_applicable_policy="filter",
        low_motion_policy="filter",
    )
    comp.update(over)
    return comp


def _filter(comparisons, **over):
    cfg = dict(
        threshold=0.65,
        gripper_threshold=None,
        max_lag=10,
        allow_negative_lag=0,
        lag_corr_tolerance=0.0,
        median_window=1,
        mean_window=1,  # Disable smoothing in focused algorithm tests.
        min_length=4,
        min_overlap=2,
        min_da_points=1,
        eps_frac=0.02,
        max_bad_dims=0,
        min_motion_range=0.01,
        min_motion_diff_scale=0.0,
        not_applicable_policy="filter",
        comparisons=comparisons,
    )
    cfg.update(over)
    return TrendAlignmentFilter("trend_alignment", cfg)


S4 = np.array([0.0, 1.0, 3.0, 6.0])


def test_hand_case_delta_integrate():
    # Integrating a=[1,2,3,0] produces [1,3,6,6] and lag +1 against s.
    f = _filter([_comparison(action_semantics="delta", delta_compare_mode="integrate")])
    r = f.evaluate(_episode(S4, np.array([1.0, 2.0, 3.0, 0.0])))
    dim = r.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["lag"] == 1 and dim["da"] == 1.0
    assert r.status is StageStatus.PASS


def test_hand_case_delta_state_delta():
    f = _filter(
        [_comparison(action_semantics="delta", delta_compare_mode="state_delta")]
    )
    r = f.evaluate(_episode(S4, np.array([1.0, 2.0, 3.0, 0.0])))
    dim = r.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["lag"] == 0 and dim["da"] == 1.0


def test_hand_case_mirror():
    f = _filter([_comparison(action_semantics="state_mirror")])
    r = f.evaluate(_episode(S4, S4.copy()))
    dim = r.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["lag"] == 0 and dim["da"] == 1.0 and r.status is StageStatus.PASS
    assert r.metrics["comparisons"]["c0"]["mirror_only"] is True


def test_absolute_known_lag():
    T = 40
    s = np.sin(np.linspace(0, 3, T))
    a = np.roll(s, -2)
    a[-2:] = a[-3]  # Action leads by two frames.
    f = _filter([_comparison()], min_length=10, min_overlap=8, min_da_points=4)
    r = f.evaluate(_episode(s, a))
    assert r.metrics["comparisons"]["c0"]["dims"]["0"]["lag"] == 2


def test_state_leads_fails():
    T = 40
    s = np.sin(np.linspace(0, 3, T))
    a = np.roll(s, 3)
    a[:3] = a[3]  # State leads with lag -3.
    f = _filter(
        [_comparison()],
        min_length=10,
        min_overlap=8,
        min_da_points=4,
        allow_negative_lag=0,
    )
    r = f.evaluate(_episode(s, a))
    assert r.status is StageStatus.FILTER
    assert "state_leads" in str(r.metrics["comparisons"]["c0"]["dims"]["0"]["reason"])


def test_mirror_negative_lag_warns_not_fails():
    T = 40
    s = np.sin(np.linspace(0, 3, T))
    a = np.roll(s, 3)
    a[:3] = a[3]
    f = _filter(
        [_comparison(action_semantics="state_mirror")],
        min_length=10,
        min_overlap=8,
        min_da_points=4,
    )
    r = f.evaluate(_episode(s, a))
    assert r.status is StageStatus.PASS


def test_low_motion_dim_skipped():
    f = _filter([_comparison(mandatory_dims=[], optional_dims=[0])])
    r = f.evaluate(_episode(np.full(6, 1e-6), np.full(6, 1e-6)))
    dim = r.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["status"] == "skip" and dim["reason"] == "low_motion"


def test_invalid_state_dim_structured_skip():
    f = _filter([_comparison(mandatory_dims=[], optional_dims=[0])])
    r = f.evaluate(_episode(S4, S4.copy(), valid_state=np.zeros(1, bool)))
    dim = r.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["reason"] == "invalid_dimension/state"


def test_mandatory_all_invalid_comparison_na_policy_filter():
    f = _filter([_comparison()])
    r = f.evaluate(_episode(S4, S4.copy(), valid_state=np.zeros(1, bool)))
    assert r.status is StageStatus.FILTER
    comp = r.metrics["comparisons"]["c0"]
    assert comp["raw_status"] == "not_applicable"
    assert comp["effective_status"] == "filter"


def test_na_policy_keep_passes():
    f = _filter([_comparison(not_applicable_policy="keep")])
    r = f.evaluate(_episode(S4, S4.copy(), valid_state=np.zeros(1, bool)))
    assert r.status is StageStatus.PASS


def test_too_short_episode_na():
    f = _filter([_comparison()], min_length=24)
    r = f.evaluate(_episode(S4, S4.copy()))
    assert r.status is StageStatus.FILTER
    assert r.metrics["comparisons"]["c0"]["na_reason"] == "too_short"


def test_lag_corr_tolerance_three_states():
    # Construct a sequence where lag -1 is best but lag 0 is close.
    T = 60
    rng = np.random.default_rng(7)
    s = np.cumsum(rng.normal(0, 1, T))
    a = np.roll(s, 1)
    a[0] = a[1]
    base = _comparison()

    def run(tol, allow_neg=1):
        f = _filter(
            [base],
            min_length=10,
            min_overlap=8,
            min_da_points=4,
            allow_negative_lag=allow_neg,
            lag_corr_tolerance=tol,
        )
        return f.evaluate(_episode(s, a)).metrics["comparisons"]["c0"]["dims"]["0"]

    d0 = run(0.0)
    assert d0["lag"] == -1
    best_corr = d0["corr"]
    f_probe = _filter(
        [base], min_length=10, min_overlap=8, min_da_points=4, allow_negative_lag=1
    )
    corr0 = (
        f_probe.evaluate(_episode(s, a))
        .metrics["comparisons"]["c0"]["dims"]["0"]
        .get("corr_at_lag0")
    )
    gap = best_corr - corr0
    assert run(gap + 1e-6)["lag"] == 0
    assert run(gap)["lag"] == 0  # Equality is included in the tolerance.
    assert run(max(gap - 1e-6, 0))["lag"] == -1 if gap > 1e-6 else True


def test_finite_mask_excludes_interpolated_points():
    # Masked interpolated points do not contribute to lag or direction agreement.
    T = 30
    s = np.linspace(0, 3, T)
    a = s.copy()
    a[8:22] = -a[8:22]  # Treat the reversed middle region as interpolation noise.
    ep_bad = _episode(s, a)
    ep_masked = _episode(s, a)
    ep_masked.finite_mask["action"][8:22] = False
    f = _filter([_comparison()], min_length=10, min_overlap=8, min_da_points=4)
    assert f.evaluate(ep_bad).status is StageStatus.FILTER
    assert f.evaluate(ep_masked).status is StageStatus.PASS


def test_mandatory_all_low_motion_is_not_vacuous_pass():
    # A mandatory low-motion dimension provides no evidence and resolves through
    # the low-motion policy rather than passing vacuously.
    f = _filter([_comparison()])
    r = f.evaluate(_episode(np.full(6, 1e-6), np.full(6, 1e-6)))
    assert r.status is StageStatus.FILTER
    comparison = r.metrics["comparisons"]["c0"]
    assert comparison["dims"]["0"]["reason"] == "low_motion"
    assert comparison["na_reason"] == "mandatory_dims_low_motion"


def test_mandatory_all_low_motion_policy_keep_passes():
    # Motion range is max(state, action), so low motion on every mandatory dim
    # means both sides agree the arm is static — consistent single-arm data
    # that a keep low_motion_policy resolves to pass.
    f = _filter([_comparison(low_motion_policy="keep")])
    r = f.evaluate(_episode(np.full(6, 1e-6), np.full(6, 1e-6)))
    assert r.status is StageStatus.PASS
    comparison = r.metrics["comparisons"]["c0"]
    assert comparison["raw_status"] == "not_applicable"
    assert comparison["na_reason"] == "mandatory_dims_low_motion"


def test_mandatory_low_motion_mixed_with_invalid_dim_still_filters():
    # An invalid mandatory dim is missing evidence, not static consistency, so
    # the comparison resolves through not_applicable_policy even with a keep
    # low_motion_policy.
    f = _filter(
        [_comparison(dims=[0, 1], mandatory_dims=[0, 1], low_motion_policy="keep")]
    )
    r = f.evaluate(
        _episode(
            np.full((6, 2), 1e-6),
            np.full((6, 2), 1e-6),
            valid_state=np.array([False, True]),
        )
    )
    assert r.status is StageStatus.FILTER
    comparison = r.metrics["comparisons"]["c0"]
    assert comparison["dims"]["0"]["reason"] == "invalid_dimension/state"
    assert comparison["dims"]["1"]["reason"] == "low_motion"
    assert comparison["na_reason"] == "no_analyzed_mandatory_dims"


def test_mandatory_low_motion_mixed_with_no_correlation_still_filters():
    # A moving mandatory dim without a computable correlation is missing
    # evidence, so the mixed comparison keeps the not_applicable_policy path.
    T = 6
    state = np.stack([np.full(T, 1e-6), np.linspace(0.0, 1.0, T)], axis=1)
    action = state.copy()
    action[2:, 1] = np.nan
    f = _filter(
        [_comparison(dims=[0, 1], mandatory_dims=[0, 1], low_motion_policy="keep")]
    )
    r = f.evaluate(_episode(state, action))
    assert r.status is StageStatus.FILTER
    comparison = r.metrics["comparisons"]["c0"]
    assert comparison["dims"]["0"]["reason"] == "low_motion"
    assert comparison["dims"]["1"]["reason"] == "no_valid_correlation"
    assert comparison["na_reason"] == "no_analyzed_mandatory_dims"


def test_optional_only_comparison_passes_vacuously():
    # An empty mandatory set imposes no mandatory constraint.
    f = _filter([_comparison(mandatory_dims=[], optional_dims=[0])])
    r = f.evaluate(_episode(np.full(6, 1e-6), np.full(6, 1e-6)))
    assert r.status is StageStatus.PASS


def test_motion_diff_scale_no_gap_bridging():
    # Samples on opposite sides of a masked gap are not adjacent. Here all valid
    # adjacent differences are zero, so the dimension is low motion.
    T = 20
    s = np.where(np.arange(T) < 10, 0.0, 5.0)
    ep = _episode(s, s.copy())
    ep.finite_mask["state"][9:11] = False
    ep.finite_mask["action"][9:11] = False
    f = _filter(
        [_comparison(mandatory_dims=[], optional_dims=[0])],
        min_length=10,
        min_overlap=4,
        min_da_points=2,
        min_motion_diff_scale=0.1,
    )
    dim = f.evaluate(ep).metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["status"] == "skip" and dim["reason"] == "low_motion"


def test_max_bad_dims():
    T = 40
    s = np.stack([np.sin(np.linspace(0, 3, T)), np.sin(np.linspace(0, 3, T))], axis=1)
    a = s.copy()
    a[:, 1] = -a[:, 1]  # Dimension 1 has near-zero direction agreement.
    comp = _comparison(dims=[0, 1], mandatory_dims=[0, 1])
    f0 = _filter([comp], min_length=10, min_overlap=8, min_da_points=4)
    assert f0.evaluate(_episode(s, a)).status is StageStatus.FILTER
    f1 = _filter([comp], min_length=10, min_overlap=8, min_da_points=4, max_bad_dims=1)
    assert f1.evaluate(_episode(s, a)).status is StageStatus.PASS


def test_multi_comparison_and():
    good = _comparison(name="good")
    bad = _comparison(name="bad")
    T = 40
    s = np.sin(np.linspace(0, 3, T))
    f = _filter([good, bad], min_length=10, min_overlap=8, min_da_points=4)
    r = f.evaluate(_episode(np.stack([s, s], 1)[:, [0]], -s[:, None]))
    assert r.status is StageStatus.FILTER


def test_comparison_exception_isolated_and_reported():
    f = _filter([_comparison(name="broken"), _comparison(name="good")])
    original = f._evaluate_comparison

    def evaluate_one(episode, comparison, config, get_filled):
        if comparison["name"] == "broken":
            raise RuntimeError("boom")
        return original(episode, comparison, config, get_filled)

    f._evaluate_comparison = evaluate_one
    result = f.evaluate(_episode(S4, S4.copy()))
    assert result.status is StageStatus.FAILED
    assert result.metrics["comparisons"]["broken"]["effective_status"] == "failed"
    assert result.metrics["comparisons"]["good"]["effective_status"] == "pass"
    assert "broken: RuntimeError: boom" in result.error


def test_interpolation_is_cached_once_per_signal_per_evaluate(monkeypatch):
    import dfp.filters.trend_alignment as module

    calls = []
    original = module.interpolate_stage_signal

    def recording(values):
        calls.append(id(values))
        return original(values)

    monkeypatch.setattr(module, "interpolate_stage_signal", recording)
    state = np.linspace(0.0, 2.0, 30)
    action = state.copy()
    state[8:10] = np.nan
    action[18] = np.inf
    filt = _filter(
        [_comparison(name="first"), _comparison(name="second")],
        min_length=10,
        min_overlap=6,
        min_da_points=3,
    )
    result = filt.evaluate(_episode(state, action))
    assert len(calls) == 2
    assert result.metrics["preprocessing"]["signals"] == {
        "action": {"filled_values": 1, "all_invalid_dims": []},
        "state": {"filled_values": 2, "all_invalid_dims": []},
    }


def test_filled_values_do_not_bypass_original_pair_mask():
    T = 30
    state = np.linspace(0.0, 3.0, T)
    action = state.copy()
    action[8:22] = np.nan
    filt = _filter([_comparison()], min_length=10, min_overlap=8, min_da_points=4)
    result = filt.evaluate(_episode(state, action))
    dim = result.metrics["comparisons"]["c0"]["dims"]["0"]
    assert dim["points"] < T
    assert result.metrics["preprocessing"]["signals"]["action"]["filled_values"] == 14


@pytest.mark.parametrize("comparison_status", ["pass", "filter"])
def test_warning_kept_in_metrics_but_not_events(monkeypatch, comparison_status, caplog):
    from dfp.filters.base import StageResult
    from dfp.io.results import assign_event_seq

    f = _filter([_comparison()])
    comparison = {
        "raw_status": comparison_status,
        "effective_status": comparison_status,
        "warned_dims": 1,
        "dims": {
            "0": {"status": "warn", "reason": "low_da"},
            "1": {"status": "fail", "reason": "state_leads"},
        },
    }
    monkeypatch.setattr(
        f,
        "_evaluate",
        lambda ep: StageResult(
            StageStatus.PASS if comparison_status == "pass" else StageStatus.FILTER,
            None,
            {"comparisons": {"c0": comparison}},
        ),
    )
    result = f.evaluate(_episode(S4, S4))
    assert result.metrics["comparisons"]["c0"]["dims"]["0"]["status"] == "warn"
    assert result.metrics["comparisons"]["c0"]["warned_dims"] == 1
    events = assign_event_seq(result.events)
    assert len(events) == 1
    assert events[0]["dim"] == 1
    assert events[0]["event_type"] == "trend_alignment_review"
    logs = [r for r in caplog.records if r.name == "dfp.filters.trend_alignment"]
    assert len(logs) == 1
    assert logs[0].levelname == "WARNING"
    message = logs[0].getMessage()
    assert "episode=0 stage=trend_alignment frame_offset=0 length=4" in message
    assert "对比=c0" in message and "原因=low_da" in message
    assert "维度结论=warn" in message
    assert f"对比结论={comparison_status}" in message


def test_actual_mirror_warning_produces_no_events(caplog):
    state = np.sin(np.linspace(0, 3, 40))
    action = np.roll(state, 3)
    action[:3] = action[3]
    f = _filter(
        [_comparison(action_semantics="state_mirror")],
        min_length=10,
        min_overlap=8,
        min_da_points=4,
    )
    result = f.evaluate(_episode(state, action))
    comparison = result.metrics["comparisons"]["c0"]
    assert comparison["dims"]["0"]["status"] == "warn"
    assert comparison["warned_dims"] == 1
    assert result.status is StageStatus.PASS
    assert result.events == []
    assert (
        len([r for r in caplog.records if r.name == "dfp.filters.trend_alignment"]) == 1
    )
