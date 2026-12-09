import numpy as np

from dfp.filters.base import StageStatus
from dfp.filters.sudden_change import SuddenChangeFilter


def _episode(state, roles=None, valid=None, mask=None):
    """Minimal Episode substitute exposing fields used by the filter."""
    from dfp.lerobot.reader import Episode

    state = np.asarray(state, dtype=np.float64)
    T, D = state.shape
    return Episode(
        index=0,
        length=T,
        raw={"state": state.copy()},
        signals={"state": state},
        finite_mask={"state": mask if mask is not None else np.isfinite(state)},
        valid_dims={"state": valid if valid is not None else np.ones(D, bool)},
        dim_names={"state": [f"joint_{i}" for i in range(D)]},
        roles={"state": roles or ["joint"] * D},
        preprocess_metrics={},
        fps=30.0,
    )


def _filter(**over):
    cfg = dict(
        inputs=["state"],
        multiplier=1.0,
        scale_residual=6.0,
        scale_accel=6.0,
        scale_jerk=6.0,
        min_episode_len=8,
        not_applicable_policy="keep",
    )
    cfg.update(over)
    return SuddenChangeFilter("sudden_change", cfg)


def test_spike_detected_baseline_kept():
    T = 50
    state = np.zeros((T, 2))
    state[:, 0] = np.sin(np.linspace(0, 1, T)) * 0.05
    state[25, 1] = 5.0  # Isolated spike.
    r = _filter().evaluate(_episode(state))
    assert r.status is StageStatus.PASS
    kept = set()
    for s, e in r.keep_segments:
        kept.update(range(s, e))
    assert 25 not in kept
    assert 10 in kept and 40 in kept
    # Detection events retain their source frame index.
    assert any(
        e["frame_index"] == 25
        and e["event_type"] == "sudden_change_flag"
        and e["dim"] == 1
        for e in r.events
    )


def test_clean_episode_full_pass():
    T = 60
    rng = np.random.default_rng(1)
    state = np.cumsum(rng.normal(0, 0.0005, (T, 3)), axis=0)
    r = _filter().evaluate(_episode(state))
    assert r.status is StageStatus.PASS
    assert r.keep_segments == [[0, T]]


def test_constant_dim_no_flags():
    state = np.zeros((40, 1))
    r = _filter().evaluate(_episode(state))
    assert r.keep_segments == [[0, 40]]


def test_local_nan_is_interpolated_for_math_but_original_frame_is_flagged():
    T = 40
    state = np.tile(np.linspace(0, 0.1, T)[:, None], (1, 2))
    state[15, 0] = np.nan
    before = state.copy()
    episode = _episode(state)
    result = _filter().evaluate(episode)
    kept = {frame for start, end in result.keep_segments for frame in range(start, end)}
    assert 15 not in kept
    np.testing.assert_array_equal(np.isnan(episode.signals["state"]), np.isnan(before))
    np.testing.assert_array_equal(
        episode.signals["state"][np.isfinite(before)], before[np.isfinite(before)]
    )
    audit = result.metrics["preprocessing"]
    assert audit["interpolation"] == "linear_nonfinite"
    assert audit["signals"]["state"] == {
        "filled_values": 1,
        "all_invalid_dims": [],
    }


def test_too_short_raw_na():
    state = np.zeros((5, 1))
    r = _filter().evaluate(_episode(state))
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "too_short_for_smoothing"
    assert r.keep_segments == [[0, 5]]


def test_all_invalid_dims_keeps_v2_metrics_plus_only_new_audit():
    state = np.full((40, 2), np.nan)
    result = _filter().evaluate(_episode(state, valid=np.zeros(2, dtype=bool)))
    assert result.status is StageStatus.NOT_APPLICABLE
    audit = result.metrics["preprocessing"]
    legacy_metrics = dict(result.metrics)
    legacy_metrics.pop("preprocessing")
    assert legacy_metrics == {"na_reason": "invalid_dimensions"}
    assert audit == {
        "interpolation": "linear_nonfinite",
        "signals": {
            "state": {
                "filled_values": 0,
                "all_invalid_dims": [0, 1],
            }
        },
    }


def test_union_across_signals():
    T = 50
    a = np.zeros((T, 1))
    a[10, 0] = 3.0
    b = np.zeros((T, 1))
    b[30, 0] = 3.0
    from dfp.lerobot.reader import Episode

    ep = Episode(
        index=0,
        length=T,
        raw={"state": a.copy(), "action": b.copy()},
        signals={"state": a, "action": b},
        finite_mask={"state": np.isfinite(a), "action": np.isfinite(b)},
        valid_dims={"state": np.ones(1, bool), "action": np.ones(1, bool)},
        dim_names={"state": ["j0"], "action": ["j0"]},
        roles={"state": ["joint"], "action": ["joint"]},
        preprocess_metrics={},
        fps=30.0,
    )
    r = _filter(inputs=["state", "action"]).evaluate(ep)
    kept = set()
    for s, e in r.keep_segments:
        kept.update(range(s, e))
    assert 10 not in kept and 30 not in kept
