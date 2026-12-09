import numpy as np
import pytest

from dfp.lerobot.reader import _build_episode, make_slice
from dfp.lerobot.signals import (
    OrientationGroupSpec,
    SignalSpec,
    derive_layout,
)


def _assert_float_array_equal(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[finite], expected[finite])


def _assert_episode_data_equal(actual, expected):
    assert actual.length == expected.length
    assert actual.fps == expected.fps
    assert actual.dim_names == expected.dim_names
    assert actual.roles == expected.roles
    assert actual.preprocess_metrics == expected.preprocess_metrics
    assert set(actual.raw) == set(expected.raw)
    for name in actual.raw:
        _assert_float_array_equal(actual.raw[name], expected.raw[name])
        _assert_float_array_equal(actual.signals[name], expected.signals[name])
        np.testing.assert_array_equal(
            actual.finite_mask[name], expected.finite_mask[name]
        )
        np.testing.assert_array_equal(
            actual.valid_dims[name], expected.valid_dims[name]
        )


def _parent_episode():
    T = 24
    raw = np.zeros((T, 11), dtype=np.float64)
    raw[:, 0] = np.linspace(0.0, 1.0, T)
    raw[:, 1] = np.linspace(-1.0, 1.0, T)
    raw[:, 2] = np.linspace(3.0, 3.2, T)
    raw[:, 3:6] = np.stack(
        [np.linspace(3.0, -3.0, T), np.zeros(T), np.zeros(T)], axis=1
    )
    raw[:, 6:10] = np.array([0.0, 0.0, 0.0, 1.0])
    raw[:, 10] = np.nan
    raw[5:11, 0] = np.nan
    raw[0:3, 1] = np.inf
    raw[20:24, 2] = -np.inf
    raw[9, 3:6] = np.nan
    raw[7, 6:10] = 0.0
    raw[14, 6:10] = np.nan
    spec = SignalSpec(
        source_key="observation.state",
        orientation=[
            OrientationGroupSpec([3, 4, 5], "rpy"),
            OrientationGroupSpec([6, 7, 8, 9], "quaternion"),
        ],
    )
    layout = derive_layout(
        spec,
        [
            "j0",
            "j1",
            "j2",
            "ee.roll",
            "ee.pitch",
            "ee.yaw",
            "wrist.qx",
            "wrist.qy",
            "wrist.qz",
            "wrist.qw",
            "always_missing",
        ],
    )
    specs = {"state": spec}
    layouts = {"state": layout}
    episode = _build_episode(
        index=7,
        raw_by_signal={"state": raw},
        specs=specs,
        layouts=layouts,
        fps=30.0,
    )
    return episode, specs, layouts


def test_make_slice_matches_naturally_built_episode_for_fixed_and_random_cuts():
    parent, specs, layouts = _parent_episode()
    cuts = [(0, 1), (0, 3), (4, 12), (5, 11), (8, 10), (19, 24)]
    rng = np.random.default_rng(20260723)
    for _ in range(40):
        start = int(rng.integers(0, parent.length - 1))
        end = int(rng.integers(start + 1, parent.length + 1))
        cuts.append((start, end))
    for start, end in cuts:
        expected = _build_episode(
            index=parent.index,
            raw_by_signal={"state": parent.raw["state"][start:end]},
            specs=specs,
            layouts=layouts,
            fps=parent.fps,
        )
        actual = make_slice(parent, start, end, specs, layouts)
        assert actual.index == parent.index
        _assert_episode_data_equal(actual, expected)


def test_slice_recomputes_valid_dims_instead_of_slicing_canonical_arrays():
    parent, specs, layouts = _parent_episode()
    assert parent.valid_dims["state"][0]
    sliced = make_slice(parent, 5, 11, specs, layouts)
    assert not sliced.valid_dims["state"][0]
    assert np.isnan(sliced.signals["state"][:, 0]).all()


def test_slice_recomputes_rotation_branch_ambiguity_from_its_own_start():
    two_pi = 2.0 * np.pi
    raw = np.array(
        [
            [two_pi - 0.05, 0.0, 0.0],
            [0.0, 0.06, 0.0],
            [0.0, 0.08, 0.0],
        ]
    )
    spec = SignalSpec(
        source_key="observation.state",
        orientation=[OrientationGroupSpec([0, 1, 2], "rotvec")],
    )
    layout = derive_layout(spec, ["rx", "ry", "rz"])
    specs = {"state": spec}
    layouts = {"state": layout}
    parent = _build_episode(
        index=7,
        raw_by_signal={"state": raw},
        specs=specs,
        layouts=layouts,
        fps=30.0,
    )
    assert not parent.valid_dims["state"].any()
    sliced = make_slice(parent, 1, 3, specs, layouts)
    assert sliced.valid_dims["state"].all()
    assert not sliced.preprocess_metrics["signals"]["state"]["orientation_groups"]["0"][
        "branch_ambiguous"
    ]


def test_full_slice_is_parent_fast_path():
    parent, specs, layouts = _parent_episode()
    assert make_slice(parent, 0, parent.length, specs, layouts) is parent


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (0, 0), (3, 3), (4, 2), (0, 25), (False, 2), (0, 2.0)],
)
def test_make_slice_rejects_invalid_bounds(start, end):
    parent, specs, layouts = _parent_episode()
    with pytest.raises((TypeError, ValueError), match="slice"):
        make_slice(parent, start, end, specs, layouts)


def test_rebuilt_slice_arrays_and_mappings_are_read_only():
    parent, specs, layouts = _parent_episode()
    sliced = make_slice(parent, 4, 12, specs, layouts)
    with pytest.raises(ValueError, match="read-only"):
        sliced.raw["state"][0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        sliced.signals["state"][0, 0] = 0.0
    with pytest.raises(TypeError):
        sliced.raw["other"] = np.zeros((1, 1))


def _stage_parent(outside_value):
    T = 32
    state = np.sin(np.linspace(0.0, 2.0, T))[:, None]
    action = state.copy()
    state[13:15, 0] = np.nan
    action[17, 0] = np.inf
    state[:8, 0] = outside_value
    state[24:, 0] = -outside_value
    action[:8, 0] = outside_value * 2.0
    action[24:, 0] = -outside_value * 2.0
    specs = {
        "state": SignalSpec(source_key="observation.state"),
        "action": SignalSpec(source_key="action"),
    }
    layouts = {
        name: derive_layout(spec, ["joint_0.pos"]) for name, spec in specs.items()
    }
    episode = _build_episode(
        index=7,
        raw_by_signal={"state": state, "action": action},
        specs=specs,
        layouts=layouts,
        fps=30.0,
    )
    return episode, specs, layouts


def test_stage_local_interpolation_is_invariant_to_raw_outside_slice():
    from tests.unit.test_sudden_change import _filter as sudden_filter
    from tests.unit.test_trend_alignment import (
        _comparison as trend_comparison,
        _filter as trend_filter,
    )

    parent, specs, layouts = _stage_parent(1000.0)
    changed, _, _ = _stage_parent(-2000.0)
    first = make_slice(parent, 8, 24, specs, layouts)
    second = make_slice(changed, 8, 24, specs, layouts)
    _assert_episode_data_equal(first, second)

    sudden_first = sudden_filter(inputs=["state", "action"]).evaluate(first)
    sudden_second = sudden_filter(inputs=["state", "action"]).evaluate(second)
    assert sudden_first.status is sudden_second.status
    assert sudden_first.keep_segments == sudden_second.keep_segments
    assert sudden_first.metrics == sudden_second.metrics
    assert sudden_first.events == sudden_second.events

    trend_first = trend_filter(
        [trend_comparison()],
        min_length=10,
        min_overlap=6,
        min_da_points=3,
    ).evaluate(first)
    trend_second = trend_filter(
        [trend_comparison()],
        min_length=10,
        min_overlap=6,
        min_da_points=3,
    ).evaluate(second)
    assert trend_first.status is trend_second.status
    assert trend_first.keep_segments == trend_second.keep_segments
    assert trend_first.metrics == trend_second.metrics
    assert trend_first.events == trend_second.events
