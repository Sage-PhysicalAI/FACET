import numpy as np
import pytest

from dfp.utils.robust import (
    abs_diff_padded,
    interpolate_nonfinite,
    masked_row_quantile,
    quantile,
    raw_mad,
    robust_scale,
    scaled_mad,
)


def test_raw_mad_hand_computed():
    # median=3.0, |x-3|=[2,1,1,5], median=1.5
    assert raw_mad(np.array([1.0, 2.0, 4.0, 8.0])) == 1.5


def test_scaled_mad_single_scaling():
    assert scaled_mad(np.array([1.0, 2.0, 4.0, 8.0])) == pytest.approx(1.4826 * 1.5)


def test_robust_scale_uses_std_when_mad_zero():
    x = np.array([0.0, 0.0, 0.0, 100.0])
    assert robust_scale(x) == pytest.approx(np.std(x))


def test_robust_scale_uses_mad_when_larger():
    x = np.array([0.0, 10.0, 20.0])
    assert robust_scale(x) == pytest.approx(1.4826 * 10.0)


def test_quantile_linear_even_length():
    assert quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == 2.5
    assert quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.25) == 1.75


def test_interpolate_endpoints_nearest_finite():
    x = np.array([[np.nan], [1.0], [np.nan], [3.0], [np.nan]])
    out, valid = interpolate_nonfinite(x)
    np.testing.assert_allclose(out[:, 0], [1.0, 1.0, 2.0, 3.0, 3.0])
    assert valid.tolist() == [True]


def test_interpolate_all_nonfinite_dim_zeroed():
    x = np.full((4, 2), np.nan)
    x[:, 1] = [1.0, 2.0, 3.0, 4.0]
    out, valid = interpolate_nonfinite(x)
    assert (out[:, 0] == 0.0).all()
    assert valid.tolist() == [False, True]


def test_interpolate_does_not_mutate_input():
    x = np.array([[np.nan], [1.0]])
    interpolate_nonfinite(x)
    assert np.isnan(x[0, 0])


def test_abs_diff_padded_shapes_and_edges():
    x = np.arange(6.0)[:, None]
    d2 = abs_diff_padded(x, order=2)  # One padded value on each side.
    d3 = abs_diff_padded(x, order=3)  # One left pad and two right pads.
    assert d2.shape == x.shape and d3.shape == x.shape
    core2 = np.abs(np.diff(x, n=2, axis=0))
    np.testing.assert_allclose(d2[1:5], core2)
    # Edge padding repeats the nearest core value.
    assert d2[0, 0] == core2[0, 0] and d2[-1, 0] == core2[-1, 0]


def test_abs_diff_padded_rejects_too_short():
    # No core difference exists when T <= order, so padding is undefined.
    with pytest.raises(ValueError, match="order"):
        abs_diff_padded(np.zeros((2, 1)), order=2)
    with pytest.raises(ValueError, match="order"):
        abs_diff_padded(np.zeros((3, 1)), order=3)


def _reference_row_quantiles(values, mask, q):
    """Oracle: exactly what the per-row np.quantile loop produced."""
    out = np.zeros(values.shape[0], dtype=np.float64)
    for t in range(values.shape[0]):
        if mask[t].any():
            out[t] = np.quantile(values[t, mask[t]], q, method="linear")
    return out


@pytest.mark.parametrize("q", [0.80, 0.0, 0.5, 1.0, 0.95, 0.1])
@pytest.mark.parametrize("width", [1, 2, 3, 6, 7, 13])
def test_masked_row_quantile_matches_numpy_bit_exactly(q, width):
    rng = np.random.default_rng(width * 100 + int(q * 100))
    values = rng.normal(0.0, 10.0, (400, width))
    mask = rng.random((400, width)) < 0.6
    # Cover every valid-count from 0..width, not just the random draw.
    for n in range(min(width + 1, 400)):
        mask[n, :] = False
        mask[n, :n] = True
    expected = _reference_row_quantiles(values, mask, q)
    got = masked_row_quantile(values, mask, q)
    assert np.array_equal(got, expected)


def test_masked_row_quantile_handles_duplicates_and_extremes():
    values = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [-np.inf, 0.0, 1.0, 2.0],
            [1e308, -1e308, 0.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 1.0, 2.0, 4.0],
        ]
    )
    mask = np.array(
        [
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, True],
            [False, True, False, False],
            [True, True, True, True],
        ]
    )
    expected = _reference_row_quantiles(values, mask, 0.80)
    assert np.array_equal(masked_row_quantile(values, mask, 0.80), expected)


@pytest.mark.parametrize("q", [0.5, 0.80])
def test_masked_row_quantile_propagates_nan_like_numpy(q):
    # Reachable when abs_floor is 0: dS / scale can produce nan and inf.
    # Sorting parks nan past +inf, so a row whose nan falls outside the gather
    # window would silently yield a finite number instead of numpy's nan.
    values = np.array(
        [
            [np.nan, 1.0, 2.0, 3.0],
            [np.nan, 1.0, 2.0, np.nan],
            [np.inf, 1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0],
        ]
    )
    mask = np.ones((4, 4), dtype=bool)
    with np.errstate(invalid="ignore"):
        expected = _reference_row_quantiles(values, mask, q)
        got = masked_row_quantile(values, mask, q)
    assert np.isnan(expected[0]), "row 0 must exercise the nan path"
    assert np.array_equal(got, expected, equal_nan=True)


def test_masked_row_quantile_ignores_nan_outside_the_mask():
    values = np.array([[np.nan, 1.0, 2.0, 3.0]])
    mask = np.array([[False, True, True, True]])
    expected = _reference_row_quantiles(values, mask, 0.80)
    assert not np.isnan(expected[0])
    assert np.array_equal(masked_row_quantile(values, mask, 0.80), expected)


def test_masked_row_quantile_ignores_values_outside_the_mask():
    values = np.array([[5.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
    mask = np.array([[False, True, True], [True, True, True]])
    poisoned = values.copy()
    poisoned[0, 0] = 1e9
    assert np.array_equal(
        masked_row_quantile(values, mask, 0.80),
        masked_row_quantile(poisoned, mask, 0.80),
    )
