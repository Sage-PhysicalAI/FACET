import numpy as np

from dfp.utils.smoothing import (
    clamp_window,
    median_cascade,
    rolling_mean,
    rolling_median,
    savgol_smooth,
)


def test_clamp_window_rules():
    assert clamp_window(4, 100) == 5  # Even windows round up to an odd size.
    assert clamp_window(11, 8) == 7  # Largest odd size no greater than T.
    assert clamp_window(11, 7) == 7
    assert clamp_window(1, 100) == 1


def test_short_series_returned_as_copy():
    x = np.array([[1.0], [2.0]])
    for fn in (
        lambda a: rolling_median(a, 5),
        lambda a: rolling_mean(a, 5),
        lambda a: median_cascade(a),
        lambda a: savgol_smooth(a),
    ):
        out = fn(x)
        np.testing.assert_array_equal(out, x)
        assert out is not x


def test_rolling_median_kills_spike():
    x = np.zeros((9, 1))
    x[4, 0] = 100.0
    out = rolling_median(x, 3)
    assert out[4, 0] == 0.0


def test_rolling_mean_hand_computed():
    x = np.array([[0.0], [3.0], [6.0]])
    out = rolling_mean(x, 3)  # edge pad: [0,0,3,6,6]
    np.testing.assert_allclose(out[:, 0], [1.0, 3.0, 5.0])


def test_savgol_preserves_cubic_polynomial():
    t = np.arange(20.0)
    x = (0.5 * t**3 - 2 * t**2 + t)[:, None]
    out = savgol_smooth(x, window=11, polyorder=3)
    # Savitzky-Golay exactly reconstructs this polynomial away from padded edges.
    interior = slice(5, 15)
    np.testing.assert_allclose(out[interior], x[interior], atol=1e-8)


def test_savgol_small_window_hand_case():
    # A five-point linear fit evaluates to the five-point mean at its center.
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])[:, None]
    out = savgol_smooth(x, window=5, polyorder=1)
    np.testing.assert_allclose(out[2:5, 0], [2.0, 3.0, 4.0], atol=1e-10)
