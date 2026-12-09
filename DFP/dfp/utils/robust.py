"""Robust statistics and numeric interpolation primitives."""

from __future__ import annotations

import numpy as np

MAD_SCALE = 1.4826


def raw_mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.median(np.abs(x - np.median(x))))


def scaled_mad(x: np.ndarray) -> float:
    return MAD_SCALE * raw_mad(x)


def robust_scale(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(max(scaled_mad(x), np.std(x)))


def quantile(x: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(x, dtype=np.float64), q, method="linear"))


def masked_row_quantile(values: np.ndarray, mask: np.ndarray, q: float) -> np.ndarray:
    """Row-wise quantile over each row's masked subset, in one vectorized pass.

    Equivalent to ``np.quantile(values[t, mask[t]], q, method="linear")`` for
    every row where ``mask[t]`` selects anything, and ``0.0`` elsewhere. Rows
    are scored per transition frame, so the per-row Python loop this replaces
    cost one numpy dispatch per frame; here the whole episode is one sort.

    The arithmetic below reproduces NumPy's ``linear`` method exactly, including
    its two-branch interpolation, so scores stay bit-identical.
    """
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    counts = mask.sum(axis=1)
    any_valid = counts > 0
    # +inf sorts masked-out slots past every real value. Real infinities tie
    # with the sentinel, but every tied slot holds the identical float, so a
    # gather below index ``counts`` still reads a real value.
    ordered = np.sort(np.where(mask, values, np.inf), axis=1)

    # NumPy's virtual index for the linear method, clamped per row.
    safe_counts = np.maximum(counts, 1)
    virtual = q * (safe_counts - 1)
    lo = np.floor(virtual).astype(np.intp)
    hi = np.minimum(lo + 1, safe_counts - 1)
    gamma = virtual - lo
    low = np.take_along_axis(ordered, lo[:, None], axis=1)[:, 0]
    high = np.take_along_axis(ordered, hi[:, None], axis=1)[:, 0]

    # np.lib.function_base._lerp: a + diff*t, but b - diff*(1-t) once t >= 0.5.
    diff = high - low
    out = low + diff * gamma
    upper = gamma >= 0.5
    out[upper] = high[upper] - diff[upper] * (1 - gamma[upper])

    # np.quantile returns nan when any selected value is nan; sorting would
    # otherwise park nan past +inf and hide it from the gather.
    has_nan = np.isnan(np.where(mask, values, 0.0)).any(axis=1)
    out[has_nan] = np.nan
    return np.where(any_valid, out, 0.0)


def interpolate_nonfinite(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(x, dtype=np.float64, copy=True)
    n_frames, n_dims = x.shape
    valid = np.ones(n_dims, dtype=bool)
    for d in range(n_dims):
        col = x[:, d]
        finite = np.isfinite(col)
        if not finite.any():
            x[:, d] = 0.0
            valid[d] = False
            continue
        if finite.all():
            continue
        idx = np.flatnonzero(finite)
        # np.interp extends the nearest finite endpoint beyond the data range.
        x[:, d] = np.interp(np.arange(n_frames), idx, col[idx])
    return x, valid


def abs_diff_padded(x: np.ndarray, order: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] <= order:
        raise ValueError(
            f"abs_diff_padded requires T > order, got T={x.shape[0]}, order={order}"
        )
    d = np.abs(np.diff(x, n=order, axis=0))
    left = order // 2
    right = order - left
    return np.pad(d, ((left, right), (0, 0)), mode="edge")
