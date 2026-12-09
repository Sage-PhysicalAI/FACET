"""Smoothing primitives with window clamping."""

from __future__ import annotations

import numpy as np


def clamp_window(window: int, length: int) -> int:
    w = int(window)
    if w % 2 == 0:
        w += 1
    if w > length:
        w = length if length % 2 == 1 else length - 1
    return max(w, 1)


def _edge_pad(x: np.ndarray, half: int) -> np.ndarray:
    return np.pad(x, ((half, half), (0, 0)), mode="edge")


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x.copy()
    w = clamp_window(window, n)
    if w <= 1:
        return x.copy()
    padded = _edge_pad(x, w // 2)
    view = np.lib.stride_tricks.sliding_window_view(padded, w, axis=0)
    return np.median(view, axis=-1)


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x.copy()
    w = clamp_window(window, n)
    if w <= 1:
        return x.copy()
    padded = _edge_pad(x, w // 2)
    view = np.lib.stride_tricks.sliding_window_view(padded, w, axis=0)
    return np.mean(view, axis=-1)


def median_cascade(x: np.ndarray, windows: tuple[int, ...] = (3, 5)) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    for w in windows:
        out = rolling_median(out, w)
    return out


def savgol_smooth(x: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x.copy()
    w = clamp_window(window, n)
    if w <= 1:
        return x.copy()
    half = w // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    design = np.vander(offsets, N=polyorder + 1, increasing=True)  # X[i,j] = t_i^j
    coeffs = np.linalg.pinv(design)[0]
    padded = _edge_pad(x, half)
    view = np.lib.stride_tricks.sliding_window_view(padded, w, axis=0)
    return np.einsum("tdw,w->td", view, coeffs)
