"""Exact linear quantiles from bounded tails, retaining duplicate values."""

from __future__ import annotations
import math
import numpy as np


class TailQuantiles:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 2:
            raise ValueError("tail capacity must be int >= 2")
        self.capacity = capacity
        self.count = 0
        self.low = np.empty(0, dtype=np.float64)
        self.high = np.empty(0, dtype=np.float64)
        self._low_cutoff = None
        self._high_cutoff = None

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        values = values[np.isfinite(values)]
        self.count += len(values)
        # Once full, values outside a tail cannot change its order statistics.
        # Equal boundary values may be discarded: the retained copies already
        # fill the tail, while count still includes every finite observation.
        low_values = (
            values if self._low_cutoff is None else values[values < self._low_cutoff]
        )
        high_values = (
            values if self._high_cutoff is None else values[values > self._high_cutoff]
        )
        if len(low_values):
            self.low = self._select(np.concatenate((self.low, low_values)), False)
            if len(self.low) == self.capacity:
                self._low_cutoff = self.low.max()
        if len(high_values):
            self.high = self._select(np.concatenate((self.high, high_values)), True)
            if len(self.high) == self.capacity:
                self._high_cutoff = self.high.min()

    def _select(self, values, high):
        if len(values) <= self.capacity:
            return values
        cut = len(values) - self.capacity if high else self.capacity - 1
        values.partition(cut)
        return (values[-self.capacity :] if high else values[: self.capacity]).copy()

    def finalize(self):
        if self.count == 0:
            raise ValueError("selected column has no finite samples")
        low, high = np.sort(self.low), np.sort(self.high)

        def quantile(q):
            position = (self.count - 1) * q
            lo, hi = math.floor(position), math.ceil(position)
            tail, offset = (low, 0) if q < 0.5 else (high, self.count - len(high))
            if lo < offset or hi - offset >= len(tail):
                raise ValueError(
                    "tail capacity insufficient for actual count; increase expected_rows and rerun"
                )
            a, b = tail[lo - offset], tail[hi - offset]
            fraction = position - lo
            value = (
                a + (b - a) * fraction
                if fraction < 0.5
                else b - (b - a) * (1 - fraction)
            )
            if not np.isfinite(value):
                raise ValueError("quantile arithmetic overflow")
            return float(value)

        return {"q1": quantile(0.01), "q99": quantile(0.99), "count": self.count}
