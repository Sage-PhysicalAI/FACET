from __future__ import annotations

import math
from fractions import Fraction

from dap.annotations.visual_features.constants import MAX_SAMPLE_FPS, MIN_SAMPLE_FPS, MICROSECONDS_PER_SECOND


def build_timestamp_grid(
    *,
    duration_us: int,
    sample_fps: float,
) -> tuple[int, ...]:
    """Return timestamps in [0, duration_us) without float drift."""

    if duration_us <= 0:
        raise ValueError("duration_us must be positive")

    fps = _validated_fps_fraction(sample_fps)
    timestamps: list[int] = []
    sample_index = 0

    while True:
        timestamp_us = (
            sample_index * MICROSECONDS_PER_SECOND * fps.denominator // fps.numerator
        )

        if timestamp_us >= duration_us:
            break

        timestamps.append(timestamp_us)
        sample_index += 1

    return tuple(timestamps)


def _validated_fps_fraction(sample_fps: float) -> Fraction:
    """Validate and exactly represent a user-facing decimal fps value."""

    if not math.isfinite(sample_fps):
        raise ValueError("sample_fps must be finite")

    if not MIN_SAMPLE_FPS <= sample_fps <= MAX_SAMPLE_FPS:
        raise ValueError(
            f"sample_fps must be between " f"{MIN_SAMPLE_FPS} and {MAX_SAMPLE_FPS}"
        )

    return Fraction(str(sample_fps))
