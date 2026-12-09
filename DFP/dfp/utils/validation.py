"""Small validation primitives shared across configuration domains."""

from __future__ import annotations

import math
from numbers import Integral
from typing import Any


def is_strict_int(value: Any) -> bool:
    """Return true for integers while rejecting bool, an int subclass."""

    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_int_at_least(value: Any, minimum: int) -> bool:
    return is_strict_int(value) and value >= minimum


def is_finite_number(value: Any) -> bool:
    """Return true for a finite, non-boolean int or float.

    math.isfinite raises OverflowError on a Python int outside float range
    (e.g. a JSON integer with no upper bound), so that must be caught rather
    than let through as a crash instead of a validation failure.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_integral(value: Any) -> bool:
    """Return true for non-boolean instances of ``numbers.Integral``."""

    return isinstance(value, Integral) and not isinstance(value, bool)


def coerce_integral_at_least(value: Any, field: str, minimum: int) -> int:
    """Validate an Integral value and normalize it to a built-in ``int``."""

    if not is_integral(value):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {result}")
    return result


def require(condition: bool, message: str) -> None:
    """Raise ``ValueError`` with ``message`` when ``condition`` is false."""

    if not condition:
        raise ValueError(message)


def require_strict_int_at_least(value: Any, field: str, minimum: int) -> None:
    require(
        is_strict_int_at_least(value, minimum),
        f"{field} must be int >= {minimum}, got {value!r}",
    )
