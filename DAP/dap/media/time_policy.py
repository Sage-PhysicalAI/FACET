"""Source-clock matching between numeric data rows and physical video frames."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, fields
import math
from typing import Any


@dataclass(frozen=True)
class TimePolicy:
    """Declare the clocks that match numeric data rows to physical video frames.

    Each row queries the clock named by ``numeric_key``, or every clock in
    ``fallback_keys`` when that value is absent. It is matched to the trusted
    sidecar frame that minimizes the maximum clock error, accepted when that
    error is below ``tolerance_ns`` (or at most it, when ``inclusive``).
    """

    numeric_key: str | None
    video_key: str
    tolerance_ns: int
    unit: str = "ns"
    statuses: tuple[str, ...] = ()
    fallback_keys: tuple[str, ...] = ()
    inclusive: bool = False

    @classmethod
    def from_declaration(cls, value: dict[str, Any]) -> TimePolicy:
        """Build the policy declared by a dataset's ``source.time_policy``."""
        return cls(**validate_time_policy(value))

    def nanoseconds(self, value: int | float | None) -> int | None:
        """Keep absolute nanoseconds integral; convert relative seconds once."""
        if value is None:
            return None
        if self.unit == "ns":
            if type(value) is not int:
                raise ValueError("Source nanosecond timestamps must be integers")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Source seconds must be finite numbers")
        return round(value * 1_000_000_000)

    def queries(self, row: dict[str, Any]) -> list[int] | None:
        """Use the primary clock, or every fallback clock when it is absent."""
        value = row.get(self.numeric_key) if self.numeric_key else None
        values = [value] if value is not None else [row.get(key) for key in self.fallback_keys]
        if not values or any(value is None for value in values):
            return None
        return [self.nanoseconds(value) for value in values]


def validate_time_policy(value: Any) -> dict[str, Any]:
    """Validate and normalize the ``source.time_policy`` declaration of a dataset.

    Args:
        value: The ``time_policy`` mapping of a dataset YAML.

    Returns:
        The normalized declaration.

    Raises:
        ValueError: A field is missing, unknown or has the wrong type.
    """
    names = {field.name for field in fields(TimePolicy)}
    if not isinstance(value, dict) or set(value) - names or not {"video_key", "tolerance_ns"} <= set(value):
        raise ValueError(f"time_policy requires video_key and tolerance_ns; allowed fields: {sorted(names)}")

    def column(item: Any, context: str, *, optional: bool = False) -> str | None:
        if optional and item is None:
            return None
        if not isinstance(item, str) or not item:
            raise ValueError(f"time_policy.{context} must name a source column")
        return item

    def columns(item: Any, context: str) -> tuple[str, ...]:
        if not isinstance(item, list) or any(not isinstance(name, str) or not name for name in item):
            raise ValueError(f"time_policy.{context} must list source columns")
        return tuple(item)

    tolerance = value["tolerance_ns"]
    if isinstance(tolerance, bool) or not isinstance(tolerance, int) or tolerance <= 0:
        raise ValueError("time_policy.tolerance_ns must be a positive integer")
    unit = value.get("unit", "ns")
    if unit not in {"ns", "s"}:
        raise ValueError("time_policy.unit must be ns or s")
    inclusive = value.get("inclusive", False)
    if type(inclusive) is not bool:
        raise ValueError("time_policy.inclusive must be a YAML boolean")
    return {"numeric_key": column(value.get("numeric_key"), "numeric_key", optional=True),
            "video_key": column(value["video_key"], "video_key"), "tolerance_ns": tolerance, "unit": unit,
            "statuses": columns(value.get("statuses", []), "statuses"),
            "fallback_keys": columns(value.get("fallback_keys", []), "fallback_keys"), "inclusive": inclusive}


class VideoMatcher:
    """Match all query clocks, with deterministic earlier-time/frame tie breaks."""

    def __init__(self, rows: list[dict[str, Any]], policy: TimePolicy) -> None:
        """Index trusted rows without converting integral clocks to floats."""
        self.policy = policy
        by_time = {}
        for row in rows:
            if policy.statuses and row.get('mapping_status') not in policy.statuses:
                continue
            timestamp = policy.nanoseconds(row.get(policy.video_key))
            if timestamp is None:
                continue
            previous = by_time.get(timestamp)
            if previous is None or row['video_frame_index'] < previous['video_frame_index']:
                by_time[timestamp] = row
        self.times = sorted(by_time)
        self.rows = [by_time[value] for value in self.times]

    def match(self, queries: list[int] | None) -> tuple[dict[str, Any] | None, int | None]:
        """Minimize the maximum clock error, then enforce the declared tolerance."""
        if not queries or not self.times:
            return None, None
        low, high = min(queries), max(queries)
        midpoint_floor = (low + high) // 2
        index = bisect_left(self.times, midpoint_floor)
        candidates = range(max(0, index - 1), min(len(self.times), index + 2))
        best = min(candidates, key=lambda i: (max(abs(self.times[i] - low), abs(self.times[i] - high)),
                                               self.times[i], self.rows[i]['video_frame_index']))
        error = max(abs(self.times[best] - low), abs(self.times[best] - high))
        valid = error <= self.policy.tolerance_ns if self.policy.inclusive else error < self.policy.tolerance_ns
        return (self.rows[best] if valid else None), error
