"""Shared filter interfaces, result validation, and policy resolution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, ClassVar

import numpy as np

from ..io.results import PREFIX_FIELDS
from ..utils.robust import interpolate_nonfinite
from ..utils.validation import is_strict_int, require


def interpolate_stage_signal(values: np.ndarray) -> tuple[np.ndarray, dict]:
    finite = np.isfinite(values)
    filled, has_finite = interpolate_nonfinite(values)
    fillable = (~finite) & has_finite[None, :]
    audit = {
        "filled_values": int(fillable.sum()),
        "all_invalid_dims": [int(dim) for dim in np.flatnonzero(~has_finite)],
    }
    return filled, audit


class StageStatus(Enum):
    PASS = "pass"
    FILTER = "filter"
    NOT_APPLICABLE = "not_applicable"
    FAILED = "failed"


@dataclass
class StageResult:
    status: StageStatus
    keep_segments: list[list[int]] | None
    metrics: dict = field(default_factory=dict)
    error: str | None = None
    events: list[dict] = field(default_factory=list)

    @staticmethod
    def na(reason: str, length: int) -> "StageResult":
        return StageResult(
            status=StageStatus.NOT_APPLICABLE,
            keep_segments=[[0, length]],
            metrics={"na_reason": reason},
        )


def validate_stage_result(
    result: StageResult,
    unit: str,
    length: int,
    *,
    episode_index: int,
    stage_name: str,
) -> None:
    if not isinstance(result, StageResult):
        raise TypeError(
            f"filter.evaluate() must return StageResult, got {type(result).__name__}"
        )
    if not isinstance(result.status, StageStatus):
        raise TypeError(
            f"StageResult.status must be StageStatus, got {result.status!r}"
        )
    if not isinstance(result.metrics, dict):
        raise TypeError("StageResult.metrics must be a mapping")
    if result.error is not None and not isinstance(result.error, str):
        raise TypeError("StageResult.error must be a string or null")
    if not isinstance(result.events, list) or any(
        not isinstance(event, dict) for event in result.events
    ):
        raise TypeError("StageResult.events must be a list of mappings")
    required = set(PREFIX_FIELDS)
    for event in result.events:
        missing = sorted(required - set(event))
        if missing:
            raise ValueError(f"event missing required fields: {missing}")
        if not is_strict_int(event["episode_index"]):
            raise TypeError("event episode_index must be a strict int")
        if event["episode_index"] != episode_index:
            raise ValueError(
                f"event episode_index {event['episode_index']} != {episode_index}"
            )
        if type(event["stage"]) is not str or event["stage"] != stage_name:
            raise ValueError(f"event stage must equal {stage_name!r}")
        if not is_strict_int(event["frame_index"]):
            raise TypeError("event frame_index must be a strict int")
        if not 0 <= event["frame_index"] < length:
            raise ValueError(
                f"event frame_index {event['frame_index']} outside [0, {length})"
            )
        length_value = event.get("length", 1)
        if (
            not is_strict_int(length_value)
            or length_value < 1
            or event["frame_index"] + length_value > length
        ):
            raise ValueError("event length must describe a nonempty in-bounds interval")
        if "error_reason" in event and (
            not isinstance(event["error_reason"], str)
            or not event["error_reason"].strip()
        ):
            raise ValueError("event error_reason must be a nonempty string")
        for field in ("video_uri", "video_key"):
            value = event.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"event {field} must be nonempty string or null")
        bounds = event.get("video_time_range")
        if bounds is not None:
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float))
                    for v in bounds
                )
                or not np.isfinite(bounds).all()
                or not 0 <= bounds[0] <= bounds[1]
            ):
                raise ValueError(
                    "event video_time_range must be ordered finite seconds"
                )
        if not is_strict_int(event["dim"]):
            raise TypeError("event dim must be a strict int")
        if type(event["signal"]) is not str:
            raise TypeError("event signal must be a string")
        if type(event["event_type"]) is not str:
            raise TypeError("event event_type must be a string")
    segs = result.keep_segments
    if unit == "episode":
        if segs is not None:
            raise ValueError("episode-level StageResult must have keep_segments=None")
        return
    if unit != "frame":
        raise ValueError(f"unknown unit {unit!r}")
    if segs is None:
        raise ValueError("frame-level StageResult must not have keep_segments=None")
    if result.status is StageStatus.PASS and not segs:
        raise ValueError("frame PASS requires non-empty keep_segments")
    if result.status in (StageStatus.FILTER, StageStatus.FAILED) and segs != []:
        raise ValueError(f"frame {result.status.value} requires keep_segments == []")
    if result.status is StageStatus.NOT_APPLICABLE and segs != [[0, length]]:
        raise ValueError("frame NOT_APPLICABLE requires keep_segments == [[0, T)]")
    previous_end = -1
    for segment in segs:
        if not isinstance(segment, list) or len(segment) != 2:
            raise ValueError(f"frame segment must be [start, end], got {segment!r}")
        start, end = segment
        if not is_strict_int(start) or not is_strict_int(end):
            raise TypeError(f"frame segment bounds must be ints, got {segment!r}")
        if start < 0 or start >= end or end > length:
            raise ValueError(f"invalid frame segment {segment!r} for length {length}")
        if start < previous_end:
            raise ValueError("frame segments must be sorted and non-overlapping")
        previous_end = end


def resolve_not_applicable(result: StageResult, policy: str) -> StageResult:
    """Resolve a raw not-applicable result according to the stage policy."""
    if result.status is not StageStatus.NOT_APPLICABLE:
        return result
    if policy not in ("keep", "filter"):
        raise ValueError(f"not_applicable_policy must be keep|filter, got {policy!r}")
    metrics = dict(result.metrics, na_resolved=policy)
    if policy == "keep":
        return StageResult(StageStatus.PASS, result.keep_segments, metrics)
    return StageResult(StageStatus.FILTER, [], metrics)


class BaseFilter(ABC):
    unit: ClassVar[str]
    INTERPOLATION: ClassVar[str] = "none"
    REQUIRES_MEDIA: ClassVar[bool] = False

    def __init__(self, stage_name: str, config: dict[str, Any]) -> None:
        self.stage_name = stage_name
        self.config = config

    @abstractmethod
    def evaluate(self, episode: Any) -> StageResult: ...

    def preprocessing_metrics(self, signals: dict) -> dict:
        return {"interpolation": self.INTERPOLATION, "signals": signals}


def validate_not_applicable_policy(stage_name: str, config: dict[str, Any]) -> None:
    policy = config.get("not_applicable_policy")
    if policy not in ("keep", "filter"):
        raise ValueError(
            f"{stage_name}: not_applicable_policy must be keep|filter, got {policy!r}"
        )


def _return_config(config: dict[str, Any], source_path: Path) -> dict[str, Any]:
    del source_path
    return config


def _bind_dataset(config: dict[str, Any], dataset: dict[str, Any]) -> dict[str, Any]:
    del dataset
    return config


def _no_config_validation(
    stage_name: str, config: dict[str, Any], signals: dict[str, Any]
) -> None:
    del stage_name, config, signals


def _no_runtime_validation(
    stage_name: str, config: dict[str, Any], layouts: dict[str, Any]
) -> None:
    del stage_name, config, layouts


@dataclass(frozen=True)
class FilterDefinition:
    """Everything the pipeline needs to host one filter type.

    Keeping schema, resolution and validation hooks beside the filter
    implementation makes the registry the sole extension point.  The generic
    config loader consequently has no filter-name conditionals.
    """

    filter_class: type[BaseFilter]
    schema: type[Any]
    # Normalizes the merged config before validation. Receives the filter
    # YAML's own path so a filter can resolve paths declared relative to it;
    # ignore the argument when the normalization is path-independent.
    resolve_config: Callable[[dict[str, Any], Path], dict[str, Any]] = _return_config
    validate_config: Callable[[str, dict[str, Any], dict[str, Any]], None] = (
        _no_config_validation
    )
    validate_runtime: Callable[[str, dict[str, Any], dict[str, Any]], None] = (
        _no_runtime_validation
    )
    # Bind dataset-dependent resources before validation; default is a no-op.
    # Runs after collection root overrides, so filters need no CLI-specific logic.
    bind_dataset: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = (
        _bind_dataset
    )
