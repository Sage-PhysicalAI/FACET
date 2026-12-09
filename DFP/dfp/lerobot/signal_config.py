"""Construction, validation, and serialization for signal configs."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

from ..utils.names import has_portable_name_chars
from .meta import flatten_feature_names
from .signals import OrientationGroupSpec, SignalSpec


def build_signal_spec(value: Mapping[str, Any]) -> SignalSpec:
    """Build an independent signal specification from resolved config values."""

    return SignalSpec(
        source_key=value["source_key"],
        include_dims=(
            list(value["include_dims"])
            if value.get("include_dims") is not None
            else None
        ),
        scale=(list(value["scale"]) if value.get("scale") is not None else None),
        dim_names=(
            list(value["dim_names"]) if value.get("dim_names") is not None else None
        ),
        roles=(list(value["roles"]) if value.get("roles") is not None else None),
        orientation=[
            OrientationGroupSpec(
                dims=list(group["dims"]),
                representation=group["representation"],
                unit=group["unit"],
                quat_order=group["quat_order"],
                output_name=group.get("output_name"),
            )
            for group in value["orientation"]
        ],
    )


def build_signal_specs(
    values: Mapping[str, Mapping[str, Any]],
) -> dict[str, SignalSpec]:
    """Build all named signal specifications while preserving declaration order."""

    return {name: build_signal_spec(value) for name, value in values.items()}


def validate_signal_specs(signals: Mapping[str, SignalSpec]) -> None:
    """Validate signal rules that do not depend on dataset metadata."""

    if not signals:
        raise ValueError("dataset.signals must be non-empty")
    for signal_name, spec in signals.items():
        if not has_portable_name_chars(signal_name) or signal_name in (".", ".."):
            raise ValueError(f"illegal signal name {signal_name!r}")
        if not spec.source_key:
            raise ValueError(f"signal {signal_name!r}: source_key must be non-empty")
        if spec.include_dims is not None:
            if len(set(spec.include_dims)) != len(spec.include_dims):
                raise ValueError(f"signal {signal_name!r}: include_dims has duplicates")
            if any(type(dim) is not int or dim < 0 for dim in spec.include_dims):
                raise ValueError(
                    f"signal {signal_name!r}: include_dims must be non-negative ints"
                )
            selected = len(spec.include_dims)
            for field_name in ("scale", "dim_names", "roles"):
                field_value = getattr(spec, field_name)
                if field_value is not None and len(field_value) != selected:
                    raise ValueError(
                        f"signal {signal_name!r}: {field_name} length != selected dims"
                    )
        if spec.scale is not None and any(
            not math.isfinite(value) for value in spec.scale
        ):
            raise ValueError(f"signal {signal_name!r}: scale must be finite")


def validate_signal_features(
    signals: Mapping[str, SignalSpec], features: Mapping[str, Any]
) -> None:
    """Validate signal source features against dataset metadata."""

    for signal_name, spec in signals.items():
        feature = features.get(spec.source_key)
        if feature is None:
            raise ValueError(
                f"signal {signal_name!r}: source_key {spec.source_key!r} not in "
                "dataset features"
            )
        if not isinstance(feature, dict):
            raise ValueError(
                f"signal {signal_name!r}: feature {spec.source_key!r} must be a mapping"
            )
        shape = feature.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 1
            or any(type(size) is not int or size <= 0 for size in shape)
        ):
            raise ValueError(
                f"signal {signal_name!r}: feature shape must describe one vector "
                f"dimension as a positive-int list, got {shape!r}"
            )
        dimension = shape[0]
        names = flatten_feature_names(feature, dimension)
        if len(names) != dimension:
            raise ValueError(
                f"signal {signal_name!r}: feature shape {shape} inconsistent with "
                f"names length {len(names)}"
            )


def serialize_signal_spec(spec: SignalSpec) -> dict[str, Any]:
    """Serialize a signal spec so build_signal_spec can rebuild it exactly.

    Every field is emitted unconditionally: this output is meant to be read
    back, not compared for equivalence. asdict recurses into the nested
    OrientationGroupSpec dataclasses and deep-copies every list, so a field
    added to either dataclass reaches the published manifest without a
    second, hand-maintained copy of the field list here.
    """

    return dataclasses.asdict(spec)
