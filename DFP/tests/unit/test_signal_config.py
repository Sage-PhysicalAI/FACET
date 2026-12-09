import math

import pytest

from dfp.lerobot.signal_config import (
    build_signal_spec,
    build_signal_specs,
    validate_signal_features,
    validate_signal_specs,
)
from dfp.lerobot.signals import SignalSpec


def _raw_signal(**overrides):
    value = {
        "source_key": "observation.state",
        "include_dims": None,
        "scale": None,
        "dim_names": None,
        "roles": None,
        "orientation": [],
    }
    value.update(overrides)
    return value


def test_build_signal_specs_copies_mutable_config_values():
    raw = _raw_signal(
        include_dims=[0, 1, 2],
        scale=[1.0, 2.0, 3.0],
        dim_names=["x", "y", "z"],
        roles=["ee_pos"] * 3,
        orientation=[
            {
                "dims": [0, 1, 2],
                "representation": "rpy",
                "unit": "deg",
                "quat_order": "xyzw",
                "output_name": "wrist",
            }
        ],
    )

    specs = build_signal_specs({"state": raw})
    raw["include_dims"].append(3)
    raw["orientation"][0]["dims"].append(3)

    assert specs["state"] == build_signal_spec(
        _raw_signal(
            include_dims=[0, 1, 2],
            scale=[1.0, 2.0, 3.0],
            dim_names=["x", "y", "z"],
            roles=["ee_pos"] * 3,
            orientation=[
                {
                    "dims": [0, 1, 2],
                    "representation": "rpy",
                    "unit": "deg",
                    "quat_order": "xyzw",
                    "output_name": "wrist",
                }
            ],
        )
    )


@pytest.mark.parametrize(
    ("signals", "message"),
    [
        ({}, "dataset.signals must be non-empty"),
        ({"..": SignalSpec(source_key="state")}, "illegal signal name"),
        ({"state": SignalSpec(source_key="")}, "source_key must be non-empty"),
        (
            {"state": SignalSpec(source_key="state", include_dims=[0, 0])},
            "include_dims has duplicates",
        ),
        (
            {"state": SignalSpec(source_key="state", include_dims=[True])},
            "include_dims must be non-negative ints",
        ),
        (
            {
                "state": SignalSpec(
                    source_key="state", include_dims=[0, 1], roles=["joint"]
                )
            },
            "roles length != selected dims",
        ),
        (
            {"state": SignalSpec(source_key="state", scale=[math.inf])},
            "scale must be finite",
        ),
    ],
)
def test_validate_signal_specs_rejects_invalid_static_config(signals, message):
    with pytest.raises(ValueError, match=message):
        validate_signal_specs(signals)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ({}, "not in dataset features"),
        ({"observation.state": [1, 2]}, "must be a mapping"),
        ({"observation.state": {"shape": [True]}}, "positive-int list"),
        (
            {
                "observation.state": {
                    "shape": [3],
                    "names": {"arm": ["j0", "j1"]},
                }
            },
            "names length",
        ),
    ],
)
def test_validate_signal_features_rejects_invalid_metadata(features, message):
    signals = {"state": SignalSpec(source_key="observation.state")}
    with pytest.raises(ValueError, match=message):
        validate_signal_features(signals, features)


def test_serialize_signal_spec_round_trips():
    from dfp.lerobot.signal_config import build_signal_spec, serialize_signal_spec
    from dfp.lerobot.signals import OrientationGroupSpec, SignalSpec

    spec = SignalSpec(
        source_key="observation.state",
        include_dims=[0, 1, 2, 3, 4, 5],
        scale=[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        dim_names=["a.x", "a.y", "a.z", "a.roll", "a.pitch", "a.yaw"],
        roles=["ee_pos", "ee_pos", "ee_pos", "ee_rot", "ee_rot", "ee_rot"],
        orientation=[
            OrientationGroupSpec(
                dims=[3, 4, 5],
                representation="rpy",
                unit="deg",
                quat_order="xyzw",
                output_name="a.orientation",
            )
        ],
    )
    assert build_signal_spec(serialize_signal_spec(spec)) == spec


def test_serialize_signal_spec_keeps_quaternion_fields():
    from dfp.lerobot.signal_config import build_signal_spec, serialize_signal_spec
    from dfp.lerobot.signals import OrientationGroupSpec, SignalSpec

    spec = SignalSpec(
        source_key="observation.state",
        orientation=[
            OrientationGroupSpec(
                dims=[0, 1, 2, 3],
                representation="quaternion",
                unit="rad",
                quat_order="wxyz",
                output_name=None,
            )
        ],
    )
    assert build_signal_spec(serialize_signal_spec(spec)) == spec
