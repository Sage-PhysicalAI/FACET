import numpy as np
import pytest

from dfp.lerobot.signals import (
    OrientationGroupSpec,
    SignalSpec,
    build_signal,
    derive_layout,
    infer_role,
)

NAMES6 = ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw"]


def _spec(**kw):
    defaults = dict(source_key="observation.state")
    defaults.update(kw)
    return SignalSpec(**defaults)


# ---------- Role inference ----------


@pytest.mark.parametrize(
    "name,role",
    [
        ("ee.velocity.x", "velocity"),
        ("joint_velocity", "velocity"),
        ("gripper.pos", "gripper"),
        ("left_finger", "hand"),
        ("joint_3.pos", "joint"),
        ("ee.roll", "ee_rot"),
        ("ee.x", "ee_pos"),
        ("battery", "other"),
    ],
)
def test_role_priority(name, role):
    assert infer_role(name)[0] == role


def test_role_conflict_recorded():
    role, hits = infer_role("gripper_joint.pos")
    assert role == "gripper" and len(hits) > 1


# ---------- Layout derivation ----------


def test_layout_rpy_replacement():
    spec = _spec(
        orientation=[OrientationGroupSpec(dims=[3, 4, 5], representation="rpy")]
    )
    layout = derive_layout(spec, NAMES6)
    assert layout.final_names == [
        "ee.x",
        "ee.y",
        "ee.z",
        "ee.rotvec_x",
        "ee.rotvec_y",
        "ee.rotvec_z",
    ]
    assert layout.final_roles[3:] == ["ee_rot"] * 3


def test_layout_quaternion_changes_width():
    names = [f"q{i}" for i in range(4)] + ["grip"]
    spec = _spec(
        orientation=[
            OrientationGroupSpec(
                dims=[0, 1, 2, 3], representation="quaternion", output_name="wrist"
            )
        ]
    )
    layout = derive_layout(spec, names)
    assert layout.final_names == [
        "wrist.rotvec_x",
        "wrist.rotvec_y",
        "wrist.rotvec_z",
        "grip",
    ]


def test_layout_order_independent_of_yaml_declaration():
    names = [f"a{i}" for i in range(3)] + [f"b{i}" for i in range(3)]
    g_low = OrientationGroupSpec(
        dims=[0, 1, 2], representation="rpy", output_name="low"
    )
    g_high = OrientationGroupSpec(
        dims=[3, 4, 5], representation="rpy", output_name="high"
    )
    l1 = derive_layout(_spec(orientation=[g_low, g_high]), names)
    l2 = derive_layout(_spec(orientation=[g_high, g_low]), names)
    assert l1.final_names == l2.final_names


def test_output_name_fallback_common_prefix():
    spec = _spec(
        orientation=[OrientationGroupSpec(dims=[3, 4, 5], representation="rpy")]
    )
    layout = derive_layout(spec, NAMES6)
    assert layout.final_names[3] == "ee.rotvec_x"


def test_output_name_fallback_orient_k():
    names = ["alpha", "beta", "gamma"]
    spec = _spec(
        orientation=[OrientationGroupSpec(dims=[0, 1, 2], representation="rpy")]
    )
    layout = derive_layout(spec, names)
    assert layout.final_names[0] == "orient0.rotvec_x"


@pytest.mark.parametrize(
    "bad_kw,err",
    [
        (
            dict(
                orientation=[OrientationGroupSpec(dims=[3, 5, 4], representation="rpy")]
            ),
            "contiguous",
        ),
        (
            dict(orientation=[OrientationGroupSpec(dims=[3, 4], representation="rpy")]),
            "3",
        ),
        (
            dict(
                orientation=[
                    OrientationGroupSpec(dims=[0, 1, 2], representation="rpy"),
                    OrientationGroupSpec(dims=[2, 3, 4], representation="rpy"),
                ]
            ),
            "overlap",
        ),
        (dict(include_dims=[0, 0, 1]), "duplicate"),
        (dict(scale=[1.0]), "length"),
    ],
)
def test_layout_validation_rejects(bad_kw, err):
    with pytest.raises(ValueError, match=err):
        derive_layout(_spec(**bad_kw), NAMES6)


def test_empty_orientation_dims_has_clear_error():
    with pytest.raises(ValueError, match="non-empty"):
        derive_layout(
            _spec(orientation=[OrientationGroupSpec(dims=[], representation="rpy")]),
            NAMES6,
        )


@pytest.mark.parametrize("bad", [1.5, "1", True])
def test_include_dims_rejects_non_integer_library_inputs(bad):
    with pytest.raises(ValueError, match="must be ints"):
        derive_layout(_spec(include_dims=[0, bad]), NAMES6)


@pytest.mark.parametrize("bad", [1.5, "1", True])
def test_orientation_dims_rejects_non_integer_library_inputs(bad):
    with pytest.raises(ValueError, match="must be ints"):
        derive_layout(
            _spec(
                orientation=[
                    OrientationGroupSpec(dims=[0, 1, bad], representation="rpy")
                ]
            ),
            NAMES6,
        )


def test_quaternion_scale_must_be_one():
    names = [f"q{i}" for i in range(4)]
    spec = _spec(
        scale=[1.0, 1.0, 2.0, 1.0],
        orientation=[
            OrientationGroupSpec(dims=[0, 1, 2, 3], representation="quaternion")
        ],
    )
    with pytest.raises(ValueError, match="scale"):
        derive_layout(spec, names)


def test_explicit_roles_with_quaternion_group():
    # Explicit roles apply only to non-orientation dimensions.
    names = [f"q{i}" for i in range(4)] + ["grip"]
    spec = _spec(
        roles=["other", "other", "other", "other", "hand"],
        orientation=[
            OrientationGroupSpec([0, 1, 2, 3], "quaternion", output_name="wrist")
        ],
    )
    layout = derive_layout(spec, names)
    assert layout.final_roles == ["ee_rot", "ee_rot", "ee_rot", "hand"]


# ---------- build_signal ----------


def test_representation_invariance_rpy_rad_vs_deg():
    T = 20
    rng = np.random.default_rng(0)
    rpy = np.cumsum(rng.normal(0, 0.02, (T, 3)), axis=0)
    pos = np.zeros((T, 3))
    raw_rad = np.hstack([pos, rpy])
    raw_deg = np.hstack([pos, np.rad2deg(rpy)])
    spec_rad = _spec(orientation=[OrientationGroupSpec([3, 4, 5], "rpy", unit="rad")])
    spec_deg = _spec(orientation=[OrientationGroupSpec([3, 4, 5], "rpy", unit="deg")])
    out_rad = build_signal(raw_rad, spec_rad, derive_layout(spec_rad, NAMES6))
    out_deg = build_signal(raw_deg, spec_deg, derive_layout(spec_deg, NAMES6))
    # Values must match exactly one unit conversion.
    np.testing.assert_allclose(out_deg.values, out_rad.values, atol=1e-10)


def test_quat_order_misconfig_detectable():
    from dfp.utils.rotation import rpy_to_quat

    T = 10
    rpy = np.cumsum(np.full((T, 3), 0.03), axis=0)
    q_xyzw = rpy_to_quat(rpy)
    names = [f"q{i}" for i in range(4)]
    spec_ok = _spec(
        orientation=[
            OrientationGroupSpec([0, 1, 2, 3], "quaternion", quat_order="xyzw")
        ]
    )
    spec_bad = _spec(
        orientation=[
            OrientationGroupSpec([0, 1, 2, 3], "quaternion", quat_order="wxyz")
        ]
    )
    ok = build_signal(q_xyzw, spec_ok, derive_layout(spec_ok, names))
    bad = build_signal(q_xyzw, spec_bad, derive_layout(spec_bad, names))
    assert not np.allclose(ok.values, bad.values, atol=1e-6)


def test_plain_nonfinite_values_and_validity_are_preserved():
    raw = np.array(
        [
            [1.0, np.nan, np.nan],
            [np.nan, np.inf, np.nan],
            [3.0, -np.inf, np.nan],
        ]
    )
    names = ["a", "b", "c"]
    spec = _spec()
    out = build_signal(raw, spec, derive_layout(spec, names))
    np.testing.assert_array_equal(np.isfinite(out.values), np.isfinite(raw))
    np.testing.assert_array_equal(np.isnan(out.values), np.isnan(raw))
    np.testing.assert_array_equal(np.isposinf(out.values), np.isposinf(raw))
    np.testing.assert_array_equal(np.isneginf(out.values), np.isneginf(raw))
    np.testing.assert_array_equal(out.finite_mask, np.isfinite(raw))
    np.testing.assert_array_equal(out.valid_dims, [True, False, False])


def test_orientation_invalid_frames_remain_nan():
    raw = np.array(
        [
            [3.13, 0.0, 0.0],
            [np.nan, np.nan, np.nan],
            [-3.13, 0.0, 0.0],
        ]
    )
    names = ["r", "p", "y"]
    spec = _spec(orientation=[OrientationGroupSpec([0, 1, 2], "rpy")])
    out = build_signal(raw, spec, derive_layout(spec, names))
    assert np.isnan(out.values[1]).all()
    assert not out.finite_mask[1].any()
    assert out.valid_dims.all()


def test_all_invalid_orientation_is_nan_and_invalid():
    raw = np.full((8, 3), np.nan)
    names = ["r", "p", "y"]
    spec = _spec(orientation=[OrientationGroupSpec([0, 1, 2], "rpy")])
    out = build_signal(raw, spec, derive_layout(spec, names))
    assert np.isnan(out.values).all()
    assert not out.finite_mask.any()
    assert not out.valid_dims.any()
    assert out.metrics["orientation_groups"]["0"]["invalid_reason"] == (
        "no_valid_samples"
    )


def test_branch_ambiguous_invalidates_dims():
    two_pi = 2 * np.pi
    rot = np.array([[two_pi - 0.05, 0, 0], [0.0, 0.06, 0.0]])
    names = ["rx", "ry", "rz"]
    spec = _spec(orientation=[OrientationGroupSpec([0, 1, 2], "rotvec")])
    out = build_signal(rot, spec, derive_layout(spec, names))
    assert not out.valid_dims.any()
    g = out.metrics["orientation_groups"]["0"]
    assert g["branch_ambiguous"] and g["jump_indices"] == [1]


def test_scale_applied_before_unit():
    # Scaling precedes conversion from degrees to radians.
    raw = np.array([[10.0, 0.0, 0.0]])
    names = ["r", "p", "y"]
    spec = _spec(
        scale=[2.0, 1.0, 1.0],
        orientation=[OrientationGroupSpec([0, 1, 2], "rpy", unit="deg")],
    )
    out = build_signal(raw, spec, derive_layout(spec, names))
    assert abs(out.values[0, 0] - np.deg2rad(20.0)) < 1e-10


def test_role_conflicts_only_record_actual_keyword_inference():
    raw = np.zeros((4, 1))
    names = ["gripper_joint.pos"]
    inferred = _spec()
    inferred_out = build_signal(raw, inferred, derive_layout(inferred, names))
    assert inferred_out.metrics["role_conflicts"]

    explicit = _spec(roles=["other"])
    explicit_out = build_signal(raw, explicit, derive_layout(explicit, names))
    assert explicit_out.metrics["role_conflicts"] == []

    orientation = _spec(
        orientation=[
            OrientationGroupSpec([0, 1, 2], "rpy", output_name="gripper_joint")
        ]
    )
    orient_raw = np.zeros((4, 3))
    orient_names = ["r", "p", "y"]
    orientation_out = build_signal(
        orient_raw, orientation, derive_layout(orientation, orient_names)
    )
    assert orientation_out.metrics["role_conflicts"] == []
