import numpy as np
import pytest

from dfp.utils.rotation import (
    align_quat_hemisphere,
    continuize_rotvec,
    quat_to_rotvec,
    rpy_to_quat,
    rotvec_to_quat,
)

TWO_PI = 2 * np.pi


def _cont(v, valid=None):
    v = np.asarray(v, dtype=np.float64)
    if valid is None:
        valid = np.ones(len(v), dtype=bool)
    return continuize_rotvec(v, valid)


# ---------- Representation conversion ----------


def test_rpy_roll_only():
    q = rpy_to_quat(np.array([[np.pi / 2, 0.0, 0.0]]))
    np.testing.assert_allclose(quat_to_rotvec(q), [[np.pi / 2, 0, 0]], atol=1e-12)


def test_rpy_yaw_only():
    q = rpy_to_quat(np.array([[0.0, 0.0, np.pi / 2]]))
    np.testing.assert_allclose(quat_to_rotvec(q), [[0, 0, np.pi / 2]], atol=1e-12)


def test_rpy_composed_rz_rx():
    # Rz(pi/2) * Rx(pi/2) has axis (1,1,1)/sqrt(3) and angle 2*pi/3.
    q = rpy_to_quat(np.array([[np.pi / 2, 0.0, np.pi / 2]]))
    expected = (2 * np.pi / 3) * np.ones(3) / np.sqrt(3)
    np.testing.assert_allclose(quat_to_rotvec(q)[0], expected, atol=1e-12)


def test_rotvec_to_quat_known_rotations():
    q = rotvec_to_quat(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2], [np.pi, 0.0, 0.0]])
    )
    assert np.array_equal(q[0], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(q[1], [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12)
    np.testing.assert_allclose(q[2], [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_rotvec_to_quat_unit_norm_and_roundtrip():
    rng = np.random.default_rng(0)
    axis = rng.normal(size=(4000, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    rotvec = axis * rng.uniform(0.0, np.pi, (4000, 1))
    q = rotvec_to_quat(rotvec)
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(quat_to_rotvec(q), rotvec, atol=1e-12)


def test_rotvec_to_quat_small_angles_stay_finite():
    rng = np.random.default_rng(1)
    axis = rng.normal(size=(4000, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    tiny = axis * 10.0 ** rng.uniform(-200, -8, (4000, 1))
    q = rotvec_to_quat(tiny)
    assert np.isfinite(q).all()
    # sin(a / 2) / a is 1 / 2 to first order, so the vector part is v / 2.
    np.testing.assert_allclose(q[:, :3], tiny / 2, rtol=1e-6, atol=0)


def test_quat_principal_range_and_pi_axis_sign():
    # Rotations of pi around -x and +x are identical; choose the positive axis.
    q_neg = np.array([[-1.0, 0.0, 0.0, 0.0]])
    v = quat_to_rotvec(q_neg)
    np.testing.assert_allclose(v, [[np.pi, 0, 0]], atol=1e-12)


def test_all_zero_quaternion_yields_nan_not_identity():
    # An all-zero quaternion has finite components, so it passes group validity
    # and reaches here as nan after the caller's norm division. nan must not be
    # mistaken for the identity rotation, whose sine also fails a `>=` test.
    q = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    with np.errstate(invalid="ignore"):
        out = quat_to_rotvec(q)
    assert np.isnan(out[0]).all()
    assert np.array_equal(out[1], np.zeros(3))


def test_quat_hemisphere_alignment():
    q = np.array(
        [[0.0, 0.0, np.sin(0.1), np.cos(0.1)], [0.0, 0.0, -np.sin(0.11), -np.cos(0.11)]]
    )  # Same rotation with the opposite quaternion sign.
    aligned = align_quat_hemisphere(q)
    assert np.dot(aligned[0], aligned[1]) > 0


def test_quat_dot_zero_deterministic():
    # A zero adjacent dot product does not trigger the strict negative-sign flip.
    q = np.array([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    aligned = align_quat_hemisphere(q)
    np.testing.assert_array_equal(aligned, q)


# ---------- Continuity ----------


def test_continuize_cross_pi():
    v = np.array([[3.13, 0, 0], [-3.13, 0, 0]])
    r = _cont(v)
    # -3.13 + 2*pi is the equivalent value nearest 3.13.
    np.testing.assert_allclose(r.values[1], [-3.13 + TWO_PI, 0, 0], atol=1e-12)
    assert not r.branch_ambiguous


def test_continuize_multi_turn_beyond_4pi():
    # Five turns around a fixed x axis remain monotonic after unwrapping.
    angles = np.arange(0.0, 5 * TWO_PI, 0.3)
    principal = ((angles + np.pi) % TWO_PI) - np.pi
    v = np.zeros((len(angles), 3))
    v[:, 0] = principal
    # Flip the axis for negative principal values to keep the +x representation.
    v[:, 0] = np.abs(principal) * np.sign(principal)
    r = _cont(np.where(v[:, [0]] < 0, -v, v) * np.sign(v[:, [0]] + 1e-300))
    steps = np.diff(r.values[:, 0])
    assert np.all(np.abs(steps - 0.3) < 1e-9)
    assert not r.branch_ambiguous and r.large_step_count == 0
    assert r.values[-1, 0] > 4 * np.pi


def test_continuize_zero_rotvec_uses_prev_axis():
    v = np.array([[1.0, 0, 0], [0.0, 0, 0], [1.2, 0, 0]])
    r = _cont(v)
    np.testing.assert_allclose(r.values[1], [0, 0, 0], atol=1e-12)
    assert not r.branch_ambiguous


def test_equidistant_tiebreak_half_to_even():
    # Half-to-even gives k0=0. Equidistant zero and 2*pi candidates are resolved
    # by the (distance, |k|, k) tie break, selecting k=0.
    v = np.array([[np.pi, 0, 0], [0.0, 0, 0]])
    r = _cont(v)
    np.testing.assert_allclose(r.values[1], [0, 0, 0], atol=1e-12)


# ---------- Branch ambiguity detection ----------


def test_identity_branch_axis_change_detected():
    # Switching from a full x rotation to a small y rotation is branch-ambiguous.
    v = np.array([[TWO_PI - 0.05, 0, 0], [0.0, 0.06, 0.0]])
    r = _cont(v)
    assert r.branch_ambiguous and r.jump_indices == [1]


@pytest.mark.parametrize("prev_angle", [TWO_PI - 0.04, TWO_PI, TWO_PI + 0.04])
def test_identity_branch_neighborhood(prev_angle):
    v = np.array([[prev_angle, 0, 0], [0.0, 0.05, 0.0]])
    assert _cont(v).branch_ambiguous


def test_miss_regression_small_axis_tilt_hits():
    # An axis change just above the angular tolerance must be detected.
    alpha = 0.1 + 0.01
    axis = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    v = np.array([[TWO_PI - 0.02, 0, 0], list(0.05 * axis)])
    assert _cont(v).branch_ambiguous


def test_exact_tolerance_not_hit():
    # Equality at the 0.1 threshold does not satisfy the strict comparison.
    alpha = 0.1
    axis = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    v = np.array([[TWO_PI - 0.02, 0, 0], list(0.05 * axis)])
    assert not _cont(v).branch_ambiguous


def test_false_positive_regression_pi_axes_70deg():
    # Two principal pi rotations with k=0 are not a branch jump.
    a70 = np.deg2rad(70)
    v = np.array([[np.pi, 0, 0], [np.pi * np.cos(a70), np.pi * np.sin(a70), 0.0]])
    r = _cont(v)
    assert not r.branch_ambiguous
    assert r.large_step_count == 1


def test_false_positive_regression_selected_axis():
    # Equivalent fixed-axis values on opposite principal branches unwrap
    # continuously and must not be marked ambiguous.
    v = np.array([[TWO_PI - 0.08, 0, 0], [-0.05, 0, 0]])
    r = _cont(v)
    assert not r.branch_ambiguous
    np.testing.assert_allclose(r.values[1], [TWO_PI - 0.05, 0, 0], atol=1e-12)


def test_invalid_samples_skipped():
    valid = np.array([True, False, True])
    v = np.array([[3.13, 0, 0], [999.0, 0, 0], [-3.13, 0, 0]])
    r = continuize_rotvec(v, valid)
    np.testing.assert_allclose(r.values[2], [-3.13 + TWO_PI, 0, 0], atol=1e-12)
    np.testing.assert_array_equal(r.values[1], v[1])


def test_false_positive_regression_quasi_static_identity():
    # Near-identity samples with rapidly changing axes have no branch memory
    # while the previous magnitude remains at most pi.
    v = np.array([[0.05, 0, 0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05], [0.05, 0, 0]])
    r = _cont(v)
    assert not r.branch_ambiguous and r.jump_indices == []
