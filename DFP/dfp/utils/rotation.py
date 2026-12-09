"""Orientation conversions and rotation-vector continuity.

Conventions are right-handed coordinates, extrinsic x-y-z RPY with
``R = Rz(yaw) * Ry(pitch) * Rx(roll)``, internal xyzw quaternions, and
principal rotation vectors with norms in ``[0, pi]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# These radian thresholds are part of signal preprocessing behavior.
IDENTITY_EPSILON = 0.1
AXIS_CHANGE_TOLERANCE = 0.1
ZERO_NORM_EPS = 1e-12
TWO_PI = 2.0 * np.pi


def rpy_to_quat(rpy: np.ndarray) -> np.ndarray:
    """Convert ``[T, 3]`` roll-pitch-yaw values to xyzw quaternions."""
    rpy = np.asarray(rpy, dtype=np.float64)
    half = 0.5 * rpy
    cr, cp, cy = np.cos(half[:, 0]), np.cos(half[:, 1]), np.cos(half[:, 2])
    sr, sp, sy = np.sin(half[:, 0]), np.sin(half[:, 1]), np.sin(half[:, 2])
    # q = qz(yaw) ⊗ qy(pitch) ⊗ qx(roll)
    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y = cy * sp * cr + sy * cp * sr
    z = sy * cp * cr - cy * sp * sr
    return np.stack([x, y, z, w], axis=1)


def align_quat_hemisphere(q: np.ndarray) -> np.ndarray:
    """Flip quaternions when an adjacent dot product is strictly negative."""
    q = np.array(q, dtype=np.float64, copy=True)
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] = -q[i]
    return q


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Convert ``[T, 3]`` rotation vectors to unit xyzw quaternions.

    A rotation vector is ``angle * axis`` in radians, so the zero vector is
    the identity.
    """
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=1)
    half = 0.5 * angle
    # sin(angle / 2) / angle tends to 1 / 2 at the identity; keep that point
    # finite instead of dividing zero by zero.
    nonzero = angle != 0.0
    scale = np.where(nonzero, np.sin(half) / np.where(nonzero, angle, 1.0), 0.5)
    return np.stack(
        [
            rotvec[:, 0] * scale,
            rotvec[:, 1] * scale,
            rotvec[:, 2] * scale,
            np.cos(half),
        ],
        axis=1,
    )


def _first_nonzero_positive(axis: np.ndarray) -> np.ndarray:
    for comp in axis:
        if comp != 0.0:
            return axis if comp > 0.0 else -axis
    return axis


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to principal rotation vectors.

    At the pi boundary, orient the axis so its first nonzero component is
    positive, which makes the representation deterministic.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    # Keep the principal angle in [0, pi] by flipping negative-w quaternions.
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    xyz, w = q[:, :3], q[:, 3]
    sin_half = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
    angle = 2.0 * np.arctan2(sin_half, w)
    # The identity rotation maps to the zero vector; dividing by its vanishing
    # sine would only produce one. The test is on ``<`` so a non-finite
    # sin_half -- reachable from an all-zero quaternion, whose components are
    # each finite enough to pass validity -- keeps flowing down the general
    # path and still yields nan rather than being mistaken for the identity.
    degenerate = sin_half < ZERO_NORM_EPS
    safe_sin = np.where(degenerate, 1.0, sin_half)
    axis = xyz / safe_sin[:, None]
    out = np.where(degenerate[:, None], 0.0, angle[:, None] * axis)
    # At the pi boundary the axis sign is ambiguous, so pin it deterministically.
    # Exact hits are rare enough that resolving them one row at a time costs
    # nothing next to vectorizing the rest.
    for i in np.flatnonzero(~degenerate & (np.abs(angle - np.pi) < 1e-12)):
        out[i] = np.pi * _first_nonzero_positive(axis[i])
    return out


@dataclass
class ContinuityResult:
    values: np.ndarray
    branch_ambiguous: bool = False
    jump_indices: list[int] = field(default_factory=list)
    large_step_count: int = 0


def continuize_rotvec(v: np.ndarray, valid: np.ndarray) -> ContinuityResult:
    """Select continuous branches over valid samples and detect ambiguity."""
    values = np.array(v, dtype=np.float64, copy=True)
    valid = np.asarray(valid, dtype=bool)
    result = ContinuityResult(values=values)
    # Each sample's branch depends on the previously accepted one, so this
    # cannot be vectorized over time. Doing the 3-vector arithmetic in scalars
    # instead removes about a dozen numpy dispatches per frame, which is the
    # whole cost at episode length. Reading the input through one upfront
    # snapshot is safe because every row is read at its own iteration, before
    # that same row is written.
    rows = values.tolist()
    px = py = pz = 0.0  # Previously accepted vector.
    have_prev = False
    ax_p = ay_p = az_p = 0.0  # Unit axis of the accepted branch.
    have_axis = False
    for i, is_valid in enumerate(valid.tolist()):
        if not is_valid:
            continue
        cx, cy, cz = rows[i]
        theta = math.sqrt(cx * cx + cy * cy + cz * cz)
        if not have_prev:
            px, py, pz = cx, cy, cz
            have_prev = True
            if theta >= ZERO_NORM_EPS:
                ax_p, ay_p, az_p = cx / theta, cy / theta, cz / theta
                have_axis = True
            continue
        if theta >= ZERO_NORM_EPS:
            ax, ay, az = cx / theta, cy / theta, cz / theta
        elif have_axis:
            ax, ay, az = ax_p, ay_p, az_p
        else:
            # Without a prior axis, a zero vector provides no branch direction.
            px, py, pz = cx, cy, cz
            continue
        # np.round keeps half-to-even rounding while passing a non-finite value
        # through; Python's round() raises on nan, which is reachable here.
        k0 = float(np.round((px * ax + py * ay + pz * az - theta) / TWO_PI))
        best_key = None
        bx = by = bz = 0.0
        for k in (k0 - 1.0, k0, k0 + 1.0):
            step = TWO_PI * k
            qx, qy, qz = cx + step * ax, cy + step * ay, cz + step * az
            dx, dy, dz = qx - px, qy - py, qz - pz
            key = (math.sqrt(dx * dx + dy * dy + dz * dz), abs(k), k)
            if best_key is None or key < best_key:
                best_key, bx, by, bz = key, qx, qy, qz
        sel_norm = math.sqrt(bx * bx + by * by + bz * bz)
        if sel_norm >= ZERO_NORM_EPS:
            sx, sy, sz = bx / sel_norm, by / sel_norm, bz / sel_norm
        elif have_axis:
            sx, sy, sz = ax_p, ay_p, az_p
        else:
            sx, sy, sz = ax, ay, az
        # Near identity, a strict axis jump after an unwrapped rotation is
        # branch-ambiguous because the current rotation has no stable axis.
        prev_norm = math.sqrt(px * px + py * py + pz * pz)
        if prev_norm > math.pi and theta < IDENTITY_EPSILON and have_axis:
            cos_a = min(max(sx * ax_p + sy * ay_p + sz * az_p, -1.0), 1.0)
            if math.acos(cos_a) > AXIS_CHANGE_TOLERANCE:
                result.branch_ambiguous = True
                result.jump_indices.append(i)
        # best_key[0] is already the selected candidate's distance from v_prev.
        if best_key[0] > math.pi / 2:
            result.large_step_count += 1
        values[i] = (bx, by, bz)
        px, py, pz = bx, by, bz
        if sel_norm >= ZERO_NORM_EPS:
            ax_p, ay_p, az_p = sx, sy, sz
            have_axis = True
    return result
