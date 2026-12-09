"""Signal layout derivation, role inference, and canonicalization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from omegaconf import MISSING

from ..utils.names import has_portable_name_chars
from ..utils.rotation import (
    ZERO_NORM_EPS,
    align_quat_hemisphere,
    continuize_rotvec,
    quat_to_rotvec,
    rpy_to_quat,
)

ROLE_RULES: list[tuple[str, re.Pattern]] = [
    ("velocity", re.compile(r"vel")),
    ("gripper", re.compile(r"gripper")),
    ("hand", re.compile(r"hand|finger")),
    ("joint", re.compile(r"joint|\.pos")),
    ("ee_rot", re.compile(r"roll|pitch|yaw|quat|rot")),
    ("ee_pos", re.compile(r"\.x$|\.y$|\.z$|\.x\b|\.y\b|\.z\b")),
]
REPR_WIDTH = {"rpy": 3, "rotvec": 3, "quaternion": 4}


@dataclass
class OrientationGroupSchema:
    """Strict YAML schema for one orientation group.

    The schema lives next to the code that interprets these fields, so adding a
    new representation cannot silently leave the top-level config schema stale.
    """

    dims: list[int] = field(default_factory=list)
    representation: str = MISSING
    unit: str = "rad"
    quat_order: str = "xyzw"
    output_name: str | None = None


@dataclass
class SignalSpecSchema:
    """Strict YAML schema for a named dataset signal."""

    source_key: str = MISSING
    include_dims: list[int] | None = None
    scale: list[float] | None = None
    dim_names: list[str] | None = None
    roles: list[str] | None = None
    orientation: list[OrientationGroupSchema] = field(default_factory=list)


def infer_role(name: str) -> tuple[str, list[str]]:
    lowered = name.lower()
    hits = [role for role, pat in ROLE_RULES if pat.search(lowered)]
    return (hits[0] if hits else "other"), hits


@dataclass
class OrientationGroupSpec:
    dims: list[int]
    representation: str
    unit: str = "rad"
    quat_order: str = "xyzw"
    output_name: str | None = None


@dataclass
class SignalSpec:
    source_key: str
    include_dims: list[int] | None = None
    scale: list[float] | None = None
    dim_names: list[str] | None = None
    roles: list[str] | None = None
    orientation: list[OrientationGroupSpec] = field(default_factory=list)


@dataclass
class SignalLayout:
    pre_names: list[str]
    final_names: list[str]
    final_roles: list[str]
    groups: list[dict]


@dataclass
class SignalData:
    values: np.ndarray
    finite_mask: np.ndarray
    valid_dims: np.ndarray
    metrics: dict


def _common_dotted_prefix(names: list[str]) -> str | None:
    """Return the longest common dot-delimited prefix, or ``None``."""
    split = [n.split(".") for n in names]
    common: list[str] = []
    for segs in zip(*split):
        if len(set(segs)) == 1:
            common.append(segs[0])
        else:
            break
    return ".".join(common) if common else None


def derive_layout(spec: SignalSpec, feature_names: list[str]) -> SignalLayout:
    dims = (
        list(range(len(feature_names)))
        if spec.include_dims is None
        else list(spec.include_dims)
    )
    if any(type(dim) is not int for dim in dims):
        raise ValueError("include_dims entries must be ints (bool is not allowed)")
    if len(set(dims)) != len(dims):
        raise ValueError("include_dims duplicate")
    if any(not 0 <= d < len(feature_names) for d in dims):
        raise ValueError("include_dims out of range")
    n_pre = len(dims)
    for attr in ("scale", "dim_names", "roles"):
        value = getattr(spec, attr)
        if value is not None and len(value) != n_pre:
            raise ValueError(f"{attr} length != selected dims")
    if spec.scale is not None and not all(np.isfinite(spec.scale)):
        raise ValueError("scale must be finite")
    pre_names = (
        list(spec.dim_names)
        if spec.dim_names is not None
        else [feature_names[d] for d in dims]
    )
    # Orientation groups are expressed in selected-dimension coordinates.
    if any(not group.dims for group in spec.orientation):
        raise ValueError("orientation group dims must be non-empty")
    if any(type(dim) is not int for group in spec.orientation for dim in group.dims):
        raise ValueError("orientation dims entries must be ints (bool is not allowed)")
    groups_spec = sorted(spec.orientation, key=lambda g: g.dims[0])
    covered: set[int] = set()
    for g in groups_spec:
        width = REPR_WIDTH.get(g.representation)
        if width is None:
            raise ValueError(f"unknown representation {g.representation!r}")
        if len(g.dims) != width:
            raise ValueError(f"{g.representation} group needs {width} dims")
        if g.dims != list(range(g.dims[0], g.dims[0] + width)):
            raise ValueError("group dims must be contiguous ascending")
        if any(not 0 <= d < n_pre for d in g.dims):
            raise ValueError("group dims out of range")
        if covered & set(g.dims):
            raise ValueError("orientation groups overlap")
        covered.update(g.dims)
        if g.unit not in ("rad", "deg") or g.quat_order not in ("xyzw", "wxyz"):
            raise ValueError("bad unit/quat_order")
        if (
            g.representation == "quaternion"
            and spec.scale is not None
            and any(spec.scale[d] != 1.0 for d in g.dims)
        ):
            raise ValueError("quaternion dims scale must be 1")
    # Replace groups in ascending order while recording their output positions.
    final_names: list[str] = []
    layout_groups: list[dict] = []
    pre_of_final: dict[int, int] = {}  # Ungrouped final dimension to input index.
    d = 0
    starts = {g.dims[0]: (k, g) for k, g in enumerate(groups_spec)}
    while d < n_pre:
        if d in starts:
            k, g = starts[d]
            out_name = (
                g.output_name
                or _common_dotted_prefix([pre_names[i] for i in g.dims])
                or f"orient{k}"
            )
            layout_groups.append(
                {
                    "pre_start": d,
                    "pre_width": len(g.dims),
                    "final_start": len(final_names),
                    "representation": g.representation,
                    "unit": g.unit,
                    "quat_order": g.quat_order,
                    "output_name": out_name,
                }
            )
            final_names += [f"{out_name}.rotvec_{ax}" for ax in "xyz"]
            d += len(g.dims)
        else:
            pre_of_final[len(final_names)] = d
            final_names.append(pre_names[d])
            d += 1
    in_group_final = {
        i for g in layout_groups for i in range(g["final_start"], g["final_start"] + 3)
    }
    final_roles = []
    for i, fname in enumerate(final_names):
        if i in in_group_final:
            final_roles.append("ee_rot")
        elif spec.roles is not None:
            final_roles.append(spec.roles[pre_of_final[i]])
        else:
            final_roles.append(infer_role(fname)[0])
    if len(set(final_names)) != len(final_names):
        raise ValueError("duplicate final dim names")
    for fname in final_names:
        if not has_portable_name_chars(fname):
            raise ValueError(f"illegal dim name {fname!r}")
    return SignalLayout(
        pre_names=pre_names,
        final_names=final_names,
        final_roles=final_roles,
        groups=layout_groups,
    )


def build_signal(raw: np.ndarray, spec: SignalSpec, layout: SignalLayout) -> SignalData:
    raw = np.asarray(raw, dtype=np.float64)
    if spec.include_dims is not None:
        raw = raw[:, spec.include_dims]
    if spec.scale is not None:
        raw = raw * np.asarray(spec.scale, dtype=np.float64)[None, :]
    T = raw.shape[0]
    raw_finite = np.isfinite(raw)
    groups = sorted(layout.groups, key=lambda g: g["pre_start"])
    metrics: dict = {"orientation_groups": {}, "role_conflicts": []}

    # Each group produces its output position, values, finite mask, and validity.
    group_outputs = []
    for gi, g in enumerate(groups):
        cols = slice(g["pre_start"], g["pre_start"] + g["pre_width"])
        block = raw[:, cols]
        if g["representation"] == "quaternion":
            group_valid = raw_finite[:, cols].all(axis=1) & (
                np.linalg.norm(np.nan_to_num(block), axis=1) > ZERO_NORM_EPS
            )
        else:
            group_valid = raw_finite[:, cols].all(axis=1)
        gm = {
            "branch_ambiguous": False,
            "jump_indices": [],
            "large_step_count": 0,
            "invalid_reason": None,
        }
        if not group_valid.any():
            gm["invalid_reason"] = "no_valid_samples"
            group_outputs.append(
                (
                    g["final_start"],
                    np.full((T, 3), np.nan, dtype=np.float64),
                    np.zeros((T, 3), bool),
                    np.zeros(3, bool),
                )
            )
            metrics["orientation_groups"][str(gi)] = gm
            continue
        work = block.copy()
        if g["representation"] in ("rpy", "rotvec") and g["unit"] == "deg":
            work = work * (np.pi / 180.0)
        rotvec = np.zeros((T, 3))
        vidx = np.flatnonzero(group_valid)
        if g["representation"] == "rpy":
            rotvec[vidx] = quat_to_rotvec(rpy_to_quat(work[vidx]))
        elif g["representation"] == "quaternion":
            quats = work[vidx]
            if g["quat_order"] == "wxyz":
                quats = quats[:, [1, 2, 3, 0]]
            rotvec[vidx] = quat_to_rotvec(
                align_quat_hemisphere(
                    quats / np.linalg.norm(quats, axis=1, keepdims=True)
                )
            )
        else:
            rotvec[vidx] = work[vidx]
        cont = continuize_rotvec(rotvec, group_valid)
        gm.update(
            branch_ambiguous=cont.branch_ambiguous,
            jump_indices=cont.jump_indices,
            large_step_count=cont.large_step_count,
        )
        vals = cont.values.copy()
        vals[~group_valid] = np.nan
        mask = np.repeat(group_valid[:, None], 3, axis=1)
        valid = np.ones(3, bool) if not cont.branch_ambiguous else np.zeros(3, bool)
        if cont.branch_ambiguous:
            gm["invalid_reason"] = "branch_ambiguous"
        group_outputs.append((g["final_start"], vals, mask, valid))
        metrics["orientation_groups"][str(gi)] = gm

    # Preserve ungrouped dimensions and assemble all outputs in place.
    D_final = len(layout.final_names)
    values = np.zeros((T, D_final))
    finite_mask = np.zeros((T, D_final), bool)
    valid_dims = np.zeros(D_final, bool)
    in_group_pre = set()
    for g in groups:
        in_group_pre.update(range(g["pre_start"], g["pre_start"] + g["pre_width"]))
    plain_pre = [d for d in range(raw.shape[1]) if d not in in_group_pre]
    plain_final = [
        d
        for d in range(D_final)
        if not any(g["final_start"] <= d < g["final_start"] + 3 for g in groups)
    ]
    if plain_pre:
        values[:, plain_final] = raw[:, plain_pre]
        finite_mask[:, plain_final] = raw_finite[:, plain_pre]
        valid_dims[plain_final] = raw_finite[:, plain_pre].any(axis=0)
    for final_start, vals, mask, valid in group_outputs:
        values[:, final_start : final_start + 3] = vals
        finite_mask[:, final_start : final_start + 3] = mask
        valid_dims[final_start : final_start + 3] = valid

    # Conflict diagnostics only describe dimensions whose role was actually
    # inferred.  Explicit roles and orientation outputs bypass keyword rules.
    if spec.roles is None:
        for final_dim in plain_final:
            name = layout.final_names[final_dim]
            _, hits = infer_role(name)
            if len(hits) > 1:
                metrics["role_conflicts"].append({"dim_name": name, "hits": hits})
    return SignalData(
        values=values, finite_mask=finite_mask, valid_dims=valid_dims, metrics=metrics
    )
