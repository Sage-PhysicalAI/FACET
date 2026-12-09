"""Episode-level consistency checks between joint FK and logged EE poses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from omegaconf import MISSING

from ..utils.robot_fk import (
    ResolvedModelSource,
    load_robot_model,
    resolve_model_source,
)
from ..utils.urdf_fk import rotation_error_degrees, rotvec_matrix, transform
from ..utils.validation import is_strict_int_at_least, require
from .events import review_event, number
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)

# Statistic name -> reduction over one arm's per-frame error array. The keys are
# the accepted values of threshold_statistic, and reason strings and metrics
# reuse the same names so a result states which criterion produced it.
ERROR_STATISTICS: dict[str, Callable[[np.ndarray], float]] = {
    "median": lambda values: float(np.median(values)),
    "max": lambda values: float(values.max()),
}


@dataclass
class FKArmSchema:
    name: str = MISSING
    joint_signal: str = MISSING
    ee_signal: str = MISSING
    joint_dims: list[int] = field(default_factory=list)
    model_joint_names: list[str] = field(default_factory=list)
    joint_order: list[int] | None = None
    joint_signs: list[float] | None = None
    ee_link: str = MISSING
    ee_target_type: str = "auto"
    base_link: str | None = None
    base_target_type: str = "auto"
    logged_frame: str = "world"
    position_dims: list[int] = field(default_factory=lambda: [0, 1, 2])
    rotation_dims: list[int] = field(default_factory=lambda: [3, 4, 5])
    tcp_offset_fk: list[float] | None = None
    # OmegaConf refuses int->float coercion inside nested lists, which would
    # reject an integer axis-swap matrix written the obvious way. The element
    # type is checked in _validate_config, which must see the matrix anyway.
    ee_rotation_offset: list[list[Any]] | None = None
    trans_threshold: float | None = None
    rot_deg_threshold: float | None = None


@dataclass
class FKConsistencySchema:
    type: str = "FKConsistencyFilter"
    not_applicable_policy: str = "filter"
    model_path: str | None = None
    model_format: str = "auto"
    model_sha256: str | None = None
    frame_stride: int = 1
    max_samples: int | None = None
    min_valid_samples: int = 1
    # Which per-episode statistic the thresholds are compared against.
    threshold_statistic: str = "median"
    trans_threshold: float = 0.05
    rot_deg_threshold: float = 15.0
    filter_on_invalid_samples: bool = True
    arms: list[FKArmSchema] = field(default_factory=list)


def _resolve_pinned_source(
    path: Path, requested: str, expected_sha256: str | None, source_path: Path
) -> ResolvedModelSource:
    """Resolve the model, trusting a pinned digest if the asset is unreadable.

    `inspect` and `diagnose-fk` re-resolve a finished run's config on hosts
    that may no longer hold the robot asset.  An explicit model_format plus a
    pinned model_sha256 already fix everything those commands need, so the
    missing file is deferred to model load time rather than aborting them.
    """
    try:
        return resolve_model_source(
            path, requested_format=requested, expected_sha256=expected_sha256
        )
    except FileNotFoundError as error:
        if expected_sha256 is None or requested == "auto":
            raise FileNotFoundError(
                f"{source_path}: FK model is unreadable ({error}); pin "
                "model_format and model_sha256 to resolve this config without "
                "the asset"
            ) from error
        return ResolvedModelSource(path, requested, expected_sha256, (path,))


def _resolve_source(config: dict[str, Any], source_path: Path) -> dict[str, Any]:
    out = dict(config)
    if not out.get("model_path"):
        raise ValueError("FK config requires model_path")
    raw_path = Path(out["model_path"])
    if not raw_path.is_absolute():
        raw_path = source_path.parent / raw_path
    # resolve() is non-strict, so the emitted model_path is the same canonical
    # string whether or not the asset is currently readable.
    resolved = _resolve_pinned_source(
        raw_path.resolve(), out["model_format"], out.get("model_sha256"), source_path
    )
    out["model_path"] = str(resolved.path)
    out["model_format"] = resolved.model_format
    out["model_sha256"] = resolved.sha256
    return out


def _error_statistics(values: np.ndarray) -> dict[str, float | None]:
    """Reduce one arm's per-frame errors to every configurable statistic.

    Validation, threshold dispatch and the reported metrics all read the names
    in ERROR_STATISTICS, so a statistic cannot be accepted by one and silently
    mishandled by another.
    """
    if not values.size:
        return {name: None for name in ERROR_STATISTICS}
    return {name: reduce(values) for name, reduce in ERROR_STATISTICS.items()}


def _validate_config(stage_name: str, config: dict, signals: dict) -> None:
    validate_not_applicable_policy(stage_name, config)
    require(
        config["threshold_statistic"] in ERROR_STATISTICS,
        f"{stage_name}: threshold_statistic must be "
        f"{'|'.join(ERROR_STATISTICS)}, got {config['threshold_statistic']!r}",
    )
    require(bool(config["arms"]), f"{stage_name}: arms must not be empty")
    require(
        is_strict_int_at_least(config["frame_stride"], 1),
        f"{stage_name}: frame_stride must be int >= 1",
    )
    max_samples = config["max_samples"]
    require(
        max_samples is None or is_strict_int_at_least(max_samples, 1),
        f"{stage_name}: max_samples must be null or int >= 1",
    )
    require(
        is_strict_int_at_least(config["min_valid_samples"], 1),
        f"{stage_name}: min_valid_samples must be int >= 1",
    )
    # max_samples caps the evidence an arm can ever collect, so a smaller cap
    # than min_valid_samples discards every episode by construction.
    require(
        max_samples is None or max_samples >= config["min_valid_samples"],
        f"{stage_name}: max_samples must be >= min_valid_samples",
    )
    for key in ("trans_threshold", "rot_deg_threshold"):
        require(
            np.isfinite(config[key]) and config[key] >= 0,
            f"{stage_name}: {key} must be finite and >= 0",
        )

    arm_names: set[str] = set()
    for index, arm in enumerate(config["arms"]):
        # strict_merge resolves an omitted mandatory field to the literal '???'
        # sentinel, which would otherwise reach the backend as a target name.
        for required_key in ("name", "joint_signal", "ee_signal", "ee_link"):
            require(
                type(arm[required_key]) is str and arm[required_key] != MISSING,
                f"{stage_name}/arms[{index}]: {required_key} is required",
            )
        label = f"{stage_name}/{arm['name']}"
        require(arm["name"] not in arm_names, f"{label}: duplicate arm name")
        arm_names.add(arm["name"])
        for signal_key in ("joint_signal", "ee_signal"):
            require(
                arm[signal_key] in signals,
                f"{label}: unknown {signal_key} {arm[signal_key]!r}",
            )
        dims = arm["joint_dims"]
        names = arm["model_joint_names"]
        require(bool(dims), f"{label}: joint_dims must not be empty")
        require(len(dims) == len(names), f"{label}: joint dims/names length mismatch")
        require(len(set(dims)) == len(dims), f"{label}: duplicate joint_dims")
        require(len(set(names)) == len(names), f"{label}: duplicate joint names")
        require(
            all(type(dim) is int and dim >= 0 for dim in dims),
            f"{label}: joint_dims must be non-negative ints",
        )
        order = arm["joint_order"]
        if order is not None:
            require(
                sorted(order) == list(range(len(dims))),
                f"{label}: joint_order must be a permutation of joint_dims positions",
            )
        signs = arm["joint_signs"]
        if signs is not None:
            require(len(signs) == len(dims), f"{label}: joint_signs length mismatch")
            require(np.isfinite(signs).all(), f"{label}: joint_signs must be finite")
        require(
            arm["logged_frame"] in ("world", "base"),
            f"{label}: logged_frame must be world|base",
        )
        for target_key in ("ee_target_type", "base_target_type"):
            require(
                arm[target_key] in ("auto", "link", "body", "site"),
                f"{label}: {target_key} must be auto|link|body|site",
            )
        if arm["logged_frame"] == "base":
            require(bool(arm["base_link"]), f"{label}: base frame needs base_link")
        for dim_key in ("position_dims", "rotation_dims"):
            selected = arm[dim_key]
            require(len(selected) == 3, f"{label}: {dim_key} must contain 3 dims")
            require(
                len(set(selected)) == 3
                and all(type(dim) is int and dim >= 0 for dim in selected),
                f"{label}: {dim_key} must contain unique non-negative ints",
            )
        require(
            not (set(arm["position_dims"]) & set(arm["rotation_dims"])),
            f"{label}: position_dims and rotation_dims must not overlap",
        )
        tcp = arm["tcp_offset_fk"]
        if tcp is not None:
            require(
                len(tcp) == 3 and np.isfinite(tcp).all(),
                f"{label}: tcp_offset_fk must contain 3 finite values",
            )
        rotation = arm["ee_rotation_offset"]
        if rotation is not None:
            try:
                arr = np.asarray(rotation, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{label}: ee_rotation_offset must be numeric: {error}"
                ) from error
            require(
                arr.shape == (3, 3) and np.isfinite(arr).all(),
                f"{label}: ee_rotation_offset must be a finite 3x3 matrix",
            )
            # The offset multiplies the FK rotation and rotates tcp_offset_fk,
            # so anything but a proper rotation corrupts both error metrics
            # while still producing plausible-looking numbers.
            require(
                bool(np.allclose(arr.T @ arr, np.eye(3), atol=1.0e-6))
                and abs(float(np.linalg.det(arr)) - 1.0) <= 1.0e-6,
                f"{label}: ee_rotation_offset must be a proper rotation matrix "
                "(orthonormal with determinant +1)",
            )
        for key in ("trans_threshold", "rot_deg_threshold"):
            value = arm[key]
            require(
                value is None or (np.isfinite(value) and value >= 0),
                f"{label}: {key} must be null or finite and >= 0",
            )


def _validate_runtime(stage_name: str, config: dict, layouts: dict) -> None:
    for arm in config["arms"]:
        label = f"{stage_name}/{arm['name']}"
        joint_layout = layouts[arm["joint_signal"]]
        ee_layout = layouts[arm["ee_signal"]]
        require(
            max(arm["joint_dims"]) < len(joint_layout.final_names),
            f"{label}: joint dim out of range",
        )
        require(
            max([*arm["position_dims"], *arm["rotation_dims"]])
            < len(ee_layout.final_names),
            f"{label}: EE pose dim out of range",
        )
        # evaluate() reads rotation_dims as a Rodrigues vector. Only an
        # orientation group's canonicalized output is guaranteed to be one;
        # raw RPY columns would otherwise be misread as a rotation vector.
        rotvec_outputs = {
            tuple(range(group["final_start"], group["final_start"] + 3))
            for group in ee_layout.groups
        }
        require(
            tuple(arm["rotation_dims"]) in rotvec_outputs,
            f"{label}: rotation_dims {list(arm['rotation_dims'])} must be one "
            f"orientation group's canonical rotvec output in "
            f"{arm['ee_signal']!r}; declare the group in the dataset signal "
            f"spec (available: {sorted(list(item) for item in rotvec_outputs)})",
        )


def sample_indices(length: int, stride: int, maximum: int | None) -> np.ndarray:
    indices = np.arange(0, length, stride, dtype=np.int64)
    if maximum is not None and len(indices) > maximum:
        if maximum == 1:
            # linspace(num=1) yields only the start, which would pin the single
            # sample to the episode head instead of representing the episode.
            positions = np.asarray([(len(indices) - 1) // 2], dtype=np.int64)
        else:
            # Round rather than truncate; a cast biases interior points early.
            positions = np.rint(np.linspace(0, len(indices) - 1, num=maximum)).astype(
                np.int64
            )
        indices = indices[positions]
    return np.unique(indices)


def arm_pose_dims(arm: Mapping[str, Any]) -> list[int]:
    """The EE-signal columns holding this arm's pose, position first."""
    return [*arm["position_dims"], *arm["rotation_dims"]]


def arm_valid_mask(episode, arm: Mapping[str, Any]) -> np.ndarray:
    """Per-frame mask of the frames whose joint and EE rows can be compared.

    Reduced over the whole episode at once because the dimension-level part is
    frame-independent. The FK diagnostic video draws exactly the frames this
    admits, so the picture cannot disagree with the verdict it illustrates.
    """
    joint_signal = arm["joint_signal"]
    ee_signal = arm["ee_signal"]
    pose_dims = arm_pose_dims(arm)
    dimensions_valid = bool(
        episode.valid_dims[joint_signal][arm["joint_dims"]].all()
        and episode.valid_dims[ee_signal][pose_dims].all()
    )
    return (
        np.isfinite(episode.signals[joint_signal][:, arm["joint_dims"]]).all(axis=1)
        & np.isfinite(episode.signals[ee_signal][:, pose_dims]).all(axis=1)
        & dimensions_valid
    )


def pose_errors(fk_pose: np.ndarray, logged_pose: np.ndarray) -> tuple[float, float]:
    """(translation L2, rotation error in degrees) between two 4x4 poses."""
    return (
        float(np.linalg.norm(logged_pose[:3, 3] - fk_pose[:3, 3])),
        rotation_error_degrees(fk_pose[:3, :3], logged_pose[:3, :3]),
    )


def arm_frame_poses(
    model: Any,
    context: Any,
    arm: Mapping[str, Any],
    joint_row: np.ndarray,
    ee_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fk_pose, logged_pose) as 4x4 matrices in the arm's comparison frame.

    Runs model.forward, so afterwards the context holds this frame's
    configuration; arm_chain_poses reads exactly that state.
    """
    joints = np.asarray(joint_row, dtype=np.float64)
    if arm["joint_order"] is not None:
        joints = joints[arm["joint_order"]]
    if arm["joint_signs"] is not None:
        joints = joints * np.asarray(arm["joint_signs"], dtype=np.float64)
    model.forward(context, dict(zip(arm["model_joint_names"], joints)))
    fk_pose = model.target_pose(context, arm["ee_link"], arm["ee_target_type"])
    if arm["ee_rotation_offset"] is not None:
        fk_pose[:3, :3] = fk_pose[:3, :3] @ np.asarray(
            arm["ee_rotation_offset"], dtype=np.float64
        )
    if arm["tcp_offset_fk"] is not None:
        fk_pose[:3, 3] += fk_pose[:3, :3] @ np.asarray(
            arm["tcp_offset_fk"], dtype=np.float64
        )
    if arm["logged_frame"] == "base":
        base_pose = model.target_pose(
            context, arm["base_link"], arm["base_target_type"]
        )
        fk_pose = np.linalg.inv(base_pose) @ fk_pose
    logged_pose = transform(
        rotvec_matrix(ee_row[arm["rotation_dims"]]),
        ee_row[arm["position_dims"]],
    )
    return fk_pose, logged_pose


def arm_chain_poses(
    model: Any, context: Any, arm: Mapping[str, Any]
) -> list[np.ndarray]:
    """Chain frame poses in the arm's comparison frame, root first.

    Must run after arm_frame_poses for the same frame: it reads the joint
    configuration that call left in the context.
    """
    targets = model.chain_targets(arm["ee_link"], arm["ee_target_type"])
    poses = [model.target_pose(context, name, kind) for name, kind in targets]
    if arm["logged_frame"] == "base":
        inverse = np.linalg.inv(
            model.target_pose(context, arm["base_link"], arm["base_target_type"])
        )
        poses = [inverse @ pose for pose in poses]
    return poses


class FKConsistencyFilter(BaseFilter):
    unit = "episode"

    def __init__(self, stage_name: str, config: dict[str, Any]) -> None:
        super().__init__(stage_name, config)
        try:
            self.model = load_robot_model(config["model_path"], config["model_format"])
            self.contexts: dict[str, Any] = {}
            for arm in config["arms"]:
                self.model.validate_joint_names(arm["model_joint_names"])
                self.model.validate_target(arm["ee_link"], arm["ee_target_type"])
                self.model.validate_joints_affect_target(
                    arm["model_joint_names"],
                    arm["ee_link"],
                    arm["ee_target_type"],
                )
                if arm["base_link"] is not None:
                    self.model.validate_target(
                        arm["base_link"], arm["base_target_type"]
                    )
                self.contexts[arm["name"]] = self.model.create_context()
        except Exception as error:
            raise ValueError(f"{stage_name}: FK startup failed: {error}") from error

    def evaluate(self, episode):
        result = self._evaluate(episode)
        for name, arm in result.metrics.get("arms", {}).items():
            if arm["status"] == "pass":
                continue
            stat = result.metrics["threshold_statistic"]
            reason = (
                f"机械臂={name}；统计量={stat}；位置误差={number(arm.get('trans_l2_'+stat))}，"
                f"阈值={number(arm['trans_threshold'])}；旋转误差={number(arm.get('rot_deg_'+stat))}度，"
                f"阈值={number(arm['rot_deg_threshold'])}度；"
                f"有效样本={arm['valid_samples']}/{arm['sampled_frames']}，无效样本={arm['invalid_samples']}；"
                f"判定原因={','.join(arm['reasons'] or arm['na_reasons'])}；结论={arm['status']}。"
                "统计仅覆盖有效采样帧，不表示范围内每一帧均异常。"
            )
            kind = (
                "fk_consistency_review"
                if arm["status"] == "filter"
                else "fk_evaluation_unavailable"
            )
            result.events.append(
                review_event(episode, self.stage_name, kind, reason, signal=name)
            )
        return result

    def _evaluate(self, episode) -> StageResult:
        cfg = self.config
        indices = sample_indices(
            episode.length, int(cfg["frame_stride"]), cfg["max_samples"]
        )
        arm_metrics: dict[str, dict] = {}
        filter_reasons: list[str] = []
        any_evidence = False

        for arm in cfg["arms"]:
            joint_signal = arm["joint_signal"]
            ee_signal = arm["ee_signal"]
            joint_values = episode.signals[joint_signal][:, arm["joint_dims"]]
            ee_values = episode.signals[ee_signal]
            valid_mask = arm_valid_mask(episode, arm)

            translation_errors: list[float] = []
            rotation_errors: list[float] = []
            invalid_samples = 0
            for frame_index in indices:
                if not valid_mask[frame_index]:
                    invalid_samples += 1
                    continue
                fk_pose, logged = arm_frame_poses(
                    self.model,
                    self.contexts[arm["name"]],
                    arm,
                    joint_values[frame_index],
                    ee_values[frame_index],
                )
                translation_error, rotation_error = pose_errors(fk_pose, logged)
                translation_errors.append(translation_error)
                rotation_errors.append(rotation_error)

            trans = np.asarray(translation_errors, dtype=np.float64)
            rot = np.asarray(rotation_errors, dtype=np.float64)
            # Every statistic is reduced over the same valid samples; skipped
            # frames never enter any of them, so "max" only covers verifiable
            # frames. An unknown name raises here rather than silently picking
            # a statistic the operator did not ask for.
            trans_stats = _error_statistics(trans)
            rot_stats = _error_statistics(rot)
            statistic = cfg["threshold_statistic"]
            trans_stat = trans_stats[statistic]
            rot_stat = rot_stats[statistic]
            trans_threshold = (
                cfg["trans_threshold"]
                if arm["trans_threshold"] is None
                else arm["trans_threshold"]
            )
            rot_threshold = (
                cfg["rot_deg_threshold"]
                if arm["rot_deg_threshold"] is None
                else arm["rot_deg_threshold"]
            )
            reasons: list[str] = []
            # An arm without evidence is not applicable, not a failure: leaving
            # it out of filter_reasons keeps not_applicable_policy in charge
            # instead of letting one uninstrumented arm filter the episode.
            na_reasons: list[str] = []
            if trans.size < cfg["min_valid_samples"]:
                na_reasons.append("insufficient_valid_samples")
            else:
                any_evidence = True
                if trans_stat > trans_threshold:
                    reasons.append(f"trans_{statistic}>{trans_threshold}")
                if rot_stat > rot_threshold:
                    reasons.append(f"rot_{statistic}>{rot_threshold}")
            # trans.size == 0 means this arm has no evidence at all (the
            # na_reasons branch above already covers it); invalid_samples
            # only applies to arms with at least some evidence to distrust.
            if trans.size and cfg["filter_on_invalid_samples"] and invalid_samples:
                reasons.append("invalid_samples")
            filter_reasons.extend(f"{arm['name']}:{reason}" for reason in reasons)
            if reasons:
                arm_status = "filter"
            elif na_reasons:
                arm_status = "not_applicable"
            else:
                arm_status = "pass"
            arm_metrics[arm["name"]] = {
                "sampled_frames": int(len(indices)),
                "valid_samples": int(trans.size),
                "invalid_samples": int(invalid_samples),
                "trans_l2_median": trans_stats["median"],
                "trans_l2_max": trans_stats["max"],
                "rot_deg_median": rot_stats["median"],
                "rot_deg_max": rot_stats["max"],
                "trans_threshold": float(trans_threshold),
                "rot_deg_threshold": float(rot_threshold),
                "status": arm_status,
                "reasons": reasons,
                "na_reasons": na_reasons,
            }

        metrics = {
            "threshold_statistic": cfg["threshold_statistic"],
            "model_format": cfg["model_format"],
            "model_sha256": cfg["model_sha256"],
            "arms": arm_metrics,
            "filter_reasons": filter_reasons,
        }
        if not any_evidence:
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                None,
                {**metrics, "na_reason": "insufficient_valid_samples"},
            )
        if filter_reasons:
            return StageResult(StageStatus.FILTER, None, metrics)
        return StageResult(StageStatus.PASS, None, metrics)


FILTER_DEFINITION = FilterDefinition(
    filter_class=FKConsistencyFilter,
    schema=FKConsistencySchema,
    resolve_config=_resolve_source,
    validate_config=_validate_config,
    validate_runtime=_validate_runtime,
)
