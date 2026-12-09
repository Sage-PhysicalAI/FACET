"""Trim through the end of the last sustained horizontal motion in the first 6s."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..utils.validation import is_finite_number, is_strict_int_at_least, require
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)
from .events import number, review_event


@dataclass
class HumanMotionInputsSchema:
    right_pose: str = ""
    left_pose: str = ""
    # Kept as optional bindings for existing dataset configurations. Not read.
    right_gripper: str = ""
    left_gripper: str = ""
    validity: list[str] = field(default_factory=list)


@dataclass
class HumanMotionSchema:
    type: str = "HumanMotionTrimFilter"
    not_applicable_policy: str = "keep"
    inputs: HumanMotionInputsSchema = field(default_factory=HumanMotionInputsSchema)
    max_trim_seconds: float = 6.0
    vertical_axis: int = 2
    smoothing_seconds: float = 0.12
    lag_seconds: float = 0.2
    window_seconds: float = 0.4
    step_seconds: float = 0.04
    min_motion_seconds: float = 0.8
    max_gap_seconds: float = 0.2
    min_common_speed: float = 0.05
    min_direction_cosine: float = 0.8
    min_horizontal_fraction: float = 0.8
    max_distance_span: float = 0.04
    max_vertical_span: float = 0.06
    max_relative_rotation_deg: float = 10.0
    min_trim_seconds: float = 0.6
    min_kept_frames: int = 33


def _validate_config(stage_name, config, signals):
    validate_not_applicable_policy(stage_name, config)
    inputs = config["inputs"]
    names = [inputs[k] for k in ("right_pose", "left_pose")]
    require(
        all(names) and len(set(names)) == 2,
        f"{stage_name}: distinct right_pose and left_pose are required",
    )
    for name in names + inputs["validity"]:
        require(name in signals, f"{stage_name}: unknown signal {name!r}")
    require(
        len(set(inputs["validity"])) == len(inputs["validity"]),
        f"{stage_name}: duplicate validity signals",
    )
    require(
        not set(names).intersection(inputs["validity"]),
        f"{stage_name}: validity must use separate signals",
    )
    for key in HumanMotionSchema.__dataclass_fields__:
        if key in (
            "type",
            "not_applicable_policy",
            "inputs",
            "min_kept_frames",
            "vertical_axis",
        ):
            continue
        require(
            is_finite_number(config[key]) and config[key] >= 0,
            f"{stage_name}: {key} must be finite and >= 0",
        )
    for key in ("lag_seconds", "window_seconds", "step_seconds", "min_motion_seconds"):
        require(config[key] > 0, f"{stage_name}: {key} must be > 0")
    require(
        is_strict_int_at_least(config["vertical_axis"], 0)
        and config["vertical_axis"] <= 2,
        f"{stage_name}: vertical_axis must be 0, 1 or 2",
    )
    require(
        is_strict_int_at_least(config["min_kept_frames"], 1),
        f"{stage_name}: min_kept_frames must be a positive integer",
    )
    require(
        0 < config["max_trim_seconds"] <= 6,
        f"{stage_name}: max_trim_seconds must be in (0, 6]",
    )
    require(
        config["lag_seconds"]
        < config["window_seconds"]
        <= config["min_motion_seconds"]
        <= config["max_trim_seconds"],
        f"{stage_name}: lag < window <= min_motion <= max_trim required",
    )
    require(
        config["step_seconds"] <= config["window_seconds"],
        f"{stage_name}: step_seconds must be <= window_seconds",
    )
    require(
        config["max_gap_seconds"] < config["min_motion_seconds"],
        f"{stage_name}: max_gap_seconds must be < min_motion_seconds",
    )
    require(
        config["min_trim_seconds"] <= config["max_trim_seconds"],
        f"{stage_name}: min_trim exceeds cap",
    )
    for key in ("min_direction_cosine", "min_horizontal_fraction"):
        require(0 < config[key] <= 1, f"{stage_name}: {key} must be in (0, 1]")
    for key in ("max_relative_rotation_deg",):
        require(config[key] <= 180, f"{stage_name}: {key} must be <= 180")


def _validate_runtime(stage_name, config, layouts):
    for key in ("right_pose", "left_pose"):
        layout = layouts[config["inputs"][key]]
        require(
            len(layout.final_names) == 9 and not layout.groups,
            f"{stage_name}: {key} must be raw xyz + rot6d first_two_rows",
        )
    for name in config["inputs"]["validity"]:
        layout = layouts[name]
        require(
            bool(layout.final_names) and not layout.groups,
            f"{stage_name}: validity must use raw mask dimensions",
        )


def _rotations(pose):
    """Decode the first two rows, rejecting degenerate 6D rotations."""
    first = pose[:, 3:6].copy()
    second = pose[:, 6:9].copy()
    with np.errstate(over="ignore", invalid="ignore"):
        norm = np.linalg.norm(first, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-6):
        return None
    first /= norm
    second -= np.sum(first * second, axis=1, keepdims=True) * first
    with np.errstate(over="ignore", invalid="ignore"):
        norm = np.linalg.norm(second, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-6):
        return None
    second /= norm
    return np.stack((first, second, np.cross(first, second)), axis=1)


class HumanMotionTrimFilter(BaseFilter):
    """Use poses in 0..6s; reject large inter-hand relative rotations.

    Source coordinates must have a known vertical axis. Shared horizontal motion
    is approach evidence, not proof that the operator is empty handed.
    """

    unit = "frame"

    def evaluate(self, episode):
        cfg = self.config
        total, fps = episode.length, episode.fps
        metrics = {
            "trimmed_head": 0,
            "trimmed_tail": 0,
            "strategy": "last_horizontal_motion_relative_rotation_v5",
        }

        def na(reason):
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, total]],
                dict(metrics, na_reason=reason),
            )

        if episode.frame_offset != 0:
            return na("not_original_prefix")
        if not is_finite_number(fps) or fps <= 0:
            return na("invalid_fps")
        if total < cfg["min_kept_frames"]:
            return na("too_short")

        def frames(seconds):
            return max(1, int(round(seconds * fps)))

        start = 0
        cap = int(math.floor(cfg["max_trim_seconds"] * fps))
        end = min(total, cap + 1)
        lag = frames(cfg["lag_seconds"])
        window = max(lag + 1, frames(cfg["window_seconds"]))
        step = frames(cfg["step_seconds"])
        if end < window + 1:
            return na("too_short_prefix")
        positions = []
        rotations = []
        for key in ("right_pose", "left_pose"):
            name = cfg["inputs"][key]
            raw = episode.signals[name]
            if raw.ndim != 2 or raw.shape[1] != 9:
                return na("invalid_dimensions")
            pose = raw[start:end, :9]
            xyz = pose[:, :3]
            if (
                xyz.shape != (end - start, 3)
                or not episode.valid_dims[name][:9].all()
                or not episode.finite_mask[name][start:end, :9].all()
                or not np.isfinite(pose).all()
            ):
                return na("invalid_prefix_samples")
            rotation = _rotations(pose)
            if rotation is None:
                return na("invalid_rotation")
            positions.append(xyz)
            rotations.append(rotation)
        for name in cfg["inputs"]["validity"]:
            mask = episode.signals[name][start:end]
            if (
                len(mask) != end - start
                or not episode.valid_dims[name].all()
                or not episode.finite_mask[name][start:end].all()
                or not np.equal(mask, 1).all()
            ):
                return na("invalid_prefix_samples")
        # Smoothing and all motion evidence are confined to the configured prefix.
        radius = frames(cfg["smoothing_seconds"]) // 2

        def smooth(x):
            if radius == 0:
                return x.copy()
            padded = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
            return np.median(
                np.lib.stride_tricks.sliding_window_view(
                    padded, 2 * radius + 1, axis=0
                ),
                axis=-1,
            )

        right, left = map(smooth, positions)
        z = cfg["vertical_axis"]
        horizontal = [i for i in range(3) if i != z]
        distance = np.linalg.norm(left - right, axis=1)
        dr, dl = right[lag:] - right[:-lag], left[lag:] - left[:-lag]
        common = (dr + dl) / 2
        hspeed = np.linalg.norm(common[:, horizontal], axis=1) / (lag / fps)
        hfrac = np.sum(common[:, horizontal] ** 2, axis=1) / (
            np.sum(common**2, axis=1) + 1e-12
        )
        cosine = np.sum(dr[:, horizontal] * dl[:, horizontal], axis=1) / (
            np.linalg.norm(dr[:, horizontal], axis=1)
            * np.linalg.norm(dl[:, horizontal], axis=1)
            + 1e-12
        )
        starts = list(range(0, end - window, step))
        terminal = end - window - 1
        if terminal >= 0 and (not starts or starts[-1] != terminal):
            starts.append(terminal)
        # Geodesic angles on SO(3), never Euler component differences. Shared
        # world rotation cancels from the inter-hand relative orientation.
        relative_rotation = np.einsum("tji,tjk->tik", rotations[0], rotations[1])

        def rotation_spans(matrices):
            views = np.lib.stride_tricks.sliding_window_view(
                matrices, window + 1, axis=0
            )
            cosine = (np.einsum("tij,tijk->tk", matrices[: len(views)], views) - 1) / 2
            return np.degrees(np.arccos(np.clip(cosine, -1, 1))).max(axis=1)

        relative_spans = rotation_spans(relative_rotation)

        moving = []
        rotation_rejected = 0
        for lo in starts:
            hi = lo + window
            vel = slice(lo, hi - lag + 1)
            position_ok = bool(
                np.median(hspeed[vel]) >= cfg["min_common_speed"]
                and np.median(hfrac[vel]) >= cfg["min_horizontal_fraction"]
                and np.median(cosine[vel]) >= cfg["min_direction_cosine"]
                and np.ptp(distance[lo : hi + 1]) <= cfg["max_distance_span"]
                and max(np.ptp(p[lo : hi + 1, z]) for p in (right, left))
                <= cfg["max_vertical_span"]
            )
            relative_angle = relative_spans[lo]
            relative_ok = relative_angle <= cfg["max_relative_rotation_deg"]
            rotation_rejected += int(position_ok and not relative_ok)
            moving.append(position_ok and relative_ok)
        metrics.update(
            rotation_rejected_windows=rotation_rejected,
            relative_rotation_rejected_windows=rotation_rejected,
            max_relative_rotation_deg=cfg["max_relative_rotation_deg"],
        )
        moving = np.asarray(moving, dtype=bool)
        centers = np.asarray(starts, dtype=float) + window / 2
        # Bridge only short interior interruptions; never extend the start/end
        # across a pause or let a short isolated motion qualify as walking.
        joined = moving.copy()
        good = np.flatnonzero(moving)
        for first, last in zip(good[:-1], good[1:]):
            if (
                last > first + 1
                and (centers[last] - centers[first]) / fps <= cfg["max_gap_seconds"]
            ):
                joined[first : last + 1] = True
        edges = np.diff(np.r_[False, joined, False].astype(int))
        runs = []
        for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            last = stop - 1
            # Union of qualifying window supports must last min_motion_seconds.
            duration = (starts[last] + window - starts[first]) / fps
            if duration + 1e-9 < cfg["min_motion_seconds"]:
                continue
            reaches_cap = starts[last] + window == cap and end == cap + 1
            # A final good window alone can straddle a stop. Confirm that the
            # final lag interval itself is still horizontal common motion.
            reaches_cap = bool(
                reaches_cap
                and hspeed[-1] >= cfg["min_common_speed"]
                and hfrac[-1] >= cfg["min_horizontal_fraction"]
                and cosine[-1] >= cfg["min_direction_cosine"]
            )
            boundary = (
                cap
                if reaches_cap
                else int(
                    math.floor(
                        (centers[last] + centers[stop]) / 2
                        if stop < len(centers)
                        else centers[last]
                    )
                )
            )
            runs.append(
                dict(
                    start_frame=starts[first],
                    end_frame=min(cap, boundary),
                    support_end_frame=starts[last] + window,
                    duration_seconds=duration,
                    reaches_cap=reaches_cap,
                )
            )
        metrics.update(
            evidence_start_frame=0,
            searched_until_frame=end - 1,
            vertical_axis=z,
            motion_runs=runs,
            motion_run_count=len(runs),
        )
        if not runs:
            return na("no_sustained_horizontal_motion")
        selected = runs[-1]
        cut = selected["end_frame"]
        metrics.update(
            common_motion_start_frame=selected["start_frame"],
            common_motion_end_frame=cut,
            transition_frame=cut,
            trigger="moving_at_cap" if selected["reaches_cap"] else "last_motion_end",
            candidate_trimmed_head=cut,
        )
        if cut / fps < cfg["min_trim_seconds"]:
            return na("candidate_too_early")
        if total - cut < cfg["min_kept_frames"]:
            return na("too_short_after_trim")
        metrics["trimmed_head"] = cut
        return StageResult(
            StageStatus.PASS,
            [[cut, total]],
            metrics,
            events=[
                review_event(
                    episode,
                    self.stage_name,
                    "human_motion_trim_head",
                    f"前{number(cfg['max_trim_seconds'])}秒内最后持续水平共同运动结束："
                    f"裁剪{cut}帧（{number(cut/fps)}秒）；触发={metrics['trigger']}。仅使用双手位置与旋转。",
                    start=0,
                    length=cut,
                )
            ],
        )


FILTER_DEFINITION = FilterDefinition(
    filter_class=HumanMotionTrimFilter,
    schema=HumanMotionSchema,
    validate_config=_validate_config,
    validate_runtime=_validate_runtime,
)
