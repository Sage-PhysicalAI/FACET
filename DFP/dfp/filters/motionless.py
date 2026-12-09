"""Remove stationary spans from an episode.

By default the stationary waiting at the head and at the tail is trimmed
first, as ``scope: head_tail`` does, and every long stationary span inside
the kept interval is removed afterwards.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from ..utils.robust import masked_row_quantile, quantile
from ..utils.rotation import rotvec_to_quat
from ..utils.segments import true_runs
from ..utils.validation import is_strict_int_at_least, require
from .events import number, review_event, unavailable_event
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)

DEFAULT_SCOPE = "full_episode"


@dataclass
class MotionlessInputsSchema:
    score: list[str] = field(default_factory=list)
    diagnostic: list[str] = field(default_factory=list)


@dataclass
class MotionlessSchema:
    type: str = "MotionlessTrimFilter"
    not_applicable_policy: str = "keep"
    inputs: MotionlessInputsSchema = field(default_factory=MotionlessInputsSchema)
    static_abs_floor: float = 1e-8
    abs_floor: float = 1e-6
    frac: float = 0.15
    floor: float = 0.03
    ceiling: float = 0.30
    min_range: float = 0.12
    min_high: float = 0.20
    min_active_run: int = 3
    pre_roll: int = 2
    post_roll: int = 2
    min_trim_frames: int = 8
    min_kept_frames: int = 33
    drop_all_static: bool = False
    drop_too_short_after_trim: bool = False
    scope: str = DEFAULT_SCOPE
    score_mode: str = "relative_quantile"
    min_static_seconds: float = 2.0
    boundary_keep_seconds: float = 0.1
    physical_window_seconds: float = 0.4
    physical_position_m: float = 0.002
    physical_rotation_rad: float = 0.008726646259971648  # 0.5 degrees
    physical_gripper: float = 0.01
    physical_joint_rad: float = 0.008726646259971648  # 0.5 degrees


def _validate_config(stage_name, config, signals) -> None:
    validate_not_applicable_policy(stage_name, config)
    score_mode = config.get("score_mode", "relative_quantile")
    if score_mode not in ("relative_quantile", "physical_window"):
        raise ValueError(
            f"{stage_name}: score_mode must be relative_quantile|physical_window, "
            f"got {score_mode!r}"
        )
    scope = config.get("scope", DEFAULT_SCOPE)
    if scope not in ("head_tail", "full_episode"):
        raise ValueError(
            f"{stage_name}: scope must be head_tail|full_episode, got {scope!r}"
        )
    physical_keys = [
        "physical_window_seconds",
        "physical_position_m",
        "physical_rotation_rad",
        "physical_gripper",
    ]
    if scope == "full_episode":
        # The static spans are always scored with the physical tolerances.
        physical_keys.append("physical_joint_rad")
    if score_mode == "physical_window" or scope == "full_episode":
        for key in physical_keys:
            require(
                np.isfinite(config[key]) and config[key] > 0,
                f"{stage_name}: {key} must be finite and > 0",
            )
    if scope == "full_episode":
        for key in ("min_static_seconds", "boundary_keep_seconds"):
            value = config[key]
            require(
                not isinstance(value, bool) and np.isfinite(value) and value >= 0,
                f"{stage_name}: {key} must be finite and >= 0",
            )
        require(
            config["min_static_seconds"] > 0,
            f"{stage_name}: min_static_seconds must be > 0",
        )
    inputs = config["inputs"]
    score = inputs["score"]
    if not score:
        raise ValueError(f"{stage_name}: inputs.score must be non-empty")
    for group in ("score", "diagnostic"):
        names = inputs[group]
        if len(set(names)) != len(names):
            raise ValueError(f"{stage_name}: inputs.{group} has duplicate entries")
        for signal_name in names:
            if signal_name not in signals:
                raise ValueError(
                    f"{stage_name}: inputs.{group} references unknown signal "
                    f"{signal_name!r}"
                )

    require(
        config["floor"] <= config["ceiling"], f"{stage_name}: floor must be <= ceiling"
    )
    require(0.0 <= config["frac"] <= 1.0, f"{stage_name}: frac must be in [0,1]")
    for key in (
        "static_abs_floor",
        "abs_floor",
        "floor",
        "ceiling",
        "min_range",
        "min_high",
    ):
        require(config[key] >= 0, f"{stage_name}: {key} must be >= 0")
    require(
        is_strict_int_at_least(config["min_active_run"], 1),
        f"{stage_name}: min_active_run must be int >= 1",
    )
    for key in ("pre_roll", "post_roll", "min_trim_frames"):
        require(
            is_strict_int_at_least(config[key], 0),
            f"{stage_name}: {key} must be int >= 0",
        )
    require(
        is_strict_int_at_least(config["min_kept_frames"], 1),
        f"{stage_name}: min_kept_frames must be int >= 1",
    )


def _validate_runtime(stage_name, config, layouts) -> None:
    scope = config.get("scope", DEFAULT_SCOPE)
    physical = config.get("score_mode", "relative_quantile") == "physical_window"
    if scope == "head_tail" and not physical:
        return
    for name in config["inputs"]["score"]:
        role_groups(name, list(layouts[name].final_roles), stage_name)


def _window_has_invalid(valid: np.ndarray, lag: int) -> np.ndarray:
    """Return which windows of ``lag + 1`` frames contain an invalid frame."""
    row_valid = valid.all(axis=1)
    invalid_before = np.concatenate(([0], np.cumsum(~row_valid)))
    return invalid_before[lag + 1 :] - invalid_before[: len(row_valid) - lag] != 0


def role_groups(name: str, roles, stage_name: str = "") -> list[tuple[str, list[int]]]:
    """Split the dimensions of a signal into the groups Motionless can score.

    Three consecutive ``ee_pos`` roles form a point and three consecutive
    ``ee_rot`` roles an orientation; every ``joint`` or ``gripper`` role is a
    group of its own.  The other roles have no physical unit.
    """
    prefix = f"{stage_name}: " if stage_name else ""
    groups: list[tuple[str, list[int]]] = []
    start = 0
    while start < len(roles):
        end = start + 1
        while end < len(roles) and roles[end] == roles[start]:
            end += 1
        dims = list(range(start, end))
        role = roles[start]
        if role in ("joint", "gripper"):
            groups.extend((role, [dim]) for dim in dims)
        elif len(dims) == 3 and role in ("ee_pos", "ee_rot"):
            groups.append(("pos" if role == "ee_pos" else "rot", dims))
        else:
            raise ValueError(
                f"{prefix}{name!r} cannot be scored by physical tolerances: roles "
                f"{list(roles)} need joint or gripper dimensions, or xyz position "
                "and rotation-vector triples"
            )
        start = end
    return groups


def _window_metric(values, groups, lag, cfg) -> np.ndarray:
    """Excursion inside each window in units of the tolerances.

    ``metric[t]`` compares every frame of the window ``[t, t + lag]`` with the
    first state of the window, so a small loop cannot cancel itself.
    """
    if not np.isfinite(values).all():
        # Invalid frames are never assessed; keep them from raising warnings.
        values = np.where(np.isfinite(values), values, np.nan)
    windows = values.shape[0] - lag
    metric = np.zeros(windows)
    for kind, dims in groups:
        columns = values[:, dims]
        if kind == "pos":
            excursion = np.zeros(windows)
            for offset in range(1, lag + 1):
                moved = columns[offset : offset + windows] - columns[:windows]
                excursion = np.maximum(excursion, np.linalg.norm(moved, axis=1))
            ratio = excursion / float(cfg["physical_position_m"])
        elif kind == "rot":
            quat = np.full((values.shape[0], 4), np.nan)
            finite = np.isfinite(columns).all(axis=1)
            if finite.any():
                quat[finite] = rotvec_to_quat(columns[finite])
            excursion = np.zeros(windows)
            for offset in range(1, lag + 1):
                dot = np.sum(quat[offset : offset + windows] * quat[:windows], axis=1)
                turned = 2 * np.arccos(np.clip(np.abs(dot), 0, 1))
                excursion = np.maximum(excursion, turned)
            ratio = excursion / float(cfg["physical_rotation_rad"])
        else:
            spans = np.lib.stride_tricks.sliding_window_view(columns, lag + 1, axis=0)
            excursion = np.ptp(spans, axis=-1).max(axis=1)
            key = "physical_joint_rad" if kind == "joint" else "physical_gripper"
            ratio = excursion / float(cfg[key])
        metric = np.maximum(metric, ratio)
    return metric


def _span_excursion(values, groups, cfg) -> dict:
    """Largest excursion of every group over a span, in units of tolerances.

    A slow closing action must stay visible even when every short window of
    the span changes by less than its tolerance.
    """
    summary: dict = {}
    for kind, dims in groups:
        columns = values[:, dims]
        if kind == "pos":
            excursion = float(np.linalg.norm(columns - columns[0], axis=1).max())
            key, tolerance = "excursion_m", "physical_position_m"
        elif kind == "rot":
            quat = rotvec_to_quat(columns)
            turned = np.abs(quat @ quat[0])
            excursion = float((2 * np.arccos(np.clip(turned, 0, 1))).max())
            key, tolerance = "excursion_rad", "physical_rotation_rad"
        elif kind == "joint":
            excursion = float(np.ptp(columns, axis=0).max())
            key, tolerance = "range_rad", "physical_joint_rad"
        else:
            excursion = float(np.ptp(columns))
            key, tolerance = "opening_range", "physical_gripper"
        # A kind can appear more than once, for example for two arms.
        summary[key] = float(np.maximum(summary.get(key, -np.inf), excursion))
        summary["ratio"] = float(
            np.maximum(summary.get("ratio", 0.0), excursion / float(cfg[tolerance]))
        )
    return summary


FRAME_KEYS = ("start_frame", "end_frame", "rejected_start", "rejected_end")


def _shift_frames(metrics: dict, offset: int) -> dict:
    """Express the frame numbers of a span result in whole-episode frames."""
    shifted = dict(metrics)
    for key in ("static_candidates", "protected_candidates"):
        shifted[key] = [
            {
                field: value + offset if field in FRAME_KEYS else value
                for field, value in item.items()
            }
            for item in metrics.get(key, [])
        ]
    for key in ("evaluated_segments", "rejected_segments"):
        shifted[key] = [[a + offset, b + offset] for a, b in metrics.get(key, [])]
    return shifted


class MotionlessTrimFilter(BaseFilter):
    unit = "frame"

    def _effective_dims(self, episode, sig_names, T):
        """Select dimensions backed by enough *real adjacent transitions*.

        Canonical signal values are interpolated, so counting finite samples and
        differentiating those values would turn a long missing interval into
        fictitious motion.  The original finite mask remains the authority.
        """
        need = max(2, min(8, T - 1))
        blocks, mask_blocks, valid_cols = [], [], []
        offset = 0
        for name in sig_names:
            X = episode.signals[name]
            mask = episode.finite_mask[name]
            vdims = episode.valid_dims[name]
            for d in range(X.shape[1]):
                real_transitions = mask[:-1, d] & mask[1:, d]
                if vdims[d] and int(real_transitions.sum()) >= need:
                    valid_cols.append(offset + d)
            blocks.append(X)
            mask_blocks.append(mask)
            offset += X.shape[1]
        return np.hstack(blocks), np.hstack(mask_blocks), valid_cols

    def _score_pipeline(self, S, finite_mask, cfg):
        """Return normalized scores and which transitions contain real data."""
        dS = np.abs(np.diff(S, axis=0))
        transition_mask = finite_mask[:-1] & finite_mask[1:] & np.isfinite(dS)
        scale = np.asarray(
            [
                np.quantile(dS[transition_mask[:, d], d], 0.95, method="linear")
                for d in range(dS.shape[1])
            ]
        )
        scale = np.maximum(scale, float(cfg["abs_floor"]))
        normalized = dS / scale[None, :]
        score_valid = transition_mask.any(axis=1)
        score = masked_row_quantile(normalized, transition_mask, 0.80)
        return score, score_valid

    def evaluate(self, episode) -> StageResult:
        result = self._evaluate(episode)
        metrics = result.metrics
        if result.status is StageStatus.FILTER:
            if metrics.get("filter_reason") == "all_static":
                values, mask, dims = self._effective_dims(
                    episode, list(self.config["inputs"]["score"]), episode.length
                )
                delta = np.abs(np.diff(values[:, dims], axis=0))
                finite = mask[:, dims]
                real = finite[:-1] & finite[1:] & np.isfinite(delta)
                reason = (
                    f"整段静止；有效维度最大相邻变化={number(delta[real].max())}，"
                    f"低于 static_abs_floor={number(self.config['static_abs_floor'])}；"
                    "drop_all_static=True，整段过滤。"
                )
            else:
                reason = (
                    f"静止裁剪后保留长度不足；活动评分阈值={number(metrics.get('threshold'))}；"
                    f"最少保留帧={self.config['min_kept_frames']}；"
                    f"候选头部裁剪={metrics['candidate_trimmed_head']}帧，"
                    f"尾部={metrics['candidate_trimmed_tail']}帧；drop_too_short_after_trim=True。"
                )
            result.events.append(
                review_event(
                    episode, self.stage_name, "motionless_episode_filter", reason
                )
            )
        elif result.status is StageStatus.PASS:
            for kind, start, length in (
                ("motionless_trim_head", 0, metrics.get("trimmed_head", 0)),
                (
                    "motionless_trim_tail",
                    episode.length - metrics.get("trimmed_tail", 0),
                    metrics.get("trimmed_tail", 0),
                ),
            ):
                if length:
                    reason = (
                        f"静止{'头部' if start == 0 else '尾部'}裁剪候选，共{length}帧；"
                        f"活动评分阈值={number(metrics.get('threshold'))}；"
                        f"最小连续活动={self.config['min_active_run']}个转移，"
                        f"前后保留={self.config['pre_roll']}/{self.config['post_roll']}帧。"
                        "区间为裁剪策略选择，不代表每一帧评分都低于阈值。"
                    )
                    if metrics.get("score_mode") == "physical_window":
                        reason += (
                            f"物理窗口={self.config['physical_window_seconds']}秒；"
                            f"位置={self.config['physical_position_m'] * 1000:g}mm、"
                            f"旋转={np.rad2deg(self.config['physical_rotation_rad']):g}度、"
                            f"夹爪开度={self.config['physical_gripper']:g}。"
                        )
                    result.events.append(
                        review_event(
                            episode,
                            self.stage_name,
                            kind,
                            reason,
                            start=start,
                            length=length,
                        )
                    )
        if self.config.get("scope", DEFAULT_SCOPE) == "full_episode":
            result = self._remove_static_spans(episode, result)
        return result

    def _evaluate(self, episode) -> StageResult:
        if self.config.get("score_mode", "relative_quantile") == "physical_window":
            return self._evaluate_physical(episode)
        cfg = self.config
        T = episode.length
        score_sigs = list(cfg["inputs"]["score"])
        metrics: dict = {}
        # Diagnostic signals use the same scoring and dimension selection.
        for name in cfg["inputs"].get("diagnostic") or []:
            bucket = metrics.setdefault("diagnostic", {})
            if T < 2:
                bucket[name] = {"skipped": "too_short"}
                continue
            diag_all, diag_mask, diag_cols = self._effective_dims(episode, [name], T)
            if not diag_cols:
                bucket[name] = {"skipped": "no_valid_dims"}
            else:
                s, valid = self._score_pipeline(
                    diag_all[:, diag_cols], diag_mask[:, diag_cols], cfg
                )
                bucket[name] = {
                    "score_q50": quantile(s[valid], 0.50),
                    "score_q90": quantile(s[valid], 0.90),
                }

        if T < int(cfg["min_kept_frames"]):
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="too_short"),
            )
        S_all, S_mask, valid_cols = self._effective_dims(episode, score_sigs, T)
        if not valid_cols:
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="invalid_dimensions"),
            )
        S = S_all[:, valid_cols]
        finite = S_mask[:, valid_cols]
        dS = np.abs(np.diff(S, axis=0))
        real = finite[:-1] & finite[1:] & np.isfinite(dS)
        if float(dS[real].max()) < float(cfg["static_abs_floor"]):
            if cfg["drop_all_static"]:
                return StageResult(
                    StageStatus.FILTER, [], dict(metrics, filter_reason="all_static")
                )
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="all_static"),
            )
        score, score_valid = self._score_pipeline(S, finite, cfg)
        valid_scores = score[score_valid]
        q10, q20, q90 = (quantile(valid_scores, q) for q in (0.10, 0.20, 0.90))
        threshold = float(
            np.clip(
                q20 + float(cfg["frac"]) * (q90 - q20),
                float(cfg["floor"]),
                float(cfg["ceiling"]),
            )
        )
        metrics["threshold"] = threshold
        dynamic = (q90 - q10 >= float(cfg["min_range"])) and (
            q90 >= float(cfg["min_high"])
        )
        if not dynamic:
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="low_motion_contrast"),
            )
        active = score_valid & (score > threshold)
        runs = true_runs(active)
        runs = [r for r in runs if r[1] - r[0] >= int(cfg["min_active_run"])]
        if not runs:
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="no_sustained_activity"),
            )
        first_start, last_end = runs[0][0], runs[-1][1] - 1
        metrics["first_active"], metrics["last_active"] = int(first_start), int(
            last_end
        )
        start = max(0, first_start - int(cfg["pre_roll"]))
        # active[t] describes the transition frame t -> frame t+1.  The
        # half-open kept interval must therefore include t+1 as well, making
        # its minimum exclusive endpoint last_active + 2.
        end = min(T, last_end + 2 + int(cfg["post_roll"]))
        if start < int(cfg["min_trim_frames"]):
            start = 0
        if T - end < int(cfg["min_trim_frames"]):
            end = T
        metrics["candidate_trimmed_head"] = start
        metrics["candidate_trimmed_tail"] = T - end
        if end - start < int(cfg["min_kept_frames"]):
            if cfg["drop_too_short_after_trim"]:
                return StageResult(
                    StageStatus.FILTER,
                    [],
                    dict(
                        metrics,
                        trimmed_head=None,
                        trimmed_tail=None,
                        filter_reason="too_short_after_trim",
                    ),
                )
            # Keeping a short candidate is an explicit pass, not an NA result.
            return StageResult(
                StageStatus.PASS,
                [[0, T]],
                dict(
                    metrics,
                    trimmed_head=0,
                    trimmed_tail=0,
                    too_short_after_trim_kept=True,
                ),
            )
        metrics["trimmed_head"], metrics["trimmed_tail"] = start, T - end
        return StageResult(StageStatus.PASS, [[start, end]], metrics)

    def _evaluate_physical(self, episode) -> StageResult:
        """Score with fixed physical excursions instead of episode quantiles.

        ``score[t]`` describes the window ``[t, t + lag]`` relative to its
        first state, so a small loop cannot cancel itself.  A window is only
        assessed when every frame it covers is finite; no difference is taken
        across an invalid gap.
        """
        cfg = self.config
        T = episode.length
        fps = float(episode.fps)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Physical Motionless requires a finite positive FPS")
        lag = max(1, round(float(cfg["physical_window_seconds"]) * fps))
        metrics: dict = {
            "score_mode": "physical_window",
            "threshold": 1.0,
            "window_frames": lag + 1,
            "position_threshold_m": cfg["physical_position_m"],
            "rotation_threshold_rad": cfg["physical_rotation_rad"],
            "gripper_threshold": cfg["physical_gripper"],
        }
        if T < max(int(cfg["min_kept_frames"]), lag + 1):
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="too_short"),
            )
        windows = T - lag
        score = np.zeros(windows)
        scored = np.zeros(windows, bool)
        for name, groups in self._role_groups(episode).items():
            values = np.asarray(episode.signals[name], dtype=np.float64)
            valid = np.asarray(episode.finite_mask[name]) & np.isfinite(values)
            # A window is assessed only when it contains no invalid frame.
            ok = ~_window_has_invalid(valid, lag)
            metric = _window_metric(values, groups, lag, cfg)
            score[ok] = np.maximum(score[ok], metric[ok])
            scored |= ok
        active = scored & (score >= 1)
        runs = [
            r for r in true_runs(active) if r[1] - r[0] >= int(cfg["min_active_run"])
        ]
        metrics["assessed_windows"] = int(scored.sum())
        if not runs:
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, T]],
                dict(metrics, na_reason="no_sustained_physical_activity"),
            )
        first, last = runs[0][0], runs[-1][1] - 1
        metrics["first_active"], metrics["last_active"] = first, last
        # score[t] describes the window [t, t + lag], so the kept interval
        # covers the whole last active window in addition to the post-roll.
        start = max(0, first - int(cfg["pre_roll"]))
        end = min(T, last + lag + 1 + int(cfg["post_roll"]))
        if start < int(cfg["min_trim_frames"]):
            start = 0
        if T - end < int(cfg["min_trim_frames"]):
            end = T
        metrics["candidate_trimmed_head"] = start
        metrics["candidate_trimmed_tail"] = T - end
        if end - start < int(cfg["min_kept_frames"]):
            # Keeping a short candidate is an explicit pass, not an NA result.
            return StageResult(
                StageStatus.PASS,
                [[0, T]],
                dict(
                    metrics,
                    trimmed_head=0,
                    trimmed_tail=0,
                    too_short_after_trim_kept=True,
                ),
            )
        metrics["trimmed_head"], metrics["trimmed_tail"] = start, T - end
        return StageResult(StageStatus.PASS, [[start, end]], metrics)

    def _role_groups(self, episode) -> dict:
        """The scorable dimension groups of every score signal."""
        return {
            name: role_groups(name, list(episode.roles[name]), self.stage_name)
            for name in self.config["inputs"]["score"]
        }

    def _static_windows(self, episode, lag, groups_by_name):
        """Find the windows in which no score signal exceeds its tolerance."""
        cfg = self.config
        windows = episode.length - lag
        score = np.zeros(windows)
        assessed = np.ones(windows, bool)
        for name, groups in groups_by_name.items():
            values = np.asarray(episode.signals[name], dtype=np.float64)
            valid = np.asarray(episode.finite_mask[name]) & np.isfinite(values)
            # A window is assessed only when every signal is valid in it.
            ok = ~_window_has_invalid(valid, lag)
            assessed &= ok
            metric = _window_metric(values, groups, lag, cfg)
            score[ok] = np.maximum(score[ok], metric[ok])
        return assessed & (score < 1), assessed

    def _evaluate_static_spans(self, episode) -> StageResult:
        """Remove every static span that lasts ``min_static_seconds`` or more."""
        cfg = self.config
        T = episode.length
        fps = float(episode.fps)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Full-episode Motionless requires positive finite FPS")
        if T < max(2, int(cfg["min_kept_frames"])):
            return StageResult.na("too_short", T)
        lag = max(1, round(float(cfg["physical_window_seconds"]) * fps))
        if T <= lag:
            return StageResult.na("too_short_for_physical_window", T)
        groups_by_name = self._role_groups(episode)
        static, assessed = self._static_windows(episode, lag, groups_by_name)
        reject = np.zeros(T, bool)
        evaluated = np.zeros(T, bool)
        # Frame evidence is expanded only inside the windows that were valid
        # from beginning to end; nothing is interpolated across a gap.
        for a, b in true_runs(assessed):
            evaluated[a : b + lag] = True
        padding = math.ceil(float(cfg["boundary_keep_seconds"]) * fps)
        complete = np.logical_and.reduce(
            [
                (
                    np.asarray(episode.finite_mask[name])
                    & np.isfinite(episode.signals[name])
                ).all(axis=1)
                for name in cfg["inputs"]["score"]
            ]
        )
        candidates, protected = [], []
        for a, b in true_runs(static):
            end = min(T, b + lag)
            duration = (end - a - 1) / fps
            if duration + 1e-10 < float(cfg["min_static_seconds"]):
                continue
            excursion = {
                name: _span_excursion(
                    np.asarray(episode.signals[name], dtype=np.float64)[a:end],
                    groups,
                    cfg,
                )
                for name, groups in groups_by_name.items()
            }
            span = {"start_frame": a, "end_frame": end, "seconds": duration}
            if any(item["ratio"] >= 1 for item in excursion.values()):
                protected.append(
                    dict(span, reason="cumulative_excursion", signals=excursion)
                )
                continue
            # Keep a margin on a side only when it lies inside the episode
            # and next to valid frames.
            start_cut = a + padding if a > 0 and complete[a - 1] else a
            stop_cut = end - padding if end < T and complete[end] else end
            if stop_cut - start_cut < max(1, int(cfg["min_trim_frames"])):
                continue
            reject[start_cut:stop_cut] = True
            candidates.append(
                dict(
                    span,
                    rejected_start=start_cut,
                    rejected_end=stop_cut,
                    signals=excursion,
                )
            )
        # A frame is never rejected without evidence from every signal.
        reject &= complete & evaluated
        metrics = {
            "window_frames": lag + 1,
            "min_static_seconds": cfg["min_static_seconds"],
            "boundary_keep_seconds": cfg["boundary_keep_seconds"],
            "boundary_keep_frames": padding,
            "joint_threshold_rad": cfg["physical_joint_rad"],
            "position_threshold_m": cfg["physical_position_m"],
            "rotation_threshold_rad": cfg["physical_rotation_rad"],
            "gripper_threshold": cfg["physical_gripper"],
            "static_candidates": candidates,
            "protected_candidates": protected,
            "rejected_frames": int(reject.sum()),
            "evaluated_segments": true_runs(evaluated & complete),
            "rejected_segments": true_runs(reject),
        }
        if reject.all():
            if not cfg["drop_all_static"]:
                return StageResult(
                    StageStatus.NOT_APPLICABLE,
                    [[0, T]],
                    dict(metrics, na_reason="all_static_kept_by_policy"),
                )
            status, kept = StageStatus.FILTER, []
        else:
            status, kept = StageStatus.PASS, true_runs(~reject)
        result = StageResult(status, kept, metrics)
        reason = (
            f"静止段检测；窗口={cfg['physical_window_seconds']:g}秒，"
            f"最短持续{cfg['min_static_seconds']:g}秒，"
            f"两端各保护{cfg['boundary_keep_seconds']:g}秒；"
            f"关节={np.rad2deg(cfg['physical_joint_rad']):g}度、"
            f"位置={cfg['physical_position_m'] * 1000:g}mm、"
            f"旋转={np.rad2deg(cfg['physical_rotation_rad']):g}度、"
            f"夹爪={cfg['physical_gripper']:g}；"
            "任一 signal 在窗口内或累计超出容差即视为运动并保留。"
        )
        for start, end in true_runs(reject):
            result.events.append(
                review_event(
                    episode,
                    self.stage_name,
                    "motionless_full_static_span",
                    reason,
                    start=start,
                    length=end - start,
                )
            )
        return result

    def _remove_static_spans(self, episode, head: StageResult) -> StageResult:
        """Remove the long static spans inside what the head/tail pass kept.

        The span pass sees the kept interval as an episode of its own, exactly
        as a later pipeline group would, and its frames are mapped back to the
        whole episode afterwards.  Without a removed span the verdict of the
        head/tail pass stands.
        """
        cfg = self.config
        if head.status is StageStatus.FILTER:
            return head
        if head.status is StageStatus.NOT_APPLICABLE:
            if cfg.get("not_applicable_policy", "keep") == "filter":
                return head
            start, end = 0, episode.length
        else:
            start, end = head.keep_segments[0]
        spans = self._evaluate_static_spans(_window(episode, start, end))
        span_metrics = _shift_frames(spans.metrics, start)
        span_metrics.pop("na_reason", None)
        span_metrics["interval"] = [start, end]
        if spans.status is StageStatus.PASS and not spans.events:
            head.metrics.update(scope="full_episode", static_spans=span_metrics)
            return head
        metrics = dict(head.metrics, scope="full_episode", static_spans=span_metrics)
        head_na = metrics.pop("na_reason", None)
        if head_na is not None and head_na != spans.metrics.get("na_reason"):
            metrics["head_tail_na_reason"] = head_na
        events = list(head.events)
        events.extend(
            dict(event, frame_index=event["frame_index"] + start)
            for event in spans.events
        )
        if spans.status is StageStatus.PASS:
            kept = [[start + a, start + b] for a, b in spans.keep_segments]
            return StageResult(StageStatus.PASS, kept, metrics, events=events)
        if spans.status is StageStatus.FILTER:
            return StageResult(
                StageStatus.FILTER,
                [],
                dict(metrics, filter_reason="all_static"),
                events=events,
            )
        na_reason = spans.metrics["na_reason"]
        result = StageResult(
            StageStatus.NOT_APPLICABLE,
            [[start, end]],
            dict(metrics, na_reason=na_reason),
            events=events,
        )
        result.events.append(unavailable_event(episode, self.stage_name, result))
        return result


def _window(episode, start: int, end: int):
    """The frames ``[start, end)`` of an episode as an episode of their own."""
    return dataclasses.replace(
        episode,
        length=end - start,
        signals={name: values[start:end] for name, values in episode.signals.items()},
        finite_mask={
            name: mask[start:end] for name, mask in episode.finite_mask.items()
        },
        frame_offset=episode.frame_offset + start,
    )


FILTER_DEFINITION = FilterDefinition(
    filter_class=MotionlessTrimFilter,
    schema=MotionlessSchema,
    validate_config=_validate_config,
    validate_runtime=_validate_runtime,
)
