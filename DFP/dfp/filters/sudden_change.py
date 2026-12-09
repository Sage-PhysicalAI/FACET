"""Detect abrupt changes at frame granularity."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils.robust import abs_diff_padded, quantile, scaled_mad
from ..utils.segments import flags_to_keep_segments
from ..utils.smoothing import median_cascade, savgol_smooth
from ..utils.validation import is_strict_int_at_least, require
from .events import review_event, number
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    interpolate_stage_signal,
    validate_not_applicable_policy,
)


@dataclass
class SuddenChangeSchema:
    type: str = "SuddenChangeFilter"
    not_applicable_policy: str = "keep"
    inputs: list[str] = field(default_factory=list)
    multiplier: float = 1.0
    scale_residual: float = 6.0
    scale_accel: float = 6.0
    scale_jerk: float = 6.0
    min_episode_len: int = 8


def _validate_config(stage_name, config, signals) -> None:
    validate_not_applicable_policy(stage_name, config)
    inputs = config["inputs"]
    if not inputs:
        raise ValueError(f"{stage_name}: inputs must be non-empty")
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"{stage_name}: inputs has duplicate entries")
    for signal_name in inputs:
        if signal_name not in signals:
            raise ValueError(
                f"{stage_name}: inputs references unknown signal {signal_name!r}"
            )
    require(config["multiplier"] > 0, f"{stage_name}: multiplier must be > 0")
    for key in ("scale_residual", "scale_accel", "scale_jerk"):
        require(config[key] > 0, f"{stage_name}: {key} must be > 0")
    require(
        is_strict_int_at_least(config["min_episode_len"], 4),
        f"{stage_name}: min_episode_len must be int >= 4",
    )


ROLE_FLOORS = {
    "ee_pos": (0.018, 0.032, 0.052),
    "ee_rot": (0.16, 0.28, 0.45),
    "joint": (0.08, 0.16, 0.25),
    "gripper": (0.18, 0.30, 0.45),
    "hand": (0.18, 0.30, 0.45),
    "velocity": (0.80, 1.50, 2.50),
    "other": (0.12, 0.20, 0.30),
}

RANGE_FRACTIONS = {
    "ee_pos": (0.025, 0.045, 0.070),
    "ee_rot": (0.035, 0.060, 0.090),
    "joint": (0.035, 0.060, 0.090),
    "gripper": (0.060, 0.090, 0.130),
    "hand": (0.060, 0.090, 0.130),
    "velocity": (0.050, 0.080, 0.120),
    "other": (0.040, 0.070, 0.100),
}

_METRIC_INDEX = {"residual": 0, "accel": 1, "jerk": 2}


class SuddenChangeFilter(BaseFilter):
    unit = "frame"
    INTERPOLATION = "linear_nonfinite"

    def evaluate(self, episode) -> StageResult:
        cfg = self.config
        T = episode.length
        metrics: dict = {"preprocessing": self.preprocessing_metrics({})}
        if T < int(cfg["min_episode_len"]):
            return self._not_applicable(metrics, "too_short_for_smoothing", T)
        candidate_found = False
        flags = np.zeros(T, dtype=bool)
        metrics["signals"] = {}
        events: list[dict] = []
        for sig_name in cfg["inputs"]:
            X, interpolation = interpolate_stage_signal(episode.signals[sig_name])
            metrics["preprocessing"]["signals"][sig_name] = interpolation
            valid = episode.valid_dims[sig_name]
            mask = episode.finite_mask[sig_name]
            roles = episode.roles[sig_name]
            if not valid.any():
                metrics["signals"][sig_name] = {
                    "flagged_frames": 0,
                    "skipped": "no_valid_dims",
                }
                continue
            candidate_found = True
            trend = savgol_smooth(median_cascade(X, (3, 5)), window=11, polyorder=3)
            residual = np.abs(X - trend)
            accel = abs_diff_padded(X, 2)
            jerk = abs_diff_padded(X, 3)
            sig_flags = np.zeros(T, dtype=bool)
            dim_metrics: dict = {}
            for d in np.flatnonzero(valid):
                role = roles[d] if roles[d] in ROLE_FLOORS else "other"
                p_range = quantile(X[:, d], 0.99) - quantile(X[:, d], 0.01)
                thr = {}
                for m_name, m_arr, scale_key in (
                    ("residual", residual, "scale_residual"),
                    ("accel", accel, "scale_accel"),
                    ("jerk", jerk, "scale_jerk"),
                ):
                    mi = _METRIC_INDEX[m_name]
                    thr[m_name] = float(cfg["multiplier"]) * max(
                        ROLE_FLOORS[role][mi],
                        RANGE_FRACTIONS[role][mi] * p_range,
                        float(cfg[scale_key]) * scaled_mad(m_arr[:, d]),
                    )
                hit = (residual[:, d] > thr["residual"]) & (
                    (accel[:, d] > thr["accel"]) | (jerk[:, d] > thr["jerk"])
                )
                # Non-finite samples are flags only in otherwise valid dimensions.
                hit |= ~mask[:, d]
                sig_flags |= hit
                for t in np.flatnonzero(hit):
                    absolute_frame = episode.frame_offset + int(t)
                    if not mask[t, d]:
                        reason = f"{sig_name}[{d}] 帧{absolute_frame}原始信号为非有限值；不是由平滑后的突变指标判定。"
                    else:
                        reason = (
                            f"{sig_name}[{d}] 帧{absolute_frame}突变；"
                            f"残差={number(residual[t,d])}（阈值{number(thr['residual'])}），"
                            f"加速度差分={number(accel[t,d])}（阈值{number(thr['accel'])}），"
                            f"jerk差分={number(jerk[t,d])}（阈值{number(thr['jerk'])}）；"
                            "判定：残差超限且加速度差分或jerk差分超限；指标基于本过滤器插值和平滑处理。"
                        )
                    events.append(
                        review_event(
                            episode,
                            self.stage_name,
                            "sudden_change_flag",
                            reason,
                            start=int(t),
                            length=1,
                            signal=sig_name,
                            dim=int(d),
                        )
                    )
                dim_metrics[str(int(d))] = {
                    "dim_name": episode.dim_names[sig_name][d],
                    "thresholds": thr,
                    "flagged": int(hit.sum()),
                }
            flags |= sig_flags
            metrics["signals"][sig_name] = {
                "flagged_frames": int(sig_flags.sum()),
                "dims": dim_metrics,
            }
        if not candidate_found:
            return self._not_applicable(metrics, "invalid_dimensions", T)
        metrics["flagged_total"] = int(flags.sum())
        segments = flags_to_keep_segments(flags)
        if not segments:
            return StageResult(StageStatus.FILTER, [], metrics, events=events)
        return StageResult(StageStatus.PASS, segments, metrics, events=events)

    @staticmethod
    def _not_applicable(metrics: dict, reason: str, length: int) -> StageResult:
        result = StageResult.na(reason, length)
        result.metrics["preprocessing"] = metrics["preprocessing"]
        return result


FILTER_DEFINITION = FilterDefinition(
    filter_class=SuddenChangeFilter,
    schema=SuddenChangeSchema,
    validate_config=_validate_config,
)
