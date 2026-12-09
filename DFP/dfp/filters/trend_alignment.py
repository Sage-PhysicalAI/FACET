"""Validate state-action trends at episode granularity."""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from omegaconf import MISSING

from ..utils.names import has_portable_name_chars
from ..utils.robust import robust_scale
from ..utils.smoothing import rolling_mean, rolling_median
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

_LOGGER = logging.getLogger(__name__)

_EPS_NORM = 1e-12


@dataclass
class ComparisonSpecSchema:
    name: str = MISSING
    state_signal: str = MISSING
    action_signal: str = MISSING
    dims: list[int] = field(default_factory=list)
    dim_map: dict[int, int] | None = None
    action_semantics: str = "absolute"
    action_timing: str = "leads_state"
    delta_compare_mode: str = "integrate"
    mandatory_dims: list[int] = field(default_factory=list)
    optional_dims: list[int] = field(default_factory=list)
    skip_dims: list[int] = field(default_factory=list)
    gripper_dims: list[int] = field(default_factory=list)
    threshold: float | None = None
    gripper_threshold: float | None = None
    not_applicable_policy: str | None = None
    low_motion_policy: str | None = None


@dataclass
class TrendSchema:
    type: str = "TrendAlignmentFilter"
    not_applicable_policy: str = "filter"
    low_motion_policy: str | None = None
    comparisons: list[ComparisonSpecSchema] = field(default_factory=list)
    threshold: float = 0.65
    gripper_threshold: float | None = None
    max_lag: int = 10
    allow_negative_lag: int = 0
    lag_corr_tolerance: float = 0.0
    median_window: int = 5
    mean_window: int = 7
    min_length: int = 24
    min_overlap: int = 16
    min_da_points: int = 8
    eps_frac: float = 0.02
    max_bad_dims: int = 0
    min_motion_range: float = 0.01
    min_motion_diff_scale: float = 0.0


def _resolve_config(config: dict, source_path: Path) -> dict:
    """Resolve comparison fallbacks once, before validation."""

    del source_path
    for comparison in config.get("comparisons") or []:
        if comparison.get("threshold") is None:
            comparison["threshold"] = config["threshold"]
        if comparison.get("gripper_threshold") is None:
            comparison["gripper_threshold"] = (
                config["gripper_threshold"]
                if config.get("gripper_threshold") is not None
                else comparison["threshold"]
            )
        if comparison.get("not_applicable_policy") is None:
            comparison["not_applicable_policy"] = config["not_applicable_policy"]
        if comparison.get("low_motion_policy") is None:
            comparison["low_motion_policy"] = (
                config["low_motion_policy"]
                if config.get("low_motion_policy") is not None
                else comparison["not_applicable_policy"]
            )
    return config


def _validate_config(stage_name, config, signals) -> None:
    validate_not_applicable_policy(stage_name, config)
    comparisons = config["comparisons"]
    if not comparisons:
        raise ValueError(f"{stage_name}: requires at least one comparison")

    require(
        is_strict_int_at_least(config["max_lag"], 0),
        f"{stage_name}: max_lag must be int >= 0",
    )
    require(
        is_strict_int_at_least(config["allow_negative_lag"], 0),
        f"{stage_name}: allow_negative_lag must be int >= 0",
    )
    require(
        config["lag_corr_tolerance"] >= 0,
        f"{stage_name}: lag_corr_tolerance must be >= 0",
    )
    for key in ("median_window", "mean_window"):
        require(
            is_strict_int_at_least(config[key], 1),
            f"{stage_name}: {key} must be int >= 1",
        )
    for key in ("min_length", "min_overlap", "min_da_points"):
        require(
            is_strict_int_at_least(config[key], 1),
            f"{stage_name}: {key} must be int >= 1",
        )
    for key in ("max_bad_dims",):
        require(
            is_strict_int_at_least(config[key], 0),
            f"{stage_name}: {key} must be int >= 0",
        )
    for key in ("eps_frac", "min_motion_range", "min_motion_diff_scale"):
        require(config[key] >= 0, f"{stage_name}: {key} must be >= 0")
    require(
        0.0 <= config["threshold"] <= 1.0, f"{stage_name}: threshold must be in [0,1]"
    )
    if config.get("gripper_threshold") is not None:
        require(
            0.0 <= config["gripper_threshold"] <= 1.0,
            f"{stage_name}: gripper_threshold must be in [0,1]",
        )

    seen_names: set[str] = set()
    for comparison in comparisons:
        name = comparison["name"]
        if not has_portable_name_chars(name):
            raise ValueError(f"{stage_name}: illegal comparison name {name!r}")
        if name in seen_names:
            raise ValueError(f"{stage_name}: duplicate comparison name {name!r}")
        seen_names.add(name)

        for key in ("state_signal", "action_signal"):
            signal_name = comparison[key]
            if signal_name not in signals:
                raise ValueError(
                    f"{stage_name}: comparison {name!r} references unknown signal "
                    f"{signal_name!r}"
                )

        groups = {
            "dims": comparison["dims"],
            "mandatory_dims": comparison["mandatory_dims"],
            "optional_dims": comparison["optional_dims"],
            "skip_dims": comparison["skip_dims"],
            "gripper_dims": comparison["gripper_dims"],
        }
        if not groups["dims"]:
            raise ValueError(f"{stage_name}/{name}: dims must be non-empty")
        for label, values in groups.items():
            if len(set(values)) != len(values):
                raise ValueError(f"{stage_name}/{name}: {label} has duplicate entries")
            if any(not is_strict_int_at_least(value, 0) for value in values):
                raise ValueError(
                    f"{stage_name}/{name}: {label} entries must be non-negative ints"
                )
        dims = set(groups["dims"])
        mandatory = set(groups["mandatory_dims"])
        optional = set(groups["optional_dims"])
        skip = set(groups["skip_dims"])
        if (mandatory & optional) or (mandatory & skip) or (optional & skip):
            raise ValueError(
                f"{stage_name}/{name}: mandatory/optional/skip dims must be "
                "pairwise disjoint (overlap detected)"
            )
        if mandatory | optional | skip != dims:
            raise ValueError(
                f"{stage_name}/{name}: mandatory ∪ optional ∪ skip must equal dims "
                "(union mismatch)"
            )
        if not set(groups["gripper_dims"]) <= dims:
            raise ValueError(
                f"{stage_name}/{name}: gripper_dims must be a subset of dims"
            )

        dim_map = comparison.get("dim_map")
        if dim_map is not None:
            if set(dim_map) != dims:
                raise ValueError(
                    f"{stage_name}/{name}: dim_map key set must equal dims"
                )
            values = list(dim_map.values())
            if any(not is_strict_int_at_least(value, 0) for value in values):
                raise ValueError(
                    f"{stage_name}/{name}: dim_map values must be non-negative ints"
                )
            if len(set(values)) != len(values):
                raise ValueError(f"{stage_name}/{name}: dim_map values must be unique")

        semantics = comparison["action_semantics"]
        if semantics not in ("absolute", "delta", "state_mirror"):
            raise ValueError(
                f"{stage_name}/{name}: action_semantics must be one of "
                f"absolute|delta|state_mirror, got {semantics!r}"
            )
        if comparison["delta_compare_mode"] not in ("integrate", "state_delta"):
            raise ValueError(
                f"{stage_name}/{name}: delta_compare_mode must be one of "
                "integrate|state_delta"
            )
        if comparison["action_timing"] != "leads_state":
            raise ValueError(f"{stage_name}/{name}: action_timing must be leads_state")
        if comparison["not_applicable_policy"] not in ("keep", "filter"):
            raise ValueError(
                f"{stage_name}/{name}: not_applicable_policy must be keep|filter"
            )
        if comparison["low_motion_policy"] not in ("keep", "filter"):
            raise ValueError(
                f"{stage_name}/{name}: low_motion_policy must be keep|filter"
            )
        for key in ("threshold", "gripper_threshold"):
            require(
                0.0 <= comparison[key] <= 1.0,
                f"{stage_name}/{name}: {key} must be in [0,1]",
            )


def _validate_runtime(stage_name, config, layouts) -> None:
    for comparison in config["comparisons"]:
        name = comparison["name"]
        state_signal = comparison["state_signal"]
        action_signal = comparison["action_signal"]
        state_layout = layouts[state_signal]
        action_layout = layouts[action_signal]
        state_dim = len(state_layout.final_names)
        action_dim = len(action_layout.final_names)
        dims = comparison["dims"]
        dim_map = comparison.get("dim_map")

        for dim in dims:
            if not 0 <= dim < state_dim:
                raise ValueError(
                    f"{stage_name}/{name}: dim {dim} out of range for state signal "
                    f"{state_signal!r} (final dim {state_dim})"
                )

        if dim_map:
            action_targets = set(dim_map.values())
        else:
            action_targets = set(dims)
        for dim in action_targets:
            if not 0 <= dim < action_dim:
                raise ValueError(
                    f"{stage_name}/{name}: action dim {dim} out of range for signal "
                    f"{action_signal!r} (final dim {action_dim})"
                )

        if comparison["action_semantics"] == "delta":
            state_orientation = {
                dim
                for group in state_layout.groups
                for dim in range(group["final_start"], group["final_start"] + 3)
            }
            if set(dims) & state_orientation:
                raise ValueError(
                    f"{stage_name}/{name}: delta action_semantics cannot reference "
                    "orientation output dims (state side)"
                )
            action_orientation = {
                dim
                for group in action_layout.groups
                for dim in range(group["final_start"], group["final_start"] + 3)
            }
            if action_targets & action_orientation:
                raise ValueError(
                    f"{stage_name}/{name}: delta action_semantics cannot reference "
                    "orientation output dims (action side)"
                )


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    xt, yt = x - x.mean(), y - y.mean()
    nx, ny = np.linalg.norm(xt), np.linalg.norm(yt)
    if nx <= _EPS_NORM or ny <= _EPS_NORM:
        return None
    # Clamp floating-point overshoot so lag ordering remains deterministic.
    return float(np.clip(np.dot(xt, yt) / (nx * ny), -1.0, 1.0))


class TrendAlignmentFilter(BaseFilter):
    unit = "episode"
    INTERPOLATION = "linear_nonfinite"

    def evaluate(self, episode) -> StageResult:
        result = self._evaluate(episode)
        for name, comparison in result.metrics.get("comparisons", {}).items():
            if comparison.get("raw_status") == "failed":
                continue
            for dim, item in comparison.get("dims", {}).items():
                if item.get("status") not in ("fail", "warn"):
                    continue
                reason = (
                    f"对比={name}，维度={item.get('dim_name', dim)}；原因={item.get('reason')}；"
                    f"DA={number(item.get('da'))}，阈值={number(item.get('threshold'))}，"
                    f"最佳lag={item.get('lag')}个数据帧，相关系数={number(item.get('corr'))}；"
                    f"维度结论={item['status']}，对比结论={comparison.get('effective_status')}；"
                    f"允许失败维度数={self.config['max_bad_dims']}。这是评估范围的整体统计，非逐帧异常。"
                )
                if item["status"] == "warn":
                    _LOGGER.warning(
                        "Trend alignment warning: episode=%s stage=%s "
                        "frame_offset=%s length=%s; %s",
                        episode.index,
                        self.stage_name,
                        episode.frame_offset,
                        episode.length,
                        reason,
                    )
                    continue
                result.events.append(
                    review_event(
                        episode,
                        self.stage_name,
                        "trend_alignment_review",
                        reason,
                        signal=name,
                        dim=int(dim),
                    )
                )
            if comparison.get("na_reason"):
                reason = (
                    f"对比={name}；无法有效评估：{comparison['na_reason']}；"
                    f"策略处理结果={comparison.get('effective_status')}；不是已确认的趋势异常。"
                )
                result.events.append(
                    review_event(
                        episode,
                        self.stage_name,
                        "trend_evaluation_unavailable",
                        reason,
                        signal=name,
                    )
                )
        return result

    def _evaluate(self, episode) -> StageResult:
        cfg = self.config
        filled: dict[str, np.ndarray] = {}
        interpolation: dict[str, dict] = {}

        def get_filled(signal_name: str) -> np.ndarray:
            if signal_name not in filled:
                values, audit = interpolate_stage_signal(episode.signals[signal_name])
                filled[signal_name] = values
                interpolation[signal_name] = audit
            return filled[signal_name]

        effective_statuses: list[str] = []
        metrics: dict = {
            "preprocessing": self.preprocessing_metrics(interpolation),
            "comparisons": {},
        }
        errors: list[str] = []
        for comp in cfg["comparisons"]:
            try:
                comp_metrics = self._evaluate_comparison(episode, comp, cfg, get_filled)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                comp_metrics = {
                    "dims": {},
                    "raw_status": "failed",
                    "effective_status": "failed",
                    "error": message,
                }
                errors.append(f"{comp['name']}: {message}")
            metrics["comparisons"][comp["name"]] = comp_metrics
            effective_statuses.append(comp_metrics["effective_status"])
        # Each comparison is isolated so later comparisons still produce
        # diagnostics.  Stage precedence remains FAILED > FILTER > PASS.
        if "failed" in effective_statuses:
            return StageResult(
                StageStatus.FAILED,
                None,
                metrics,
                error="; ".join(errors) or "comparison failed",
            )
        if "filter" in effective_statuses:
            return StageResult(StageStatus.FILTER, None, metrics)
        return StageResult(StageStatus.PASS, None, metrics)

    def _resolve_na(
        self, comp, reason, comp_metrics, policy_key="not_applicable_policy"
    ):
        comp_metrics["raw_status"] = "not_applicable"
        comp_metrics["na_reason"] = reason
        policy = comp[policy_key]
        comp_metrics["effective_status"] = "pass" if policy == "keep" else "filter"
        return comp_metrics

    def _evaluate_comparison(self, episode, comp, cfg, get_filled) -> dict:
        T = episode.length
        out: dict = {"dims": {}}
        if comp["action_semantics"] == "state_mirror":
            # Machine-readable diagnostic: lag violations are warnings for a
            # mirror-only comparison and must not be mistaken for evidence of
            # ordinary absolute action timing.
            out["mirror_only"] = True
        if T < int(cfg["min_length"]):
            return self._resolve_na(comp, "too_short", out)
        s_sig = get_filled(comp["state_signal"])
        a_sig = get_filled(comp["action_signal"])
        s_valid = episode.valid_dims[comp["state_signal"]]
        a_valid = episode.valid_dims[comp["action_signal"]]
        dim_map = comp["dim_map"] or {d: d for d in comp["dims"]}
        skip_set = set(comp["skip_dims"])
        analyzable, failed, warned = [], 0, 0
        for d in comp["dims"]:
            if d in skip_set:
                out["dims"][str(d)] = {"status": "skip", "reason": "configured_skip"}
                continue
            ad = dim_map[d]
            if not s_valid[d]:
                out["dims"][str(d)] = {
                    "status": "skip",
                    "reason": "invalid_dimension/state",
                }
                continue
            if not a_valid[ad]:
                out["dims"][str(d)] = {
                    "status": "skip",
                    "reason": "invalid_dimension/action",
                }
                continue
            analyzable.append((d, ad))
        if not analyzable:
            return self._resolve_na(comp, "no_analyzable_dims", out)
        mandatory = [d for d in comp["mandatory_dims"] if d not in skip_set]
        if mandatory and not any(d in dict(analyzable) for d in mandatory):
            return self._resolve_na(comp, "no_analyzable_mandatory_dims", out)

        for d, ad in analyzable:
            dim_result = self._evaluate_dim(
                s_col=s_sig[:, d],
                a_col=a_sig[:, ad],
                s_mask=episode.finite_mask[comp["state_signal"]][:, d],
                a_mask=episode.finite_mask[comp["action_signal"]][:, ad],
                comp=comp,
                cfg=cfg,
                is_gripper=d in comp["gripper_dims"],
            )
            dim_result["dim_name"] = episode.dim_names[comp["state_signal"]][d]
            out["dims"][str(d)] = dim_result
            optional = d in comp["optional_dims"]
            mirror = comp["action_semantics"] == "state_mirror"
            if dim_result["status"] == "fail":
                lag_fail = dim_result["reason"] == "state_leads"
                if (optional and dim_result["reason"] in ("state_leads", "low_da")) or (
                    mirror and lag_fail
                ):
                    dim_result["status"] = "warn"
                    warned += 1
                else:
                    failed += 1
        out["failed_dims"], out["warned_dims"] = failed, warned
        analyzed_dims = {
            dim
            for dim, _ in analyzable
            if out["dims"][str(dim)]["status"] in ("pass", "fail", "warn")
        }
        # A valid dimension is only a candidate.  Low motion, missing
        # correlation, or insufficient DA points are not evidence, and must not
        # allow a mandatory comparison to pass vacuously.
        if mandatory and not (set(mandatory) & analyzed_dims):
            # Motion range takes max(state, action), so low motion on every
            # mandatory dim means both sides agree the arm is static.  That is
            # consistency evidence, not missing evidence, and resolves through
            # the dedicated low-motion policy (single-arm tasks).
            if all(
                out["dims"][str(dim)].get("reason") == "low_motion" for dim in mandatory
            ):
                return self._resolve_na(
                    comp,
                    "mandatory_dims_low_motion",
                    out,
                    policy_key="low_motion_policy",
                )
            return self._resolve_na(comp, "no_analyzed_mandatory_dims", out)
        out["raw_status"] = "pass" if failed <= int(cfg["max_bad_dims"]) else "filter"
        out["effective_status"] = out["raw_status"]
        return out

    def _evaluate_dim(
        self, s_col, a_col, s_mask, a_mask, comp, cfg, is_gripper
    ) -> dict:
        T = len(s_col)
        semantics = comp["action_semantics"]
        # Evaluate-local values are interpolated, while the original finite
        # masks remain authoritative for motion, lag, and directional agreement.
        if semantics == "delta" and comp["delta_compare_mode"] == "integrate":
            s_arr, s_valid = s_col, s_mask
            a_arr = s_col[0] + np.cumsum(a_col)
            # An integrated action is valid only while its entire prefix is valid.
            a_valid = np.logical_and.accumulate(a_mask) & bool(s_mask[0])
            state_delta_mode = False
        elif semantics == "delta":
            s_arr = np.diff(s_col)
            s_valid = s_mask[:-1] & s_mask[1:]
            a_arr, a_valid = a_col[: T - 1], a_mask[: T - 1]
            state_delta_mode = True
        else:
            s_arr, s_valid, a_arr, a_valid = s_col, s_mask, a_col, a_mask
            state_delta_mode = False
        s_sm = rolling_mean(
            rolling_median(s_arr[:, None], int(cfg["median_window"])),
            int(cfg["mean_window"]),
        )[:, 0]
        a_sm = rolling_mean(
            rolling_median(a_arr[:, None], int(cfg["median_window"])),
            int(cfg["mean_window"]),
        )[:, 0]
        s_valid = s_valid & np.isfinite(s_sm)
        a_valid = a_valid & np.isfinite(a_sm)
        motion_range = max(
            np.ptp(s_sm[s_valid]) if s_valid.any() else 0.0,
            np.ptp(a_sm[a_valid]) if a_valid.any() else 0.0,
        )
        # Difference before masking to avoid treating points across a gap as adjacent.
        ds_t, ds_ok = np.diff(s_sm), s_valid[:-1] & s_valid[1:]
        da_t, da_ok = np.diff(a_sm), a_valid[:-1] & a_valid[1:]
        motion_diff_scale = max(
            robust_scale(ds_t[ds_ok]) if ds_ok.any() else 0.0,
            robust_scale(da_t[da_ok]) if da_ok.any() else 0.0,
        )
        if motion_range < float(cfg["min_motion_range"]) or motion_diff_scale < float(
            cfg["min_motion_diff_scale"]
        ):
            return {
                "status": "skip",
                "reason": "low_motion",
                "motion_range": motion_range,
                "motion_diff_scale": motion_diff_scale,
            }
        # Positive lag aligns state[lag:] with action[:-lag].
        max_lag = int(cfg["max_lag"])

        def _aligned(lag):
            """Align by lag and retain pairs whose original samples are valid."""
            if lag > 0:
                xs, vx = s_sm[lag:], s_valid[lag:]
                ys, vy = a_sm[: len(a_sm) - lag], a_valid[: len(a_sm) - lag]
            elif lag < 0:
                xs, vx = s_sm[: len(s_sm) + lag], s_valid[: len(s_sm) + lag]
                ys, vy = a_sm[-lag:], a_valid[-lag:]
            else:
                xs, vx, ys, vy = s_sm, s_valid, a_sm, a_valid
            n = min(len(xs), len(ys))
            return xs[:n], ys[:n], vx[:n] & vy[:n]

        corr_by_lag: dict[int, float] = {}
        for lag in range(-max_lag, max_lag + 1):
            xs, ys, pair_mask = _aligned(lag)
            if len(xs) < int(cfg["min_overlap"]):
                continue
            if pair_mask.sum() < 3:
                continue
            corr = _pearson(xs[pair_mask], ys[pair_mask])
            if corr is not None:
                corr_by_lag[lag] = corr
        if not corr_by_lag:
            return {"status": "skip", "reason": "no_valid_correlation"}
        best_lag = min(
            corr_by_lag, key=lambda L: (-corr_by_lag[L], abs(L), -np.sign(L))
        )
        best_corr = corr_by_lag[best_lag]
        tolerance = float(cfg["lag_corr_tolerance"])
        if best_lag < 0 and tolerance > 0:
            candidates = [
                L
                for L in corr_by_lag
                if L >= 0 and corr_by_lag[L] >= best_corr - tolerance
            ]
            if candidates:
                best_lag = min(candidates, key=lambda L: (abs(L), -corr_by_lag[L]))
                best_corr = corr_by_lag[best_lag]
        # Directional agreement uses aligned differences, except in state-delta mode.
        xs, ys, pair_mask = _aligned(best_lag)
        if state_delta_mode:
            dxs, dys, dmask = xs, ys, pair_mask
        else:
            dxs, dys = np.diff(xs), np.diff(ys)
            dmask = pair_mask[:-1] & pair_mask[1:]
        if not dmask.any():
            return {
                "status": "skip",
                "reason": "insufficient_da_points",
                "lag": int(best_lag),
                "corr": best_corr,
            }
        eps_s = max(1e-8, robust_scale(dxs[dmask]) * float(cfg["eps_frac"]))
        eps_a = max(1e-8, robust_scale(dys[dmask]) * float(cfg["eps_frac"]))
        active = (
            ((np.abs(dxs) > eps_s) | (np.abs(dys) > eps_a))
            & dmask
            & np.isfinite(dxs)
            & np.isfinite(dys)
        )
        if int(active.sum()) < int(cfg["min_da_points"]):
            return {
                "status": "skip",
                "reason": "insufficient_da_points",
                "lag": int(best_lag),
                "corr": best_corr,
            }
        da = float(np.mean(np.sign(dxs[active]) == np.sign(dys[active])))
        thr = float(comp["gripper_threshold"] if is_gripper else comp["threshold"])
        result = {
            "status": "pass",
            "reason": None,
            "lag": int(best_lag),
            "corr": best_corr,
            "corr_at_lag0": corr_by_lag.get(0),
            "da": da,
            "points": int(active.sum()),
            "threshold": thr,
            "motion_range": motion_range,
            "motion_diff_scale": motion_diff_scale,
        }
        if best_lag < -int(cfg["allow_negative_lag"]):
            result.update(status="fail", reason="state_leads")
        elif da < thr:
            result.update(status="fail", reason="low_da")
        return result


FILTER_DEFINITION = FilterDefinition(
    filter_class=TrendAlignmentFilter,
    schema=TrendSchema,
    resolve_config=_resolve_config,
    validate_config=_validate_config,
    validate_runtime=_validate_runtime,
)
