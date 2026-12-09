"""Cached video features turned into auditable frame intervals."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .events import review_event, number
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)
from ..utils.segments import true_runs, flags_to_keep_segments


@dataclass
class VideoQualitySchema:
    type: str = "VideoQualityFilter"
    not_applicable_policy: str = "filter"
    video_keys: list[str] = field(default_factory=list)
    cache_dir: str = "/tmp/dfp-media-cache"
    cache_max_bytes: int = 20 * 1024**3
    feature_cache_max_bytes: int = 1024**3
    analysis_width: int = 160
    crop: list[int] = field(default_factory=list)
    time_tolerance_frames: float = 0.5
    black_mean: float = 5.0
    black_p99: float = 12.0
    static_pixel_delta: float = 0.5
    static_seconds: float = 5.0
    static_scope: str = "boundaries"
    motion_signals: list[str] = field(default_factory=list)
    motion_epsilon: float = 0.001
    gripper_protection_seconds: float = 0.5
    report_only: bool = True


def _validate(stage, cfg, signals):
    validate_not_applicable_policy(stage, cfg)
    if not cfg["video_keys"] or len(set(cfg["video_keys"])) != len(cfg["video_keys"]):
        raise ValueError("video_keys must be nonempty and unique")
    if (
        not cfg["cache_dir"]
        or cfg["cache_max_bytes"] < 1
        or cfg["feature_cache_max_bytes"] < 1
        or cfg["analysis_width"] < 4
    ):
        raise ValueError("invalid video cache or analysis size")
    if cfg["crop"] and (
        len(cfg["crop"]) != 4
        or min(cfg["crop"]) < 0
        or cfg["crop"][0] >= cfg["crop"][2]
        or cfg["crop"][1] >= cfg["crop"][3]
    ):
        raise ValueError("crop must be [x0,y0,x1,y1]")
    if cfg["static_scope"] not in ("boundaries", "all", "off"):
        raise ValueError("static_scope must be boundaries|all|off")
    for key in (
        "time_tolerance_frames",
        "black_mean",
        "black_p99",
        "static_pixel_delta",
        "static_seconds",
        "motion_epsilon",
        "gripper_protection_seconds",
    ):
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if cfg["static_seconds"] <= 0 or cfg["time_tolerance_frames"] <= 0:
        raise ValueError("static_seconds and time_tolerance_frames must be positive")
    if any(n not in signals for n in cfg["motion_signals"]):
        raise ValueError("unknown motion signal")


class VideoQualityFilter(BaseFilter):
    unit = "frame"
    REQUIRES_MEDIA = True

    def evaluate(self, episode):
        cfg, T = self.config, episode.length
        bad = np.zeros(T, bool)
        static_ok = np.ones(T, bool)
        protected = np.zeros(T, bool)
        # Unknown proprioception is not evidence that the robot is stationary.
        for name in cfg["motion_signals"]:
            x, finite = episode.signals[name], episode.finite_mask[name]
            valid = episode.valid_dims[name]
            if not valid.any():
                static_ok[:] = False
                continue
            transitions = (finite[:-1, valid] & finite[1:, valid]).all(axis=1)
            transitions &= (
                np.abs(np.diff(x[:, valid], axis=0)) <= cfg["motion_epsilon"]
            ).all(axis=1)
            static_ok[1:] &= transitions
            for d, role in enumerate(episode.roles[name]):
                if role == "gripper":
                    changed = (
                        np.flatnonzero(
                            (np.abs(np.diff(x[:, d])) > cfg["motion_epsilon"])
                            & finite[:-1, d]
                            & finite[1:, d]
                        )
                        + 1
                    )
                    radius = int(
                        np.ceil(cfg["gripper_protection_seconds"] * episode.fps)
                    )
                    for i in changed:
                        protected[max(0, i - radius) : min(T, i + radius + 1)] = True
        metrics, events = {}, []
        for key in cfg["video_keys"]:
            f = self.media.quality_features(episode, key, cfg)
            match = f["match"]
            missing = match < 0
            black = np.zeros(T, bool)
            still = np.zeros(T, bool)
            good = ~missing
            black[good] = (f["mean"][match[good]] <= cfg["black_mean"]) & (
                f["high"][match[good]] <= cfg["black_p99"]
            )
            still[good] = f["delta"][match[good]] <= cfg["static_pixel_delta"]
            # Include ALL decoded transitions between sampled data rows, so a
            # lower state FPS cannot hide intervening visual motion.
            if T > 1 and len(f["delta"]):
                prefix = np.cumsum(f["delta"] > cfg["static_pixel_delta"])
                adjacent = good[1:] & good[:-1] & (match[1:] >= match[:-1])
                left = np.maximum(match[:-1], 0)
                right = np.maximum(match[1:], 0)
                still[1:] = adjacent & (prefix[right] == prefix[left])
            still &= good & ~black & static_ok & ~protected
            # First frame has no within-slice predecessor. Anchor to frame 1
            # only when it confirms a static transition and frame 0 is valid.
            if T > 1:
                still[0] = still[1] and good[0] and not black[0] and not protected[0]
            static = np.zeros(T, bool)
            for start, end in true_runs(still):
                duration = (
                    (episode.row_times[end - 1] - episode.row_times[start])
                    if episode.row_times is not None
                    else (end - start - 1) / episode.fps
                )
                if duration >= cfg["static_seconds"] and cfg["static_scope"] != "off":
                    if cfg["static_scope"] == "all" or start == 0 or end == T:
                        static[start:end] = True
            intervals = {
                "missing_or_undecodable": true_runs(missing),
                "black": true_runs(black),
                "static_candidate": true_runs(static),
            }
            for reason, ranges in intervals.items():
                for start, end in ranges:
                    if reason == "black":
                        first = match[start]
                        detail = (
                            f"黑帧候选：起始帧亮度均值={number(f['mean'][first])} <= {number(cfg['black_mean'])}，"
                            f"亮度P99={number(f['high'][first])} <= {number(cfg['black_p99'])}；两条件同时满足。"
                        )
                    elif reason == "static_candidate":
                        seconds = (
                            float(episode.row_times[end - 1] - episode.row_times[start])
                            if episode.row_times is not None
                            else (end - start - 1) / episode.fps
                        )
                        detail = (
                            f"静止候选：持续{number(seconds)}秒 >= {number(cfg['static_seconds'])}秒；"
                            f"像素变化阈值={number(cfg['static_pixel_delta'])}，"
                            f"运动信号阈值={number(cfg['motion_epsilon'])}，范围策略={cfg['static_scope']}；"
                            "已应用配置的运动信号约束及夹爪保护。"
                        )
                    else:
                        detail = (
                            f"未匹配到可用视频帧；时间匹配容差={number(cfg['time_tolerance_frames']/episode.fps)}秒；"
                            f"解码错误={f['decode_error'] or '未报告'}。不能据此判断为黑帧。"
                        )
                    detail += f" 相机={key}；仅报告={cfg['report_only']}。"
                    events.append(
                        review_event(
                            episode,
                            self.stage_name,
                            reason,
                            detail,
                            start=start,
                            length=end - start,
                            signal=key,
                            video_key=key,
                        )
                    )
            metrics[key] = {
                "intervals": intervals,
                "decode_error": f["decode_error"] or None,
                "missing_frames": int(missing.sum()),
            }
            bad |= missing | black | static
        segments = [[0, T]] if cfg["report_only"] else flags_to_keep_segments(bad)
        return StageResult(
            StageStatus.PASS if segments else StageStatus.FILTER,
            segments,
            {
                "videos": metrics,
                "report_only": cfg["report_only"],
                "flagged_frames": int(bad.sum()),
            },
            events=events,
        )


FILTER_DEFINITION = FilterDefinition(
    VideoQualityFilter, VideoQualitySchema, validate_config=_validate
)
