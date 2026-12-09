"""S3: frame-level envelope check using pinned, device-grouped quantile statistics."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
from ..storage import is_s3_uri
from ..storage.artifacts import read_artifact
from ..lerobot.signal_config import serialize_signal_spec
from ..utils.segments import flags_to_keep_segments
from .events import review_event, number
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)


@dataclass
class ExtremeValueSchema:
    type: str = "ExtremeValueFilter"
    statistics_uri: str = ""
    statistics_sha256: str = ""
    alpha: float = 0.1
    filter_nonfinite: bool = True
    not_applicable_policy: str = "filter"


def _resolve(config, source_path):
    uri = config["statistics_uri"]
    if not uri or not re.fullmatch("[0-9a-f]{64}", config["statistics_sha256"]):
        raise ValueError("statistics_uri and pinned statistics_sha256 are required")
    if not is_s3_uri(uri):
        uri = str((source_path.parent / uri).resolve())
    config["statistics_uri"] = uri
    artifact = read_artifact(uri, config["statistics_sha256"])
    if artifact.get("format_version") != 2 or artifact.get("method") != "linear":
        raise ValueError("unsupported quantile artifact")
    config["artifact"] = artifact
    return config


def _bind(config, dataset):
    from ..statistics.grouping import select_group

    artifact = config.pop("artifact")
    group = select_group(dataset["root_uri"], artifact["grouping"])
    expected = (
        {"default"}
        if artifact["grouping"]["mode"] == "single"
        else set(artifact["grouping"]["devices"])
    )
    if set(artifact["groups"]) != expected:
        raise ValueError("statistics groups do not match grouping definition")
    config["statistics"] = artifact["groups"][group]["signals"]
    config["statistics_group"] = group
    config["statistics_dataset"] = artifact["dataset_name"]
    return config


def _validate(stage, cfg, signals):
    validate_not_applicable_policy(stage, cfg)
    if not np.isfinite(cfg["alpha"]) or cfg["alpha"] < 0:
        raise ValueError(f"{stage}: alpha must be finite and nonnegative")
    if not cfg["statistics"]:
        raise ValueError("empty statistics")
    for name, item in cfg["statistics"].items():
        if name not in signals or item["spec"] != serialize_signal_spec(signals[name]):
            raise ValueError(
                f"{stage}: statistics signal specification mismatch: {name}"
            )
        dims = item["dims"]
        if (
            not dims
            or len(set(dims)) != len(dims)
            or set(item["quantiles"]) != {str(d) for d in dims}
        ):
            raise ValueError("invalid statistics dimensions")
        for d in dims:
            if (
                type(d) is not int
                or not 0 <= d < len(item["names"])
                or item["roles"][d] == "gripper"
            ):
                raise ValueError("invalid or gripper statistics dimension")
            q = item["quantiles"][str(d)]
            if (
                not np.isfinite([q["q1"], q["q99"]]).all()
                or q["q1"] > q["q99"]
                or q["count"] < 1
            ):
                raise ValueError("invalid quantile bounds")


def _runtime(stage, cfg, layouts):
    for name, item in cfg["statistics"].items():
        if (
            layouts[name].final_names != item["names"]
            or layouts[name].final_roles != item["roles"]
        ):
            raise ValueError(f"{stage}: statistics layout mismatch: {name}")


class ExtremeValueFilter(BaseFilter):
    unit = "frame"

    def evaluate(self, episode):
        flags = np.zeros(episode.length, bool)
        metrics, events = {}, []
        analyzed = 0
        for name, item in self.config["statistics"].items():
            per_dim = {}
            for d in item["dims"]:
                q = item["quantiles"][str(d)]
                margin = self.config["alpha"] * (q["q99"] - q["q1"])
                lower, upper = q["q1"] - margin, q["q99"] + margin
                if not np.isfinite([lower, upper]).all():
                    raise ValueError("extreme-value boundary overflow")
                x = episode.signals[name][:, d]
                finite = episode.finite_mask[name][:, d]
                if not episode.valid_dims[name][d]:
                    if self.config["filter_nonfinite"]:
                        hit = np.ones(episode.length, bool)
                    else:
                        per_dim[str(d)] = {"skipped": "invalid_dimension"}
                        continue
                else:
                    hit = finite & ((x < lower) | (x > upper))
                    if self.config["filter_nonfinite"]:
                        hit |= ~finite
                analyzed += 1
                flags |= hit
                per_dim[str(d)] = {
                    "lower": lower,
                    "upper": upper,
                    "flagged": int(hit.sum()),
                }
                # One event per bad run avoids millions of redundant events.
                from ..utils.segments import true_runs

                for start, end in true_runs(hit):
                    segment = x[start:end]
                    finite_segment = finite[start:end]
                    base = (
                        f"{name}[{d}]；alpha={number(self.config['alpha'])}，"
                        f"q1={number(q['q1'])}，q99={number(q['q99'])}，"
                        f"允许范围=[{number(lower)}, {number(upper)}]；"
                    )
                    absolute_start = episode.frame_offset + start
                    if not episode.valid_dims[name][d]:
                        reason = (
                            base
                            + "维度无效，按 filter_nonfinite 策略标记整段；非已确认的逐帧超限。"
                        )
                    else:
                        parts = [f"起始帧{absolute_start}的值={number(x[start])}"]
                        if (~finite_segment).any():
                            invalid = start + int(np.flatnonzero(~finite_segment)[0])
                            parts.append(
                                f"含{int((~finite_segment).sum())}个非有限值，首个在帧{episode.frame_offset + invalid}，值={number(x[invalid])}"
                            )
                        valid_positions = np.flatnonzero(finite_segment)
                        if len(valid_positions):
                            values = segment[valid_positions]
                            exceed = np.maximum(lower - values, values - upper)
                            pos = int(np.argmax(exceed))
                            worst = start + int(valid_positions[pos])
                            parts.append(
                                f"最大超限帧{episode.frame_offset + worst}，值={number(x[worst])}，超限幅度={number(exceed[pos])}"
                            )
                        reason = base + "；".join(parts)
                    events.append(
                        review_event(
                            episode,
                            self.stage_name,
                            "extreme_value_interval",
                            reason,
                            start=start,
                            length=end - start,
                            signal=name,
                            dim=d,
                        )
                    )
            metrics[name] = per_dim
        if not analyzed:
            return StageResult.na("no_valid_dimensions", episode.length)
        segments = flags_to_keep_segments(flags)
        return StageResult(
            StageStatus.PASS if segments else StageStatus.FILTER,
            segments,
            {
                "signals": metrics,
                "flagged_frames": int(flags.sum()),
                "statistics_sha256": self.config["statistics_sha256"],
                "statistics_group": self.config["statistics_group"],
                "statistics_dataset": self.config["statistics_dataset"],
            },
            events=events,
        )


FILTER_DEFINITION = FilterDefinition(
    ExtremeValueFilter,
    ExtremeValueSchema,
    resolve_config=_resolve,
    validate_config=_validate,
    validate_runtime=_runtime,
    bind_dataset=_bind,
)
