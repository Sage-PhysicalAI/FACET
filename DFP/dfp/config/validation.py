"""Semantic validation for resolved pipeline configuration."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from ..filters.registry import FILTERS
from ..lerobot.signal_config import validate_signal_features, validate_signal_specs
from ..lerobot.signals import SignalSpec
from ..storage import is_s3_uri
from ..utils.names import has_portable_dataset_component_chars
from ..utils.validation import (
    is_strict_int,
    is_strict_int_at_least,
    require_strict_int_at_least,
)
from .models import ResolvedRunConfig

PIPELINE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_pipeline_names(kind: str, names: Sequence[Any]) -> None:
    invalid = [
        name
        for name in names
        if type(name) is not str or not PIPELINE_NAME_RE.fullmatch(name)
    ]
    if invalid:
        raise ValueError(
            f"pipeline {kind} names must match [A-Za-z0-9_-]+: {invalid!r}"
        )


def _duplicates(names: Sequence[str]) -> list[str]:
    return sorted(name for name, count in Counter(names).items() if count > 1)


def index_pipeline_groups(
    pipeline: list[Mapping[str, Any]],
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    if not pipeline:
        raise ValueError("pipeline must contain at least one group")
    indexed: list[tuple[str, dict[str, Any]]] = []
    group_names: list[str] = []
    stage_names: list[str] = []
    for index, item in enumerate(pipeline):
        if not isinstance(item, Mapping):
            raise TypeError(
                f"pipeline[{index}] must be a mapping, " f"got {type(item).__name__}"
            )
        missing = [key for key in ("group", "stages") if key not in item]
        if missing:
            raise ValueError(f"pipeline[{index}] missing required keys: {missing}")
        group_name = item["group"]
        stages = item["stages"]
        if not isinstance(stages, Mapping):
            raise TypeError(
                f"pipeline[{index}].stages must be a mapping, "
                f"got {type(stages).__name__}"
            )
        if not stages:
            raise ValueError(f"pipeline group {group_name!r} stages must be non-empty")
        group_names.append(group_name)
        validate_pipeline_names("stage", list(stages))
        stage_names.extend(stages)
        indexed.append((group_name, dict(stages)))
    validate_pipeline_names("group", group_names)
    duplicate_groups = _duplicates(group_names)
    duplicate_stages = _duplicates(stage_names)
    if duplicate_groups:
        raise ValueError(f"duplicate pipeline group names: {duplicate_groups}")
    if duplicate_stages:
        raise ValueError(f"duplicate pipeline stage names: {duplicate_stages}")
    return indexed, stage_names


def validate_dataset_config(dataset: Mapping[str, Any]) -> None:
    review_key = dataset.get("review_video_key")
    if review_key is not None and (
        not isinstance(review_key, str) or not review_key.strip()
    ):
        raise ValueError("dataset.review_video_key must be a nonempty string or null")
    name = dataset["name"]
    if not has_portable_dataset_component_chars(name):
        raise ValueError(f"dataset.name illegal path component: {name!r}")

    root_uri = dataset["root_uri"]
    if not root_uri.strip():
        raise ValueError("dataset.root_uri must be non-empty")
    if is_s3_uri(root_uri):
        _validate_s3_uri(root_uri)

    duplicate_policy = dataset["duplicate_episode_policy"]
    if duplicate_policy not in ("error", "first", "last"):
        raise ValueError(
            "dataset.duplicate_episode_policy must be error|first|last, got "
            f"{duplicate_policy!r}"
        )


def _validate_s3_uri(uri: str) -> None:
    from ..storage.s3 import parse_storage_uri

    try:
        parse_storage_uri(uri)
    except ValueError as error:
        raise ValueError(
            "dataset.root_uri S3 URI must be [section:]s3://bucket/canonical-prefix "
            "without query, fragment, or userinfo"
        ) from error


def validate_output_root(output_root: str) -> None:
    if not output_root.strip():
        raise ValueError("output_root must be non-empty")


def validate_executor_config(executor: Mapping[str, Any]) -> None:
    kind = executor["kind"]
    if kind not in ("serial", "pool"):
        raise ValueError(f"executor.kind must be serial|pool, got {kind!r}")
    require_strict_int_at_least(executor["workers"], "executor.workers", 1)


def validate_partition_config(partition: Mapping[str, Any]) -> None:
    require_strict_int_at_least(partition["num_shards"], "partition.num_shards", 1)


def validate_static_config(
    source: Mapping[str, Any],
    dataset: Mapping[str, Any],
    signals: Mapping[str, SignalSpec],
) -> None:
    validate_dataset_config(dataset)
    validate_signal_specs(signals)
    validate_output_root(source["output_root"])
    validate_executor_config(source["executor"])
    validate_partition_config(source["partition"])
    require_strict_int_at_least(
        source["min_slice_frames"],
        "min_slice_frames",
        1,
    )


def validate_run_invocation(
    cfg: ResolvedRunConfig,
    shard_index: int | None,
    executor_kind: str | None = None,
    workers: int | None = None,
) -> None:
    num_shards = cfg.partition["num_shards"]
    if shard_index is None:
        if num_shards > 1:
            raise ValueError(
                f"shard_index is required when num_shards > 1 "
                f"(num_shards={num_shards})"
            )
    elif not is_strict_int(shard_index):
        raise ValueError(f"shard_index must be int, got {shard_index!r}")
    elif not 0 <= shard_index < num_shards:
        raise ValueError(
            f"shard_index {shard_index} out of range for num_shards={num_shards}"
        )
    cfg.execution["shard_index"] = shard_index

    if executor_kind is not None:
        if executor_kind not in ("serial", "pool"):
            raise ValueError(
                f"executor kind must be serial|pool, got {executor_kind!r}"
            )
        cfg.execution["executor_kind"] = executor_kind
    if workers is not None:
        if not is_strict_int_at_least(workers, 1):
            raise ValueError(f"workers must be int >= 1, got {workers!r}")
        cfg.execution["workers"] = workers


def validate_runtime_config(
    cfg: ResolvedRunConfig, meta: Any, layouts: dict[str, Any]
) -> None:
    """Validate dataset-dependent signal facts, then dispatch filter hooks."""

    validate_signal_features(cfg.dataset["signals"], meta.features)
    for stage in cfg.iter_stages():
        definition = FILTERS.get(stage.type)
        definition.validate_runtime(stage.name, stage.config, layouts)
