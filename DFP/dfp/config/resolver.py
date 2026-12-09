"""Orchestration for loading and resolving pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..filters.registry import FILTERS, register_builtins
from ..lerobot.signal_config import build_signal_specs, serialize_signal_spec
from ..lerobot.signals import SignalSpec
from ..security import redact_tree, reject_credential_keys
from .models import (
    DatasetSchema,
    ResolvedGroup,
    ResolvedRunConfig,
    ResolvedStage,
    RunSchema,
)
from .source import (
    config_container,
    dotlist_config,
    load_yaml,
    split_dotlist,
    strict_merge,
    validate_layer,
)
from .validation import (
    index_pipeline_groups,
    validate_run_invocation,
    validate_static_config,
)


@dataclass
class _RunSources:
    path: Path
    raw: dict[str, Any]
    resolved: dict[str, Any]
    dataset_dotlist: list[str]
    stage_dotlists: dict[str, list[str]]


@dataclass
class _DatasetSources:
    path: Path
    raw: dict[str, Any]
    resolved: dict[str, Any]
    signals: dict[str, SignalSpec]


@dataclass
class _ResolvedStages:
    groups: list[ResolvedGroup]
    raw_sources: dict[str, Any]
    paths: dict[str, str]


def _load_run_sources(run_yaml_path: str, dotlist: list[str] | None) -> _RunSources:
    run_path = Path(run_yaml_path).resolve()
    raw_run = load_yaml(run_path)
    reject_credential_keys(raw_run)
    validate_layer(raw_run, RunSchema, "run")

    raw_dotlist = config_container(dotlist_config(dotlist or []))
    reject_credential_keys(raw_dotlist, "dotlist")

    raw_pipeline = raw_run.get("pipeline")
    if not isinstance(raw_pipeline, list):
        raise TypeError("pipeline must be list")
    _, stage_names = index_pipeline_groups(raw_pipeline)

    dataset_items, stage_items, run_items = split_dotlist(dotlist, stage_names)
    run_dot_config = dotlist_config(run_items)
    validate_layer(config_container(run_dot_config), RunSchema, "dotlist.run")
    source = strict_merge(RunSchema, raw_run, run_dot_config)
    reject_credential_keys(source)
    return _RunSources(
        path=run_path,
        raw=raw_run,
        resolved=source,
        dataset_dotlist=dataset_items,
        stage_dotlists=stage_items,
    )


def _load_dataset_sources(run: _RunSources) -> _DatasetSources:
    dataset_path = (run.path.parent / run.resolved["dataset"]).resolve()
    raw_dataset = load_yaml(dataset_path)
    reject_credential_keys(raw_dataset)
    validate_layer(raw_dataset, DatasetSchema, "dataset")

    dataset_dot_config = dotlist_config(run.dataset_dotlist)
    validate_layer(
        config_container(dataset_dot_config), DatasetSchema, "dotlist.dataset"
    )
    dataset = strict_merge(DatasetSchema, raw_dataset, dataset_dot_config)
    reject_credential_keys(dataset)
    return _DatasetSources(
        path=dataset_path,
        raw=raw_dataset,
        resolved=dataset,
        signals=build_signal_specs(dataset["signals"]),
    )


def _resolve_one_stage(
    stage_name: str,
    declaration: dict[str, Any],
    run: _RunSources,
    dataset: _DatasetSources,
    filter_overrides: dict[str, Any],
    raw_filter_sources: dict[str, Any],
    filter_paths: dict[str, str],
) -> ResolvedStage:
    stage_type = declaration["type"]
    try:
        definition = FILTERS.get(stage_type)
    except KeyError as error:
        raise ValueError(f"{stage_name}: unknown filter type {stage_type!r}") from error

    filter_path = (run.path.parent / declaration["config"]).resolve()
    raw_filter = load_yaml(filter_path)
    raw_filter_sources[stage_name] = raw_filter
    filter_paths[stage_name] = str(filter_path)
    reject_credential_keys(raw_filter)
    validate_layer(raw_filter, definition.schema, f"filter.{stage_name}")
    if raw_filter.get("type", stage_type) != stage_type:
        raise ValueError(
            f"{stage_name}: stage type {stage_type!r} != filter yaml type "
            f"{raw_filter.get('type')!r}"
        )

    dataset_override = filter_overrides.get(stage_name) or {}
    run_override = declaration["overrides"]
    stage_dot_config = dotlist_config(run.stage_dotlists[stage_name])
    validate_layer(
        dataset_override,
        definition.schema,
        f"dataset.filter_overrides.{stage_name}",
    )
    validate_layer(
        run_override,
        definition.schema,
        f"run.pipeline.{stage_name}.overrides",
    )
    validate_layer(
        config_container(stage_dot_config),
        definition.schema,
        f"dotlist.pipeline.{stage_name}",
    )
    config = strict_merge(
        definition.schema,
        raw_filter,
        dataset_override,
        run_override,
        stage_dot_config,
    )
    reject_credential_keys(config)
    if config["type"] != stage_type:
        raise ValueError(
            f"{stage_name}: resolved filter type {config['type']!r} != declared "
            f"type {stage_type!r}"
        )
    config = definition.resolve_config(config, filter_path)
    config = definition.bind_dataset(config, dataset.resolved)
    reject_credential_keys(config)
    definition.validate_config(stage_name, config, dataset.signals)
    return ResolvedStage(stage_name, stage_type, config)


def _resolve_stages(run: _RunSources, dataset: _DatasetSources) -> _ResolvedStages:
    register_builtins()
    raw_filter_sources: dict[str, Any] = {}
    filter_paths: dict[str, str] = {}
    indexed, stage_names = index_pipeline_groups(run.resolved["pipeline"])
    filter_overrides = dataset.resolved["filter_overrides"]
    unknown_overrides = set(filter_overrides) - set(stage_names)
    if unknown_overrides:
        raise ValueError(
            f"filter_overrides keys not in pipeline stages: "
            f"{sorted(unknown_overrides)}"
        )

    groups: list[ResolvedGroup] = []
    for group_name, declarations in indexed:
        resolved_in_group: dict[str, ResolvedStage] = {}
        for stage_name in sorted(declarations):
            declaration = declarations[stage_name]
            stage = _resolve_one_stage(
                stage_name,
                declaration,
                run,
                dataset,
                filter_overrides,
                raw_filter_sources,
                filter_paths,
            )
            resolved_in_group[stage_name] = stage
        groups.append(ResolvedGroup(group_name, resolved_in_group))
    return _ResolvedStages(groups, raw_filter_sources, filter_paths)


def _build_snapshots(
    run: _RunSources,
    dataset: _DatasetSources,
    stages: _ResolvedStages,
    dotlist: list[str] | None,
    partition: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_snapshot = redact_tree(
        {
            "paths": {
                "run": str(run.path),
                "dataset": str(dataset.path),
                "filters": stages.paths,
            },
            "run": run.raw,
            "dataset": dataset.raw,
            "filters": stages.raw_sources,
            "dotlist": list(dotlist or []),
        }
    )
    resolved_snapshot = redact_tree(
        {
            "dataset": {
                "name": dataset.resolved["name"],
                "root_uri": dataset.resolved["root_uri"],
                "review_video_key": dataset.resolved["review_video_key"],
                "duplicate_episode_policy": dataset.resolved[
                    "duplicate_episode_policy"
                ],
                "signals": {
                    name: serialize_signal_spec(spec)
                    for name, spec in dataset.signals.items()
                },
            },
            "partition": partition,
            "groups": [
                {
                    "group": group.name,
                    "stages": {
                        name: stage.config for name, stage in group.stages.items()
                    },
                }
                for group in stages.groups
            ],
            "min_slice_frames": run.resolved["min_slice_frames"],
        }
    )
    return source_snapshot, resolved_snapshot


def resolve_config(
    run_yaml_path: str, dotlist: list[str] | None = None
) -> ResolvedRunConfig:
    run = _load_run_sources(run_yaml_path, dotlist)
    dataset = _load_dataset_sources(run)
    validate_static_config(run.resolved, dataset.resolved, dataset.signals)
    stages = _resolve_stages(run, dataset)

    partition = {
        "num_shards": run.resolved["partition"]["num_shards"],
    }
    execution = {
        "output_root": run.resolved["output_root"],
        "executor_kind": run.resolved["executor"]["kind"],
        "workers": run.resolved["executor"]["workers"],
        "shard_index": None,
    }
    source_snapshot, resolved_snapshot = _build_snapshots(
        run, dataset, stages, dotlist, partition
    )
    return ResolvedRunConfig(
        dataset={
            "name": dataset.resolved["name"],
            "root_uri": dataset.resolved["root_uri"],
            "review_video_key": dataset.resolved["review_video_key"],
            "duplicate_episode_policy": dataset.resolved["duplicate_episode_policy"],
            "signals": dataset.signals,
        },
        partition=partition,
        execution=execution,
        groups=stages.groups,
        min_slice_frames=run.resolved["min_slice_frames"],
        source_snapshot=source_snapshot,
        resolved_snapshot=resolved_snapshot,
    )


def load_run_config(
    run_yaml_path: str,
    dotlist: list[str] | None = None,
    shard_index: int | None = None,
    executor_kind: str | None = None,
    workers: int | None = None,
) -> ResolvedRunConfig:
    cfg = resolve_config(run_yaml_path, dotlist=dotlist)
    validate_run_invocation(
        cfg, shard_index, executor_kind=executor_kind, workers=workers
    )
    return cfg
