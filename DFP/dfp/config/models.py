"""Resolved configuration models and strict source schemas."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from ..lerobot.signals import SignalSpecSchema
from ..security import redact_tree


@dataclass
class PartitionSchema:
    num_shards: int = MISSING


@dataclass
class ExecutorSchema:
    kind: str = MISSING
    workers: int = MISSING


@dataclass
class StageDeclarationSchema:
    type: str = MISSING
    config: str = MISSING
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupSchema:
    group: str = MISSING
    stages: dict[str, StageDeclarationSchema] = field(default_factory=dict)


@dataclass
class RunSchema:
    dataset: str = MISSING
    output_root: str = MISSING
    partition: PartitionSchema = field(default_factory=PartitionSchema)
    executor: ExecutorSchema = field(default_factory=ExecutorSchema)
    pipeline: list[GroupSchema] = field(default_factory=list)
    min_slice_frames: int = 1


@dataclass
class DatasetSchema:
    name: str = MISSING
    root_uri: str = MISSING
    duplicate_episode_policy: str = "error"
    signals: dict[str, SignalSpecSchema] = field(default_factory=dict)
    review_video_key: str | None = None
    filter_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolvedStage:
    name: str
    type: str
    config: dict[str, Any]


@dataclass
class ResolvedGroup:
    name: str
    stages: dict[str, ResolvedStage]


@dataclass
class ResolvedRunConfig:
    dataset: dict[str, Any]
    partition: dict[str, Any]
    execution: dict[str, Any]
    groups: list[ResolvedGroup]
    min_slice_frames: int
    source_snapshot: dict[str, Any]
    resolved_snapshot: dict[str, Any]

    def __post_init__(self) -> None:
        json.dumps(
            self.snapshots(), sort_keys=True, ensure_ascii=False, allow_nan=False
        )

    def iter_stages(self) -> Iterator[ResolvedStage]:
        for group in self.groups:
            yield from group.stages.values()

    def snapshots(self) -> dict[str, Any]:
        return {
            "source": self.source_snapshot,
            "resolved": self.resolved_snapshot,
            "execution": redact_tree(self.execution),
        }
