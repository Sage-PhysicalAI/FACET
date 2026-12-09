"""Deterministic work-item partitioning."""

from __future__ import annotations


def partition_items(items, shard_index: int, num_shards: int):
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range [0, {num_shards})")
    ordered = sorted(items, key=lambda item: item.relpath)
    return [item for i, item in enumerate(ordered) if i % num_shards == shard_index]
