"""Publication dependencies for independently scheduled episode cameras."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from dap.registry import NodeDefinition, declared


def publication_groups(tasks: list[dict[str, Any]]) -> list[list[str]]:
    """Publish video tasks independently; join shared Parquet dependencies.

    Non-video cameras of an episode stay in the same publication group. Sharing a
    source data shard or a video can connect several episodes; inference remains
    independent, while CPU assembly waits for every selected group member.
    Nodes publishing a shared leaf join all selected episodes of a dataset.
    """
    leaf_groups: dict[str, list[str]] = defaultdict(list)
    leaf_units = set()
    for task in tasks:
        if (declared(task.get('node')) or NodeDefinition).shared_leaf:
            leaf_groups[task['dataset_key']].append(task['unit_id'])
            leaf_units.add(task['unit_id'])
    tasks = [task for task in tasks if task['unit_id'] not in leaf_units]
    independent = {task['unit_id'] for task in tasks if task.get('kind') == 'video_file'}
    video_groups = [[task['unit_id']] for task in tasks if task['unit_id'] in independent]
    tasks = [task for task in tasks if task['unit_id'] not in independent]
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        """Find the representative of one publication dependency."""
        parents.setdefault(key, key)
        representative = key
        while parents[representative] != representative:
            representative = parents[representative]
        while parents[key] != key:
            parent = parents[key]
            parents[key] = representative
            key = parent
        return representative

    for task in tasks:
        episode = task['episodes'][0]
        anchor = root(f"episode:{episode['episode_index']}")
        paths = [span['path'] for span in episode['data_spans']]
        cameras = task.get('cameras', [task['camera']]) if task['camera'] is None else [task['camera']]
        paths.extend(span['path'] for camera in cameras for span in episode['videos'][camera])
        for path in paths:
            parents[root(path)] = anchor
    groups: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        groups[root(f"episode:{task['episodes'][0]['episode_index']}")].append(task['unit_id'])
    return list(leaf_groups.values()) + video_groups + list(groups.values())


def ready_receipts(catalog: dict[str, Any], receipts: list[dict[str, Any]],
                   completed: set[str] | None = None) -> list[dict[str, Any]]:
    """Select complete publication groups without inferring completion from cache."""
    available = {receipt['unit_id'] for receipt in receipts} | (completed or set())
    ready = {unit for group in catalog['publication_groups'] if set(group) <= available for unit in group}
    return [receipt for receipt in receipts if receipt['unit_id'] in ready]
