"""Namespaces and file coverage of native business outputs."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from dap.contracts import ObjectRef
from dap.execution.plan import result_store
from dap.outputs.paths import native_output_key
from dap.registry import definition


def output_namespaces(task: dict[str, Any]) -> list[str]:
    """Return the mandatory native result namespaces for one annotation task."""
    return definition(task['node']).output_namespaces(task['params'])


def task_outputs(task: dict[str, Any]) -> list[str]:
    """List final payload paths without consulting execution receipts."""
    episode = task['episodes'][0]
    node, camera = task['node'], task['camera']
    spec = definition(node)
    if spec.shared_leaf:
        return [f"{node}/{task['dataset_key']}/{spec.leaf_path}"]
    if spec.work_kind == "video_file":
        feature = spec.feature_key(camera)
        if task.get('kind') == 'video_file':
            return [f"{node}/{task['dataset_key']}/{task['video_path'].replace(camera, feature, 1)}"]
        return [f"{node}/{task['dataset_key']}/{span['path'].replace(camera, feature, 1)}"
                for span in episode['videos'][camera]]
    return [f"{namespace}/{task['dataset_key']}/{span['path']}"
            for namespace in output_namespaces(task) for span in episode['data_spans']]


def list_outputs(plan: dict[str, Any]) -> dict[str, ObjectRef]:
    """Batch-list only routed business namespaces, including public metadata."""
    mapping = plan['config']['output'].get('prefix_mapping', {})
    prefixes = set()
    for task in plan['tasks']:
        for namespace in output_namespaces(task):
            family = f"{namespace}/{task['dataset_key'].split('/')[0]}"
            prefixes.add(native_output_key(family, mapping))
        # Exact/deeper routes are not descendants of their ordinary family.
        for logical in task_outputs(task):
            for source, target in mapping.items():
                if logical == source or logical.startswith(source + '/'):
                    prefixes.add(target if logical != source else target.rsplit('/', 1)[0])
    store = result_store(plan['config'])
    return {ref.key: ref for prefix in sorted(prefixes) for ref in store.list_references(prefix)}


def episode_tasks(plan: dict[str, Any]) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    """Group selected tasks by node, dataset and episode, keeping cameras together."""
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for task in plan['tasks']:
        for episode in task['episodes']:
            groups[task['node_id'], task['dataset_key'], episode['episode_index']].append(task)
    return dict(groups)
