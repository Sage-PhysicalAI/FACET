"""Report file/episode delivery separately from computation in local state."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from dap.execution.plan import output_store
from dap.outputs.coverage import episode_tasks
from dap.outputs.delivery import delivery_state
from dap.outputs.publication import accepted


def completed_native_units(plan: dict[str, Any]) -> set[str]:
    """Return units proven published by their delivery records."""
    return delivery_state(plan)


def plan_progress(plan: dict[str, Any], *, episode_output: Path | None = None,
                  published: set[str] | None = None,
                  computed: set[str] | None = None) -> dict[str, Any]:
    """Separate local inference, independent video delivery and episode coverage."""
    state = output_store(plan['config'])
    if published is None and episode_output is None:
        try:
            snapshot = state.read_json(f"_progress/{plan['plan_id']}.json")
        except FileNotFoundError:
            pass
        else:
            return snapshot
    if published is None:
        published = delivery_state(plan)
    if computed is None:
        computed = set(published)
        for task in plan['tasks']:
            if task['unit_id'] not in published and accepted(state, task['unit_id'], task['signature']) is not None:
                computed.add(task['unit_id'])
    episodes = episode_tasks(plan)
    if episode_output is not None:
        episode_output.parent.mkdir(parents=True, exist_ok=True)
        with episode_output.open('x', encoding='utf-8') as stream:
            for (node_id, dataset, index), tasks in sorted(episodes.items()):
                record = {'node_id': node_id, 'dataset_key': dataset, 'episode_index': index,
                          'source_dataset': tasks[0]['dataset_uri'],
                          'cameras': sorted({camera for task in tasks for camera in
                                             (task['cameras'] if task['camera'] is None else [task['camera']])}),
                          'status': 'complete' if all(task['unit_id'] in published for task in tasks) else 'pending'}
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    finished = sum(all(task['unit_id'] in published for task in tasks) for tasks in episodes.values())
    videos = [task for task in plan['tasks'] if task.get('kind') == 'video_file']
    video_progress = ({'total_videos': len(videos),
                       'completed_videos': sum(task['unit_id'] in published for task in videos),
                       'pending_videos': sum(task['unit_id'] not in published for task in videos)} if videos else {})
    return {**video_progress, 'total': len(plan['tasks']), 'accepted': len(computed), 'published': len(published),
            'pending_inference': len(plan['tasks']) - len(computed),
            'pending_publication': len(computed - published), 'total_episodes': len(episodes),
            'completed_episodes': finished, 'pending_episodes': len(episodes) - finished}


def record_progress(plan: dict[str, Any], computed: set[str], published: set[str]) -> dict[str, Any]:
    """Atomically persist cheap operational counters with an explicit timestamp."""
    progress = plan_progress(plan, published=published, computed=computed | published)
    progress.update(updated_at=time.time(), progress_source='delivery-checkpoints')
    output_store(plan['config']).write_json(f"_progress/{plan['plan_id']}.json", progress)
    return progress
