"""Episode overlap retains real media mappings, publication, and recovery."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from dap.execution.plan import build_plan, output_store
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.outputs.assembly import assemble_catalog
from dap.outputs.publication import accepted
from tests.dap.test_video_file_scheduling import VIDEO_NODES, video_config


@pytest.mark.parametrize('node', VIDEO_NODES)
@pytest.mark.parametrize('limit', [1, 2, 4])
def test_episode_overlap_publishes_same_frames_and_resumes(
    run_config: dict[str, Any], node: str, limit: int,
) -> None:
    """Production codecs and storage work with task-local model substitutes."""
    config = video_config(run_config, node)
    config['nodes'][0].update(video_task_granularity='episode', max_in_flight_per_worker=limit)
    plan = build_plan(config)
    assert len(plan['tasks']) == 2
    assert [task['episodes'][0]['episode_index'] for task in plan['tasks']] == [0, 1]
    assert all(task['kind'] == 'episode_camera' for task in plan['tasks'])
    fixtures = {'optical_flow': 'FlowFixture', 'depth': 'DepthFixture',
                'normal': 'NormalFixture', 'edge': 'EdgeFixture'}
    worker = Worker(config, config['nodes'][0])
    worker.resident = ResidentClient(config['environment']['runtimes']['cpu_fixture'],
        'tests.dap.fake_models:' + fixtures[node], plan['tasks'][0]['params'], 60,
        max_concurrency=limit)
    try:
        with ThreadPoolExecutor(max_workers=limit) as pool:
            receipts = list(pool.map(worker.execute, plan['tasks']))
        assert all(receipt['status'] == 'accepted' for receipt in receipts)
        # Publication retains mappings and releases accepted local payloads.
        assert assemble_catalog(config, plan['catalogs'][0])['published_units'] == 2
        store = output_store(config)
        for task, receipt in zip(plan['tasks'], receipts):
            assert accepted(store, task['unit_id'], task['signature']) is not None
            payloads = [artifact for artifact in receipt['artifacts']
                        if artifact['key'].endswith('.mp4')]
            assert payloads
            assert all(not store._path(artifact['key']).exists() for artifact in payloads)
        worker.resident.terminate()
        # Acceptance recovery must succeed without another live model process.
        for task in plan['tasks']:
            assert worker.execute(task)['unit_id'] == task['unit_id']
        from dap.media.video import probe

        public = Path(config['output']['root_uri'])
        videos = list(public.rglob('*.mp4'))
        assert videos
        assert all(probe(video)['frames'] == 6 for video in videos)
    finally:
        worker.close()
