"""Native episode completion requires formal coverage, never bare file presence."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import boto3
from botocore.stub import Stubber
import pytest

from dap.execution.plan import build_plan, result_store
from dap.execution.progress import completed_native_units
from dap.outputs.coverage import list_outputs, task_outputs
from dap.storage.objects import ObjectStore
from tests.dap.fake_models import FixtureWorker
from dap.outputs.assembly import assemble_catalog


def test_bare_video_without_mapping_never_completes_episode(run_config: dict[str, Any]) -> None:
    """A visible payload without validated episode mapping remains pending."""
    plan = build_plan(run_config)
    for task in plan['tasks']:
        result_store(run_config).write(task_outputs(task)[0], b'unverified file')
    assert completed_native_units(plan) == set()


@pytest.mark.parametrize('deep_route', [False, True])
def test_output_routing_preserves_episode_coverage(run_config: dict[str, Any], deep_route: bool) -> None:
    """Formal metadata and videos are audited under the actual routed output root."""
    source = 'optical_flow/task/schema=one' if deep_route else 'optical_flow/task'
    run_config['output']['prefix_mapping'] = {source: 'rerouted/flow'}
    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config['nodes'][0])
    try:
        for task in plan['tasks']:
            worker.execute(task)
        assemble_catalog(run_config, plan['catalogs'][0])
    finally:
        worker.close()
    assert completed_native_units(plan) == {task['unit_id'] for task in plan['tasks']}
    assert any(key.startswith('rerouted/flow/') for key in result_store(run_config).list())


def test_native_s3_listing_paginates_without_remote_cache(run_config: dict[str, Any]) -> None:
    """Only business output prefixes are listed, including all S3 listing pages."""
    plan = build_plan(run_config)
    store = ObjectStore('s3://bucket/results')
    store.client = boto3.client('s3', region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
    prefix = 'results/optical_flow/task/'
    with Stubber(store.client) as stub:
        stub.add_response('list_objects_v2', {'IsTruncated': True, 'NextContinuationToken': 'next',
            'Contents': [{'Key': prefix + 'one.mp4', 'ETag': '"one"', 'Size': 10}]},
            {'Bucket': 'bucket', 'Prefix': prefix})
        stub.add_response('list_objects_v2', {'IsTruncated': False,
            'Contents': [{'Key': prefix + 'two.mp4', 'ETag': '"two"', 'Size': 20}]},
            {'Bucket': 'bucket', 'Prefix': prefix, 'ContinuationToken': 'next'})
        with patch('dap.outputs.coverage.result_store', return_value=store):
            available = list_outputs(plan)
        assert len(available) == 2
        assert all(not key.startswith('_dap') for key in available)
        stub.assert_no_pending_responses()
