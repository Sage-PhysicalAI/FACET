"""Exact output routing leaves source identity and unrelated namespaces unchanged."""
from pathlib import Path

import pytest
import yaml

from dap.config import resolve_run
from dap.outputs.paths import native_output_key
from dap.outputs.publication import Publisher
from dap.storage.objects import ObjectStore

MAPPING = {'dinov2/ABC-130K-v3': 'dinov2/ABC-130K-v3_20_percent',
           'instance_segmentation/ABC-130K-v3': 'instance_segmentation/ABC-130K-v3_20_percent'}


@pytest.mark.parametrize('key, expected', [
    ('dinov2/ABC-130K-v3/train/a/data/x.parquet', 'dinov2/ABC-130K-v3_20_percent/train/a/data/x.parquet'),
    ('dinov2/ABC-130K-v3_extra/data/x.parquet', 'dinov2/ABC-130K-v3_extra/data/x.parquet'),
    ('instance_segmentation/AgibotWorld/a', 'instance_segmentation/AgibotWorld/a'),
    ('depth/ABC-130K-v3/a', 'depth/ABC-130K-v3/a'),
])
def test_output_routing_matches_complete_prefix(key: str, expected: str) -> None:
    """Only explicitly configured prefixes match, at a path component boundary."""
    assert native_output_key(key, MAPPING) == expected


def test_publisher_routes_bytes_and_isolates_state(tmp_path: Path) -> None:
    """New delivery routing cannot collide with old catalog state or native files."""
    state, results = ObjectStore(str(tmp_path / 'state')), ObjectStore(str(tmp_path / 'results'))
    local = tmp_path / 'input'
    local.write_bytes(b'flow data')
    artifact = state.upload_unique('_objects/one', local)
    key = 'dinov2/ABC-130K-v3/train/data/x.parquet'
    old = Publisher(state, 'dinov2', 'ABC-130K-v3/train', 'old')
    new = Publisher(state, 'dinov2', 'ABC-130K-v3/train', 'new', destination=results, prefix_mapping=MAPPING)
    assert new.prefix != old.prefix
    manifest = new.publish(['one'], lambda _: {key: artifact})
    assert results.read(native_output_key(key, MAPPING)) == b'flow data'
    with pytest.raises(FileNotFoundError):
        results.stat(key)
    assert list(manifest['files']) == [key]
    new.publish(['one'], lambda _: pytest.fail('must reuse the current snapshot'))


@pytest.mark.parametrize('mapping', [{'../outside': 'dinov2/ABC'}, {'dinov2/ABC': '/absolute'},
    {'dinov2/ABC': 'dinov2/NEW', 'dinov2/ABC/train': 'dinov2/OTHER'},
    {'dinov2/ABC': 'dinov2/NEW', 'dinov2/DEF': 'dinov2/NEW'}])
def test_invalid_output_mapping_rejected(run_yaml: Path, mapping: dict[str, str]) -> None:
    """Invalid and ambiguous external configuration fails before planning."""
    value = yaml.safe_load(run_yaml.read_text())
    value['output']['prefix_mapping'] = mapping
    run_yaml.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        resolve_run(run_yaml)
