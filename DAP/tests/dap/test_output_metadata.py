"""Output metadata preserves unsigned source column types."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dap.outputs.metadata import add_huggingface_metadata


def test_unsigned_source_columns_round_trip(tmp_path: Path) -> None:
    """Describe unsigned carried columns without changing values or Arrow types."""
    source = pa.table({
        'timestamp_error': pa.array([0, 65535, None], type=pa.uint16()),
        'frame_error': pa.array([0, 255, None], type=pa.uint8()),
    }).replace_schema_metadata({b'sync_version': b'fixture-v1'})

    output = add_huggingface_metadata(source)
    path = tmp_path / 'output.parquet'
    pq.write_table(output, path)
    restored = pq.ParquetFile(path).read()

    assert restored.equals(source)
    assert restored.schema.metadata[b'sync_version'] == b'fixture-v1'
    features = json.loads(restored.schema.metadata[b'huggingface'])['info']['features']
    assert features == {
        'timestamp_error': {'dtype': 'uint16', '_type': 'Value'},
        'frame_error': {'dtype': 'uint8', '_type': 'Value'},
    }
