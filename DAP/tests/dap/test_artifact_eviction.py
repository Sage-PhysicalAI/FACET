"""Published payloads leave the local cache without remote intermediate copies."""
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from dap.execution.plan import output_store
from dap.outputs.publication import Publisher, accept
from dap.storage.objects import ObjectStore


def test_failed_delivery_retains_local_artifacts(run_config: dict[str, Any], tmp_path: Path) -> None:
    """No intermediate is uploaded remotely, before or after a delivery retry."""
    store = output_store(run_config)
    public = ObjectStore(str(tmp_path / 'public'))
    path = tmp_path / 'fragment'
    path.write_bytes(b'validated fragment')
    artifact = store.upload_unique('_units/one/attempt/file', path)
    accept(store, {'unit_id': 'one', 'signature': 'signature', 'status': 'accepted', 'artifacts': [artifact]})
    publisher = Publisher(store, 'depth', 'dataset', 'signature', destination=public)
    with patch.object(public, 'publish_file', side_effect=OSError('interrupted')):
        with pytest.raises(OSError, match='interrupted'):
            publisher.publish(['one'], lambda _: {'depth/dataset/video.mp4': artifact})
    assert (store.root / artifact['key']).exists()
    assert not list(public.list())
    publisher.publish(['one'], lambda _: pytest.fail('reuse local assembled snapshot'))
    assert [key for key in public.list() if not key.startswith('_dap_delivery/')] == ['depth/dataset/video.mp4']
    assert not (store.root / artifact['key']).exists()
