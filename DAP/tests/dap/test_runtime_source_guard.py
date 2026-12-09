"""Reject missing dependency patches before importing or constructing a model."""

import io
import json
from typing import Any

import pytest

from dap.runtime.process import serve


def test_setup_checks_source_contract_before_importing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The regression must fail before VLM loading or a GPU inference begins."""
    checked: list[str] = []

    def reject(node: dict[str, Any], runtime: dict[str, Any]) -> None:
        """Simulate the real read-only source verifier finding a removed patch."""
        checked.append(node['type'])
        raise ValueError('Patch not applied: sam3.patch; run scripts/setup_third_party.py')

    def import_model(name: str) -> None:
        """No model import may occur after failing deployment verification."""
        pytest.fail(f'Model was imported before source verification: {name}')

    monkeypatch.setattr('dap.runtime.source_dependencies.check_node_sources', reject)
    monkeypatch.setattr('dap.runtime.process.importlib.import_module', import_model)
    source = io.StringIO(json.dumps({'id': 'setup', 'operation': 'setup', 'params': {},
        'implementation': 'dap.annotations.instance_segmentation.annotator:InstanceSegmentationAnnotator'}) + '\n')
    output = io.StringIO()
    serve(source, output)
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    error = next(record['error'] for record in responses if record.get('id') == 'setup')
    assert checked == ['instance_segmentation']
    assert 'Patch not applied' in error['message']
