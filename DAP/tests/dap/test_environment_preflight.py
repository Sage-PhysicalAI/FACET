"""Release preflight respects each runtime and fails before any model setup."""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import Mock

import pytest

from scripts import check_environment as module


def test_import_probe_uses_selected_interpreter_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host libraries and scheduler GPU masks are not replaced by the checker."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-assigned')
    monkeypatch.setenv('PYTHONHOME', '/foreign/python')
    execute = Mock(side_effect=[subprocess.CompletedProcess([], 0, json.dumps({'modules': {}}), ''),
                                subprocess.CompletedProcess([], 0, 'No broken requirements found.', '')])
    monkeypatch.setattr(module.subprocess, 'run', execute)
    result = module.check_interpreter(sys.executable, str(tmp_path), {'PYTHONPATH': '/configured/source'}, ['numpy'])
    assert result['pip_check'] == 'passed'
    imports, packages = execute.call_args_list
    assert imports.args[0][0] == sys.executable
    assert packages.args[0] == [sys.executable, '-m', 'pip', 'check']
    assert imports.kwargs['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-assigned'
    assert 'PYTHONHOME' not in imports.kwargs['env']
    assert imports.kwargs['env']['PYTHONPATH'].endswith('/configured/source')


@pytest.mark.parametrize('failure', ['import', 'packages'])
def test_probe_failure_cannot_be_reported_as_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Missing native imports and inconsistent metadata both stop preflight."""
    results = [subprocess.CompletedProcess([], 1, '', 'missing native dependency')]
    if failure == 'packages':
        results = [subprocess.CompletedProcess([], 0, '{}', ''),
                   subprocess.CompletedProcess([], 1, 'conflicting versions', '')]
    monkeypatch.setattr(module.subprocess, 'run', Mock(side_effect=results))
    with pytest.raises(ValueError, match='missing native dependency|conflicting versions'):
        module.check_interpreter(sys.executable, str(tmp_path), {}, ['numpy'])


def test_missing_asset_stops_before_interpreter_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source/model check never spends a GPU or imports a giant model."""
    probe = Mock()
    monkeypatch.setattr(module, 'check_interpreter', probe)
    node = {'type': 'optical_flow', 'params': {'model': str(tmp_path / 'missing-model')}}
    runtime = {'python': sys.executable, 'working_dir': str(tmp_path)}
    with pytest.raises(ValueError, match='Missing runtime/model paths'):
        module.check_node_environment(node, runtime)
    probe.assert_not_called()


def test_cpu_report_does_not_claim_successful_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checked environment is distinguished from actual CUDA/model validation."""
    checkpoint = tmp_path / 'model'
    checkpoint.mkdir()
    monkeypatch.setattr(module, 'check_interpreter', lambda *args: {'pip_check': 'passed'})
    node = {'type': 'optical_flow', 'params': {'model': str(checkpoint)}}
    result = module.check_node_environment(node, {'python': sys.executable, 'working_dir': str(tmp_path)})
    assert result['status'] == 'passed'
    assert 'inference still require' in result['scope']


@pytest.mark.parametrize('node_name', ['dinov2', 'clip'])
def test_feature_probe_uses_pipeline_compatibility_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, node_name: str,
) -> None:
    """Match model setup's Diffusers aliases before loading the 4M VQ module."""
    modules_seen: list[str] = []

    def probe(python: str, directory: str, environment: dict[str, str],
              modules: list[str]) -> dict[str, Any]:
        """Capture the real child-interpreter import contract."""
        modules_seen.extend(modules)
        return {'pip_check': 'passed'}

    monkeypatch.setattr(module, 'staged_model_paths', lambda params, environment: [])
    monkeypatch.setattr(module, 'check_interpreter', probe)
    module.check_node_environment({'type': node_name, 'params': {}},
        {'python': sys.executable, 'working_dir': str(tmp_path)})
    assert f'dap.annotations.{node_name}.vq' in modules_seen
    assert 'dap.annotations.visual_features.vq' not in modules_seen
