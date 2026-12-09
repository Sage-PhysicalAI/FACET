"""Check configured sources, imports, package consistency and local model assets.

Example: python scripts/check_environment.py configs/run.example.yaml
No weights are loaded, no annotations are produced, and no GPU is reserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

from dap.config import resolve_run
from dap.contracts import relative_key
from dap.runtime.environment import model_environment
from dap.runtime.source_dependencies import check_node_sources


def _flora_runtime_sources(runtime: Path) -> list[Path]:
    """Validate the complete upstream inference-code manifest, without imports."""
    manifest = runtime / 'batch_utils/CODE_MANIFEST.json'
    paths = [runtime / 'batch_utils' / name for name in (
        'models.json', 'models.py', 'config.py', 'bootstrap.py', 'CODE_MANIFEST.json', 'vendor/MANIFEST.json')]
    if not manifest.is_file():
        return paths
    document = json.loads(manifest.read_text())
    entries = document.get('files')
    if (document.get('schema_version') != 'flora_inference_code_manifest_v1'
            or not isinstance(entries, dict) or not entries):
        raise ValueError('Unsupported or empty Flora runtime code manifest')
    for relative, record in entries.items():
        source = runtime / relative_key(relative)
        if (not isinstance(record, dict) or not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest() != record.get('sha256')):
            raise ValueError(f'Flora runtime source missing or changed: {relative}')
        paths.append(source)
    return paths


def staged_model_paths(params: Mapping[str, object], runtime_env: Mapping[str, str]) -> list[Path]:
    """Locate configured model assets, including immutable cached Hub snapshots.

    Args:
        params: Node parameters containing model references and revisions.
        runtime_env: Explicit model environment and Hugging Face cache location.

    Returns:
        Local paths to check before requesting or using GPUs.

    Raises:
        ValueError: A Hub model lacks an explicit cache or immutable revision.
    """
    paths = []
    if params.get("method") == "source_export":
        paths.append(Path(str(params["parameters_manifest"])))
    for key, revision_key in (("model", "model_revision"), ("patch_vq_model", "patch_vq_revision")):
        if key not in params:
            continue
        reference = str(params[key])
        path = Path(reference)
        if path.is_absolute() or path.exists() or reference.startswith("."):
            paths.append(path)
            continue
        revision = str(params.get(revision_key, ""))
        if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
            raise ValueError(f"Hub model {reference} requires an immutable {revision_key}")
        cache = runtime_env.get("HF_HUB_CACHE")
        if cache is None:
            home = runtime_env.get("HF_HOME")
            if home is None:
                raise ValueError(f"Hub model {reference} requires explicit HF_HOME or HF_HUB_CACHE")
            cache = str(Path(home) / "hub")
        paths.append(Path(cache) / ("models--" + reference.replace("/", "--")) / "snapshots" / revision)
    if "flora_revision" in params:
        runtime = runtime_env.get("FLORA_RUNTIME_ROOT")
        cache = runtime_env.get("FLORA_MODEL_CACHE")
        if not runtime or not cache:
            raise ValueError("Flora requires explicit FLORA_RUNTIME_ROOT and FLORA_MODEL_CACHE")
        paths += _flora_runtime_sources(Path(runtime))
        paths += [Path(cache) / "tempseg" / "adapter_config.json",
                  Path(cache) / "tempseg_base" / "config.json"]
        paths += [Path(cache) / "captioner" / name for name in (
            "config.json", "model.safetensors.index.json", "SOURCE_MANIFEST.sha256")]
    return paths


def check_interpreter(python: str, directory: str, environment: dict[str, str],
                      modules: list[str]) -> dict[str, Any]:
    """Import required libraries in their own environment and run pip check."""
    probe = '''
import contextlib, importlib, json, sys
modules = json.loads(sys.argv[1])
result = {'python': sys.executable, 'version': list(sys.version_info[:3]), 'modules': {}}
with contextlib.redirect_stdout(sys.stderr):
    for name in modules:
        module = importlib.import_module(name)
        result['modules'][name] = {'path': getattr(module, '__file__', None),
                                   'version': str(getattr(module, '__version__', 'unknown'))}
sys.stdout.write(json.dumps(result))
'''
    env = model_environment(python, directory, environment)
    imported = subprocess.run([python, '-c', probe, json.dumps(modules)], cwd=directory,
                              env=env, capture_output=True, text=True, timeout=120)
    if imported.returncode:
        raise ValueError(f'Runtime imports failed for {python}: {imported.stderr[-6000:]}')
    packages = subprocess.run([python, '-m', 'pip', 'check'], cwd=directory, env=env,
                              capture_output=True, text=True, timeout=120)
    if packages.returncode:
        raise ValueError(f'Package consistency failed for {python}: {(packages.stdout + packages.stderr)[-6000:]}')
    return {**json.loads(imported.stdout), 'pip_check': 'passed'}


def _sam_environment(environment: Mapping[str, str], sam3_root: Path | str) -> dict[str, str]:
    """Build the child environment of a SAM model process rooted at its pinned source."""
    sam_env = dict(environment)
    sam_env.update(RANK='0', LOCAL_RANK='0', WORLD_SIZE='1', LOCAL_WORLD_SIZE='1', GROUP_RANK='0')
    sam_env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(sam3_root), sam_env.get('PYTHONPATH', '')]))
    return sam_env


def check_node_environment(node: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    """Check only the selected node and its explicitly configured child models."""
    check_node_sources(node, runtime)
    params = node['params']
    environment = {**os.environ, **runtime.get('env', {})}
    root = Path(environment.get('ANNO_RESOURCE_ROOT', runtime['working_dir']))
    paths = [Path(runtime['python']), Path(runtime['working_dir'])]
    paths.extend(staged_model_paths(params, environment))
    paths.extend(Path(str(params[key])) for key in (
        'base_model', 'weights_dir', 'sam_ckpt', 'sauge_ckpt', 'matched_ckpt', 'sam3_checkpoint', 'sauge_root',
    ) if key in params)
    if node['type'] == 'depth':
        model = Path(environment.get('DA3_MODEL_DIR', str(root / 'ckpt/da3')))
        paths.extend(model / name for name in ('config.json', 'model.safetensors'))
    if node['type'] == 'instance_segmentation':
        for key in ('SAM3_PY', 'VLM_PY', 'SAM3_CKPT', 'VLM_MODEL_PATH'):
            if not environment.get(key):
                raise ValueError(f'Instance runtime requires explicit {key}')
            paths.append(Path(environment[key]))
    if node['type'] == 'robot_camera_calibration' and params.get('method') != 'source_export':
        paths.append(Path(params['sam3_python']))
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise ValueError(f'Missing runtime/model paths for {node["type"]}: {missing}')
    modules = ['numpy', 'cv2', 'loguru']
    if node['type'] not in {'depth', 'normal', 'edge'}:
        modules.append('pyarrow')
    is_geometry_only = node['type'] == 'robot_camera_calibration' and params.get('method') == 'source_export'
    # SAM and VLM run in their child environments; a geometry-only export loads no model.
    if node['type'] != 'instance_segmentation' and not is_geometry_only:
        modules.append('torch')
    if node['type'] in {'clip', 'dinov2'}:
        modules.extend(['av', 'transformers', f'dap.annotations.{node["type"]}.vq'])
    if node['type'] == 'normal':
        modules.extend(['diffusers', 'transformers', 'peft'])
        modules.append('flash_attn')
    if node['type'] == 'optical_flow':
        modules.append('freeflow')
    if node['type'] == 'robot_camera_calibration':
        modules.append('mujoco')
    result = check_interpreter(runtime['python'], runtime['working_dir'], runtime.get('env', {}), modules)
    children = {}
    if node['type'] == 'instance_segmentation':
        children['sam'] = check_interpreter(environment['SAM3_PY'], runtime['working_dir'],
                                             _sam_environment(runtime.get('env', {}), root / 'third_party/sam3'),
                                             ['torch', 'sam3.model_builder'])
        vlm_env = {**runtime.get('env', {}), 'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '1',
                   'LOCAL_WORLD_SIZE': '1', 'GROUP_RANK': '0'}
        children['vlm'] = check_interpreter(environment['VLM_PY'], runtime['working_dir'], vlm_env,
                                             ['torch', 'transformers'])
    if node['type'] == 'robot_camera_calibration' and not is_geometry_only:
        children['sam'] = check_interpreter(params['sam3_python'], runtime['working_dir'],
                                             _sam_environment(runtime.get('env', {}), params['sam3_root']),
                                             ['torch', 'sam3.model_builder'])
    return {'node': node['type'], 'runtime': result, 'children': children,
            'asset_paths_checked': len(paths), 'status': 'passed',
            'scope': 'CPU preflight only; model initialization, CUDA ABI and inference still require a bounded smoke run'}


def main(argv: list[str] | None = None) -> int:
    """Emit a read-only environment report, returning failure for any selected node."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args(argv)
    config = resolve_run(args.run)
    results = []
    for node in config['nodes']:
        try:
            results.append(check_node_environment(node, config['environment']['runtimes'][node['runtime']]))
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            results.append({'node': node['type'], 'status': 'failed', 'error': str(error)})
    sys.stdout.write(json.dumps({'nodes': results}, ensure_ascii=False, indent=2) + '\n')
    return int(any(result['status'] != 'passed' for result in results))


if __name__ == '__main__':
    raise SystemExit(main())
