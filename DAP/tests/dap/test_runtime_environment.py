"""Real loader regression tests for interpreter environment isolation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from dap.execution.resident import ResidentClient


def test_resident_ignores_parent_python_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A foreign PYTHONHOME must not prevent the selected interpreter starting."""
    monkeypatch.setenv('PYTHONHOME', str(tmp_path / 'missing-python'))
    runtime = {'python': sys.executable, 'working_dir': str(Path.cwd())}
    client = ResidentClient(runtime, 'tests.dap.fake_models:IdleFixture', {}, 10)
    client.close()


def test_model_environment_preserves_explicit_dependencies_and_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the target runtime can opt into non-driver library/search paths."""
    from dap.runtime.environment import GPU_MASKS, model_environment

    for key in GPU_MASKS:
        monkeypatch.setenv(key, 'assigned-device')
    monkeypatch.setenv('AWS_SHARED_CREDENTIALS_FILE', '/runtime/credentials')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/opt/conda/lib:/usr/local/nvidia/lib64::/image/torch/lib')
    monkeypatch.setenv('LD_PRELOAD', '/image/lib.so')
    monkeypatch.setenv('LD_AUDIT', '/image/audit.so')
    monkeypatch.setenv('PYTHONPATH', '/image/packages')
    monkeypatch.setenv('CONDA_PREFIX', '/image/conda')
    python = tmp_path / 'venv/bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (python.parent.parent / 'pyvenv.cfg').write_text('')
    env = model_environment(str(python), '/repo')
    assert env['LD_LIBRARY_PATH'] == '/usr/local/nvidia/lib64'
    assert not {'LD_PRELOAD', 'LD_AUDIT', 'CONDA_PREFIX'}.intersection(env)
    assert env['PYTHONPATH'] == '/repo'
    assert env['PYTHONNOUSERSITE'] == '1'
    assert env['VIRTUAL_ENV'] == str(python.parent.parent)
    assert env['PATH'].split(os.pathsep)[0] == str(python.parent)
    assert env['AWS_SHARED_CREDENTIALS_FILE'] == '/runtime/credentials'
    assert all(env[key] == 'assigned-device' for key in GPU_MASKS)
    explicit = model_environment(str(python), '/repo', {'LD_LIBRARY_PATH': '/target/lib', 'PYTHONPATH': '/target/source'})
    assert explicit['LD_LIBRARY_PATH'] == '/target/lib'
    assert explicit['PYTHONPATH'] == '/repo:/target/source'


@pytest.mark.parametrize('key', ['CUDA_VISIBLE_DEVICES', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE'])
def test_model_environment_rejects_isolation_overrides(key: str) -> None:
    """A runtime cannot disable isolation or replace the scheduler allocation."""
    from dap.runtime.environment import model_environment

    with pytest.raises(ValueError):
        model_environment(sys.executable, str(Path.cwd()), {key: 'override'})


def test_native_runpath_not_shadowed_by_container_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce Torch's RUNPATH collision with two real same-name shared libraries."""
    from dap.runtime.environment import model_environment

    compiler = shutil.which('cc')
    if compiler is None:
        pytest.skip('Native loader regression requires a C compiler')
    target = tmp_path / 'target'
    foreign = tmp_path / 'container'
    target.mkdir()
    foreign.mkdir()
    for directory, value in ((target, 310), (foreign, 312)):
        source = directory / 'version.c'
        source.write_text(f'int runtime_version(void) {{ return {value}; }}\n')
        subprocess.run([compiler, '-shared', '-fPIC', str(source), '-o', str(directory / 'libdap_abi.so')], check=True)
    source = target / 'extension.c'
    source.write_text('extern int runtime_version(void); int loaded_version(void) { return runtime_version(); }\n')
    extension = target / 'extension.so'
    subprocess.run([compiler, '-shared', '-fPIC', str(source), '-L' + str(target), '-ldap_abi',
                    '-Wl,--enable-new-dtags,-rpath,$ORIGIN', '-o', str(extension)], check=True)
    code = 'import ctypes,sys; print(ctypes.CDLL(sys.argv[1]).loaded_version())'
    monkeypatch.setenv('LD_LIBRARY_PATH', str(foreign))
    polluted = subprocess.check_output([sys.executable, '-c', code, str(extension)], text=True)
    isolated = subprocess.check_output([sys.executable, '-c', code, str(extension)], text=True,
                                      env=model_environment(sys.executable, str(Path.cwd())))
    assert polluted.strip() == '312'
    assert isolated.strip() == '310'


def test_python_search_paths_ignore_parent_and_user_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The child imports explicit sources while excluding injected sitecustomize."""
    from dap.runtime.environment import model_environment

    poison = tmp_path / 'poison'
    poison.mkdir()
    (poison / 'sitecustomize.py').write_text('import os; os.environ["DAP_POISONED"] = "1"\n')
    monkeypatch.setenv('PYTHONPATH', str(poison))
    monkeypatch.setenv('PYTHONUSERBASE', str(tmp_path / 'user'))
    monkeypatch.delenv('DAP_POISONED', raising=False)
    code = 'import os,site,json; print(json.dumps([os.environ.get("DAP_POISONED"),site.ENABLE_USER_SITE]))'
    result = subprocess.check_output([sys.executable, '-c', code], text=True,
                                     env=model_environment(sys.executable, str(Path.cwd())))
    assert json.loads(result) == [None, False]


@pytest.mark.parametrize('key', ['PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE'])
def test_config_rejects_disabling_python_isolation(run_yaml: Path, key: str) -> None:
    """Invalid runtime overrides fail during planning, before allocating GPUs."""
    import yaml
    from dap.config import resolve_run

    path = run_yaml.parent / 'env.yaml'
    config = yaml.safe_load(path.read_text())
    config['runtimes']['cpu_fixture']['env'] = {key: '/foreign'}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='isolation'):
        resolve_run(run_yaml)
