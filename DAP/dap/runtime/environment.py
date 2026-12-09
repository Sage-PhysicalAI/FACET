"""Build child environments without inheriting another interpreter's libraries."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


GPU_MASKS = frozenset({'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES',
                       'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'})
PYTHON_HOME_KEYS = frozenset({'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE'})
# These are driver mount locations, not CUDA toolkit or Python package paths.
DRIVER_LIBRARY_PATHS = frozenset({'/usr/local/nvidia/lib', '/usr/local/nvidia/lib64'})


def model_environment(python: str, working_dir: str, overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Isolate a model interpreter while retaining credentials and GPU allocation.

    Explicit runtime overrides may supply dependency paths for this interpreter.
    They cannot change Python home, user-site isolation or scheduler GPU masks.
    Interpreter symlinks are deliberately not resolved, preserving virtualenvs.
    """
    overrides = dict(overrides or {})
    if GPU_MASKS.intersection(overrides):
        raise ValueError('A runtime must inherit scheduler-assigned GPU masks')
    if PYTHON_HOME_KEYS.intersection(overrides):
        raise ValueError('A runtime cannot override Python home or user-site isolation')
    env = os.environ.copy()
    inherited_libraries = env.get('LD_LIBRARY_PATH', '').split(os.pathsep)
    for key in list(env):
        if key.startswith(('PYTHON', 'CONDA_')) or key in {
            'LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT', 'VIRTUAL_ENV', 'VIRTUAL_ENV_PROMPT',
        }:
            del env[key]
    driver_paths = [path for path in inherited_libraries if path in DRIVER_LIBRARY_PATHS]
    if driver_paths:
        env['LD_LIBRARY_PATH'] = os.pathsep.join(driver_paths)
    env.update(overrides)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [working_dir, overrides.get('PYTHONPATH', '')]))
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    executable = Path(os.path.abspath(os.path.expanduser(python)))
    env['PATH'] = os.pathsep.join(filter(None, [str(executable.parent), env.get('PATH', '')]))
    if (executable.parent.parent / 'pyvenv.cfg').is_file():
        env['VIRTUAL_ENV'] = str(executable.parent.parent)
    return env
