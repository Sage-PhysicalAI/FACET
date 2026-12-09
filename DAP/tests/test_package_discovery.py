"""Packaging must not scan local model environments or generated annotations."""

import os
from pathlib import Path
from typing import Any

import pytest


def test_package_discovery_never_descends_into_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise setuptools discovery using the actual build configuration."""
    import tomllib
    from setuptools.config.expand import find_packages

    root = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['setuptools']['packages']['find']
    for name in ('dap', 'dap/runtime', 'scratch', 'scratch/generated'):
        path = tmp_path / name
        path.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'dap/__init__.py').write_text('')
    (tmp_path / 'dap/runtime/__init__.py').write_text('')
    # Even an accidental package below scratch must remain outside discovery.
    (tmp_path / 'scratch/__init__.py').write_text('')
    scandir = os.scandir

    def bounded_scandir(path: Any) -> Any:
        """Reject traversal itself, not merely inclusion in the final wheel."""
        assert not Path(path).is_relative_to(tmp_path / 'scratch')
        return scandir(path)

    monkeypatch.setattr(os, 'scandir', bounded_scandir)
    assert sorted(find_packages(where=[str(tmp_path)], **settings)) == ['dap', 'dap.runtime']
