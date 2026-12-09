"""Pinned model-cache checks used by the environment preflight."""

from pathlib import Path
import hashlib
import json

import pytest

from scripts.check_environment import staged_model_paths


def test_hub_identifier_checks_fixed_snapshot_instead_of_literal_path(tmp_path: Path) -> None:
    """CLIP's required Hub identifier resolves to the staged immutable revision."""
    revision = "a" * 40
    snapshot = tmp_path / "hub/models--openai--clip-vit-base-patch16/snapshots" / revision
    snapshot.mkdir(parents=True)

    paths = staged_model_paths({"model": "openai/clip-vit-base-patch16", "model_revision": revision}, {"HF_HOME": str(tmp_path)})

    assert paths == [snapshot]
    assert all(path.exists() for path in paths)


def test_explicit_hub_cache_and_missing_revision(tmp_path: Path) -> None:
    """An explicit Hub cache wins; an absent snapshot remains an absent asset."""
    paths = staged_model_paths({"patch_vq_model": "owner/vq", "patch_vq_revision": "b" * 40},
                               {"HF_HOME": str(tmp_path / "unused"), "HF_HUB_CACHE": str(tmp_path)})

    assert paths == [tmp_path / "models--owner--vq/snapshots" / ("b" * 40)]
    assert not paths[0].exists()


def test_local_paths_remain_local(tmp_path: Path) -> None:
    """Existing deployments keep their absolute paths, including missing assets."""
    model = tmp_path / "model"
    model.mkdir()

    assert staged_model_paths({"model": str(model), "patch_vq_model": str(tmp_path / "missing")}, {}) == [model, tmp_path / "missing"]


@pytest.mark.parametrize("revision", ["", "main", "g" * 40])
def test_hub_reference_requires_fixed_revision(revision: str) -> None:
    """A movable or malformed model identity cannot pass cache preflight."""
    with pytest.raises(ValueError, match="immutable"):
        staged_model_paths({"model": "owner/model", "model_revision": revision}, {"HF_HOME": "/cache"})


def test_hub_reference_requires_explicit_cache() -> None:
    """Preflight does not accidentally rely on the submitter's private home cache."""
    with pytest.raises(ValueError, match="HF_HOME or HF_HUB_CACHE"):
        staged_model_paths({"model": "owner/model", "model_revision": "a" * 40}, {})


@pytest.mark.parametrize('failure', [None, 'missing', 'modified', 'escape'])
def test_flora_checks_complete_runtime_source_before_gpu(
    tmp_path: Path, failure: str | None,
) -> None:
    """Weights alone cannot hide missing or altered native inference code."""
    runtime = tmp_path / 'runtime'
    source = runtime / 'batch_utils/vendor/loader.py'
    source.parent.mkdir(parents=True)
    source.write_text('original source')
    relative = source.relative_to(runtime).as_posix()
    if failure == 'escape':
        relative = '../outside.py'
    manifest = {'schema_version': 'flora_inference_code_manifest_v1', 'files': {
        relative: {'sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'bytes': source.stat().st_size}}}
    (runtime / 'batch_utils/CODE_MANIFEST.json').write_text(json.dumps(manifest))
    if failure == 'missing':
        source.unlink()
    elif failure == 'modified':
        source.write_text('different source')
    params = {'flora_revision': 'fixture'}
    env = {'FLORA_RUNTIME_ROOT': str(runtime), 'FLORA_MODEL_CACHE': str(tmp_path / 'models')}
    if failure:
        with pytest.raises(ValueError):
            staged_model_paths(params, env)
    else:
        assert source in staged_model_paths(params, env)
