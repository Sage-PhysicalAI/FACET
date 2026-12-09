"""Native compiler caches belong to the model process and local storage."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest

from dap.annotations.normal.acceleration import local_compilation_cache
from dap.annotations.normal.annotator import NormalAnnotator
from dap.registry import NODES


def test_default_root_does_not_follow_shared_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared TMPDIR must not turn the default native cache into a shared cache."""
    monkeypatch.delenv("DAP_NORMAL_CACHE_ROOT", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with local_compilation_cache() as cache:
        assert cache.parent == Path("/tmp")
        assert tempfile.gettempdir() == str(cache / "temporary")
    assert tempfile.tempdir == str(tmp_path)


@pytest.mark.parametrize("should_fail", [False, True])
def test_native_caches_are_private_and_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, should_fail: bool,
) -> None:
    """Inherited shared paths and cached tempfile choices cannot leak into a model."""
    local = tmp_path / "worker-local"
    shared = tmp_path / "shared-output"
    shared.mkdir()
    marker = shared / "keep"
    marker.write_text("unrelated content")
    monkeypatch.setenv("DAP_NORMAL_CACHE_ROOT", str(local))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(shared))
    monkeypatch.setenv("TMPDIR", str(shared))
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    cache = None
    try:
        with local_compilation_cache() as cache:
            assert cache.parent == local
            for key in ["TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH",
                        "TORCH_EXTENSIONS_DIR", "TMPDIR"]:
                assert Path(os.environ[key]).is_dir()
                assert Path(os.environ[key]).parent == cache
            assert tempfile.gettempdir() == os.environ["TMPDIR"]
            with tempfile.TemporaryDirectory() as temporary:
                assert Path(temporary).parent == cache / "temporary"
            (cache / "triton" / "launcher.so").write_bytes(b"test artifact")
            if should_fail:
                raise RuntimeError("model setup failed")
    except RuntimeError:
        assert should_fail
    assert cache is not None and not cache.exists()
    assert os.environ["TRITON_CACHE_DIR"] == str(shared)
    assert os.environ["TMPDIR"] == str(shared)
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
    assert tempfile.tempdir == str(shared)
    assert marker.read_text() == "unrelated content"


def test_resident_lifetimes_do_not_reuse_native_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restarting a model cannot consume stale launchers from its previous lifetime."""
    monkeypatch.setenv("DAP_NORMAL_CACHE_ROOT", str(tmp_path))
    with local_compilation_cache() as first:
        (first / "triton" / "stale.so").write_bytes(b"stale")
    with local_compilation_cache() as second:
        assert first != second
        assert not list((second / "triton").iterdir())


@pytest.mark.parametrize("value", ["", "relative/cache"])
def test_invalid_worker_local_root_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    """An invalid deployment override must not silently use the working directory."""
    monkeypatch.setenv("DAP_NORMAL_CACHE_ROOT", value)
    with pytest.raises(ValueError, match="absolute worker-local path"):
        with local_compilation_cache():
            pytest.fail("Invalid local cache root was accepted")


def test_model_load_failure_cleans_its_native_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend constructor failing before acceleration cannot leak its cache."""
    import sys

    monkeypatch.setenv("DAP_NORMAL_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", "/previous/cache")
    observed: list[Path] = []

    def fail_load(**kwargs: Any) -> None:
        """Observe the real cache ownership without constructing a GPU model."""
        cache = Path(os.environ["TRITON_CACHE_DIR"])
        assert cache.parent.parent == tmp_path
        observed.append(cache.parent)
        raise RuntimeError("checkpoint load failed")

    monkeypatch.setitem(sys.modules, "dap.annotations.normal.normal_backends_transnormal",
                        SimpleNamespace(TransNormal2NormalsBackend=fail_load))
    params = {**NODES["normal"].defaults, "base_model": "base", "weights_dir": "weights",
              "model_revision": "fixture"}
    with pytest.raises(RuntimeError, match="checkpoint load failed"):
        NormalAnnotator().setup(params)
    assert len(observed) == 1 and not observed[0].exists()
    assert os.environ["TRITON_CACHE_DIR"] == "/previous/cache"
