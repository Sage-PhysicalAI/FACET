"""Normal optimizations belong to the resident model lifetime."""

from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import Mock

import pytest

from dap.annotations.normal.annotator import NormalAnnotator
from dap.annotations.normal import acceleration
from dap.registry import NODES


@pytest.mark.parametrize("should_fail", [False, True])
def test_acceleration_lives_until_close_and_unwinds_setup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, should_fail: bool,
) -> None:
    """One setup fuses once and restores all contexts, including partial setup."""
    import sys

    events: list[str] = []
    cache_directories: list[Path] = []
    monkeypatch.setenv("DAP_NORMAL_CACHE_ROOT", str(tmp_path))
    model = SimpleNamespace(pipe=SimpleNamespace(transformer=object()))

    def load_backend(**kwargs: Any) -> SimpleNamespace:
        """Observe the real cache lifetime while substituting only the GPU model."""
        directory = Path(os.environ["TRITON_CACHE_DIR"]).parent
        assert directory.is_dir()
        cache_directories.append(directory)
        return model

    factory = Mock(side_effect=load_backend)
    monkeypatch.setitem(sys.modules, "dap.annotations.normal.normal_backends_transnormal",
                        SimpleNamespace(TransNormal2NormalsBackend=factory))
    fuse = Mock()
    monkeypatch.setattr(acceleration, "fuse_transformer_lora", fuse)

    @contextmanager
    def flex(is_enabled: bool) -> Iterator[None]:
        """Track a process-wide override and its restoration."""
        assert is_enabled
        events.append("flex_enter")
        try:
            yield
        finally:
            events.append("flex_exit")

    @contextmanager
    def optimized(pipe: Any) -> Iterator[None]:
        """Substitute CUDA compilation while retaining resource lifetime behavior."""
        assert pipe is model.pipe
        if should_fail:
            raise RuntimeError("compile setup failed")
        events.append("optimized_enter")
        try:
            yield
        finally:
            events.append("optimized_exit")

    monkeypatch.setattr(acceleration, "vae_flex_attention", flex)
    monkeypatch.setattr(acceleration, "accelerated_inference", optimized)
    params = {**NODES["normal"].defaults, "base_model": "base", "weights_dir": "weights", "model_revision": "fixture"}
    node = NormalAnnotator()
    if should_fail:
        with pytest.raises(RuntimeError, match="compile setup failed"):
            node.setup(params)
        assert events == ["flex_enter", "flex_exit"]
    else:
        node.setup(params)
        assert events == ["flex_enter", "optimized_enter"]
        assert len(cache_directories) == 1 and cache_directories[0].is_dir()
        node.close()
        node.close()
        assert events == ["flex_enter", "optimized_enter", "optimized_exit", "flex_exit"]
    assert len(cache_directories) == 1 and not cache_directories[0].exists()
    fuse.assert_called_once_with(model.pipe.transformer)
    assert factory.call_args.kwargs["device"] == "cuda:0"


@pytest.mark.parametrize("change", [{"fuse_lora": "yes"}, {"attention": "torch_sdpa"}, {"domain": "transparent"}])
def test_unsupported_acceleration_settings_are_rejected(change: dict[str, object]) -> None:
    """Only the released attention, compilation and model conditioning are accepted."""
    with pytest.raises(ValueError):
        NODES["normal"].validate({"base_model": "base", "weights_dir": "weights", "model_revision": "fixture", **change})
