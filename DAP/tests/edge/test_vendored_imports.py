"""Repository-specific SAUGE hooks must resolve after package relocation."""

import ast
import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("relative", [
    "model/sauge_vitb.py", "segment_anything/modeling/mask_decoder.py",
    "segment_anything/modeling/image_encoder.py", "segment_anything/modeling/common.py",
])
def test_local_fusion_imports_resolve_without_legacy_packages(relative: str) -> None:
    """Inspect lazy CUDA hooks without importing or modifying upstream model math."""
    root = Path(__file__).resolve().parents[2] / "dap/annotations/edge/third_party/SAUGE"
    imports = [node.module for node in ast.walk(ast.parse((root / relative).read_text()))
               if isinstance(node, ast.ImportFrom) and node.module and "operator_kernels" in node.module]
    assert imports
    for module in imports:
        assert module == "dap.annotations.edge.operator_kernels"
        assert importlib.util.find_spec(module) is not None
