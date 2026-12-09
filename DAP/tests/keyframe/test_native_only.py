"""Removed Keyframe API modes cannot survive in config, imports or runtime dispatch."""

import subprocess
import sys
from typing import Any

import pytest

from dap.registry import NODES


@pytest.mark.parametrize('legacy', [
    {'caption_backend': 'api'}, {'segmentation_method': 'vlm'},
    {'backend': 'openai_compatible'}, {'api_model': 'old-api-model'},
    {'should_refine_boundaries': False}, {'response_format': 'json_schema'},
])
def test_api_configuration_is_rejected(legacy: dict[str, Any]) -> None:
    """Legacy callers must make an explicit migration to the native model pair."""
    with pytest.raises(ValueError):
        NODES['keyframe'].validate({'primary_camera': 'observation.images.top',
                                   'model_revision': 'fixture', **legacy})


def test_native_imports_do_not_need_api_sdks_or_torch_in_controller() -> None:
    """A fresh controller can import the native boundary without API clients."""
    source = '''
import importlib.util, sys
sys.modules['openai'] = None
sys.modules['anthropic'] = None
from dap.annotations.keyframe.annotator import KeyframeAnnotator
from dap.annotations.keyframe.flora_pipeline import FloraPipeline
assert importlib.util.find_spec('dap.annotations.keyframe.agent_backends') is None
assert 'torch' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', source], check=True, capture_output=True, text=True)
