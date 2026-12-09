"""Keep dependency imports from enabling GIL-bound FFmpeg log callbacks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import av
import pytest

from dap.annotations.visual_features.annotator import VisualFeatureAnnotator


@pytest.mark.parametrize('pipeline,extractor_name', [
    ('clip', 'ClipFeatureExtractor'), ('dinov2', 'Dinov2FeatureExtractor'),
])
def test_setup_restores_native_callback_after_model_dependencies(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, extractor_name: str,
) -> None:
    """Both extractors finish loading before the process-wide callback is replaced."""
    events: list[str] = []

    def extractor(**options: object) -> object:
        """Stand in for model/VQ loading without importing Torch or weights."""
        events.append('extractor')
        return object()

    def set_level(level: int) -> None:
        """Verify native filtering retains errors without forwarding to Python."""
        assert level == av.logging.ERROR
        events.append('native_level')

    def restore() -> None:
        """Record callback installation after every model import has completed."""
        events.append('native_callback')

    monkeypatch.setitem(sys.modules, f'dap.annotations.{pipeline}.model',
                        SimpleNamespace(**{extractor_name: extractor}))
    node = VisualFeatureAnnotator()
    node.pipeline = pipeline
    params = {'model': 'fixture', 'model_revision': 'pin', 'patch_vq_model': 'vq',
              'patch_vq_revision': 'vq-pin', 'input_size': 224}
    with patch.object(av.logging, 'set_libav_level', side_effect=set_level), \
            patch.object(av.logging, 'restore_default_callback', side_effect=restore):
        node.setup(params)
        node.close()
    assert events == ['extractor', 'native_level', 'native_callback']


@pytest.mark.parametrize('pipeline,extractor_name', [
    ('clip', 'ClipFeatureExtractor'), ('dinov2', 'Dinov2FeatureExtractor'),
])
def test_native_callback_preserves_media_errors_and_pixels(
    lerobot_root: Path, pipeline: str, extractor_name: str,
) -> None:
    """A subprocess exercises real callbacks and codecs without leaking global state."""
    code = '''
from io import BytesIO
import json
import sys
from types import SimpleNamespace
import av
import numpy as np
from dap.annotations.visual_features.annotator import VisualFeatureAnnotator

pipeline, extractor_name, source = sys.argv[1:]
def decode() -> list[np.ndarray]:
    """Read real synthetic pixels before and after process logging setup."""
    with av.open(source) as container:
        return [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
expected = decode()
def extractor(**options: object) -> object:
    """Reproduce the dependency's logging mutation without loading weights."""
    # Reproduce torchvision's import-time process-global side effect.
    av.logging.set_level(av.logging.ERROR)
    return object()
sys.modules[f'dap.annotations.{pipeline}.model'] = SimpleNamespace(**{extractor_name: extractor})
node = VisualFeatureAnnotator()
node.pipeline = pipeline
node.setup({'model':'fixture','model_revision':'pin','patch_vq_model':'vq',
            'patch_vq_revision':'vq-pin','input_size':224})
with av.logging.Capture(local=False) as captured:
    try:
        av.open(BytesIO(b'not-an-mp4'), format='mp4')
    except av.error.InvalidDataError as error:
        exception_type = type(error).__name__
        has_python_log = error.log is not None
    else:
        raise AssertionError('Invalid media must fail')
actual = decode()
assert len(expected) == len(actual)
assert all(np.array_equal(a,b) for a,b in zip(expected,actual))
node.close()
sys.stdout.write(json.dumps({'exception_type':exception_type,'captured':len(captured),
    'has_python_log':has_python_log,'frames':len(actual)})+'\\n')
'''
    source = next((lerobot_root / 'videos').rglob('*.mp4'))
    result = subprocess.run([sys.executable, '-c', code, pipeline, extractor_name, str(source)],
                            check=True, capture_output=True, text=True, timeout=30)
    observed = json.loads(result.stdout)
    assert observed['exception_type'] == 'InvalidDataError'
    assert observed['captured'] == 0 and not observed['has_python_log']
    assert observed['frames'] > 0
    assert 'moov atom not found' in result.stderr
