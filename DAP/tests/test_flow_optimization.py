"""Bounded asynchronous writes retain flow values, ordering and failure semantics."""
from pathlib import Path
import subprocess
import threading
from unittest.mock import patch

import numpy as np
import pytest

from dap.annotations.optical_flow.backend import process_shard
from dap.media.encoding import Gray12Encoder
from dap.annotations.optical_flow.encoding import FlowVisualizationEncoder
from tests.flow_helpers import RecordingBackend


def test_inference_overlaps_one_pending_encode(shard) -> None:
    """A blocked encode permits the next prediction, without concurrent writers."""
    writing = threading.Event()
    predicted = threading.Event()
    original = FlowVisualizationEncoder.write
    calls = []

    def slow_write(self: FlowVisualizationEncoder, codes: np.ndarray) -> None:
        """Hold the first write until prediction starts on the main thread."""
        calls.append(threading.get_ident())
        if len(calls) == 1:
            writing.set()
            assert predicted.wait(5), "inference did not overlap the writer"
        original(self, codes)

    class OverlapBackend(RecordingBackend):
        """Record the first prediction during the pending sentinel write."""

        def predict(self, sequence: list[np.ndarray]) -> np.ndarray:
            """Release the encoder only once inference starts."""
            assert writing.wait(5)
            predicted.set()
            return super().predict(sequence)

    with patch.object(FlowVisualizationEncoder, 'write', slow_write):
        result = process_shard(shard, OverlapBackend(), 1)
    assert result.exists()
    assert len(set(calls)) == 1
    assert calls[0] != threading.get_ident()


def test_async_encoder_failure_cleans_partial_output(shard) -> None:
    """Exceptions raised on the writer thread must reach the caller."""
    with patch.object(FlowVisualizationEncoder, 'write', side_effect=BrokenPipeError('encoder failed')):
        with pytest.raises(BrokenPipeError, match='encoder failed'):
            process_shard(shard, RecordingBackend(), 1)
    assert not (shard.output / shard.video_relative).exists()
    assert not list(shard.output.rglob('*.tmp*'))


@pytest.mark.parametrize('preset', ['medium', 'ultrafast'])
def test_encoder_preserves_all_quantized_codes(tmp_path: Path, preset: str) -> None:
    """Both presets losslessly retain 12-bit values, including extremes."""
    codes = np.random.default_rng(4).integers(0, 4096, (5, 24, 64), dtype=np.uint16)
    codes[0, 0, :2] = [0, 4095]
    path = tmp_path / 'flow.mp4'
    encoder = Gray12Encoder(path, 64, 24, 30, preset=preset)
    encoder.write(codes[:2])
    encoder.write(codes[2:])
    encoder.close()
    decoded = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path),
                              '-f', 'rawvideo', '-pix_fmt', 'gray12le', 'pipe:1'],
                             check=True, capture_output=True).stdout
    assert decoded == codes.tobytes()


def test_encoder_rejects_unknown_preset(tmp_path: Path) -> None:
    """Invalid presets fail before launching an encoder."""
    with pytest.raises(ValueError, match='preset'):
        Gray12Encoder(tmp_path / 'invalid.mp4', 64, 24, 30, preset='invalid')
