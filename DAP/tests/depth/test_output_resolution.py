"""Source-resolution depth output and metric-space resampling regressions."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dap.annotations.depth.annotator import DepthAnnotator
from dap.contracts import ArtifactWriter


@pytest.mark.parametrize("source_size,native_size", [
    ((6, 4), (3, 2)),
    ((224, 168), (504, 378)),
    ((640, 480), (504, 378)),
    ((3, 2), (3, 2)),
])
def test_depth_encoding_uses_source_resolution(
    tmp_path: Path, source_size: tuple[int, int], native_size: tuple[int, int],
) -> None:
    """DA3 predictions must be restored before numeric quantization."""
    source_width, source_height = source_size
    native_width, native_height = native_size
    work = {"episodes": [{"episode_index": 0, "length": 1,
             "videos": {"observation.images.top": [{"path": "video.mp4", "start": 0, "stop": 1}]}}],
            "camera": "observation.images.top", "local_source": str(tmp_path),
            "dataset_key": "abc-sim/train", "unit_id": "test-unit",
            "info": {"fps": 30, "features": {"observation.images.top": {
                "shape": [source_height, source_width, 3]}}}}
    depths = np.linspace(1, 6, native_width * native_height, dtype=np.float32).reshape(native_height, native_width)
    quantized_shapes = []
    encoded = []
    inference_shapes = []

    def quantize(depth: np.ndarray) -> np.ndarray:
        """Capture metric depth dimensions at the quantization boundary."""
        assert depth.dtype == np.float32
        quantized_shapes.append(depth.shape)
        return (depth * 100).astype(np.uint16)

    def infer(model: object, span: object, read: object, emit: Callable[[list[np.ndarray]], None], height: int,
              width: int, source: Path, gpu_id: int) -> None:
        """Emit a real small depth array at the native inference resolution."""
        inference_shapes.append((height, width))
        emit([depths])

    class Encoder:
        """Capture the actual numeric frame sent to the video encoder."""

        def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
            """Capture the intended video dimensions."""
            self.shape = (height, width)

        def write(self, codes: np.ndarray) -> None:
            """Retain the encoded codes and their declared shape."""
            encoded.append((self.shape, codes))

        def close(self) -> None:
            """Finish the substituted encoder."""

        def abort(self) -> None:
            """Release the substituted encoder."""

    annotator = DepthAnnotator()
    annotator.backend = SimpleNamespace(depth_output_size=lambda w, h: native_size, quantize_metric_depth=quantize)
    annotator.core = SimpleNamespace(EpisodeSpan=lambda *args: args, process_one_episode=infer)
    annotator.model = object()
    details = {"frames": 1, "height": source_height, "width": source_width, "fps": 30}
    with patch("dap.annotations.depth.annotator.frames", return_value=(item for item in ())), \
         patch("dap.annotations.depth.annotator.probe", return_value=details), \
         patch("dap.media.encoding.Gray12Encoder", Encoder):
        artifacts = annotator.annotate(work, ArtifactWriter(tmp_path / "output"))
    assert inference_shapes == [(native_height, native_width)]
    assert quantized_shapes == [(source_height, source_width)]
    assert encoded[0][0] == (source_height, source_width)
    assert encoded[0][1].shape == (1, source_height, source_width)
    assert encoded[0][1].min() >= 100
    assert encoded[0][1].max() <= 600
    if source_size == (6, 4):
        # Bilinear metric interpolation precedes quantization; depth units do
        # not scale with the image enlargement.
        assert encoded[0][1][0, 1, 1] == 200
    if source_size == native_size:
        np.testing.assert_array_equal(encoded[0][1][0], (depths * 100).astype(np.uint16))
    assert artifacts[0]["metadata"]["video_info"] == details
