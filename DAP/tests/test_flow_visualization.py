"""Color semantics, exact source geometry, and lossy H.264 configuration."""

from pathlib import Path

import numpy as np
import pytest

from dap.annotations.optical_flow.encoding import (
    FlowVisualizationEncoder, encoding_settings, probe_flow_video,
    visualize_flow,
)
from dap.registry import NODES
from tests.flow_helpers import read_visualization_video


def test_direction_and_fixed_magnitude_colors() -> None:
    """Clockwise image-coordinate directions remain distinct across batches."""
    vectors = np.array([[[[128, 0], [0, 128], [-128, 0], [0, -128], [0, 0]]]], np.float32)
    rgb = visualize_flow(vectors, 5, 1, 128)[0, 0]
    np.testing.assert_allclose(rgb, [[255, 0, 0], [128, 255, 0], [0, 255, 255],
                                   [128, 0, 255], [0, 0, 0]], atol=1)
    low = visualize_flow(np.array([[[[8, 0]]]], np.float32), 1, 1, 128)
    assert low[0, 0, 0].tolist() == [64, 0, 0]


def test_resize_vectors_before_mapping_direction() -> None:
    """Opposite neighboring vectors interpolate to zero rather than mixed colors."""
    vectors = np.array([[[[128, 0], [-128, 0]]]], np.float32)
    result = visualize_flow(vectors, 3, 1, 128)
    assert result.shape == (1, 1, 3, 3)
    assert result[0, 0, 1].tolist() == [0, 0, 0]


@pytest.mark.parametrize("width,height,pix_fmt", [(64, 48, "yuv420p"), (63, 47, "yuv444p")])
def test_h264_preserves_exact_geometry(tmp_path: Path, width: int, height: int, pix_fmt: str) -> None:
    """Even and odd dimensions retain frame count and visibly distinct colors."""
    path = tmp_path / "flow.mp4"
    vectors = np.zeros((4, 2, 2, 2), np.float32)
    vectors[1:, ..., 0] = 128
    encoder = FlowVisualizationEncoder(path, width, height, 30, crf=23)
    encoder.write(visualize_flow(vectors, width, height, 128))
    encoder.close()
    assert probe_flow_video(path) == dict(codec_name="h264", pix_fmt=pix_fmt,
                                          width=width, height=height, frames=4)
    decoded = read_visualization_video(path)
    assert decoded[0].max() <= 3
    np.testing.assert_allclose(decoded[1:, 10:-10, 10:-10].mean(axis=(0, 1, 2)),
                               [255, 0, 0], atol=5)


@pytest.mark.parametrize("crf", [-1, 52, True, 23.5])
def test_invalid_crf_rejected(crf: object) -> None:
    """Planning and direct encoding reject invalid quality values."""
    with pytest.raises(ValueError, match="crf"):
        NODES["optical_flow"].validate(dict(model="local", model_revision="fixed", crf=crf))
    with pytest.raises(ValueError, match="crf"):
        encoding_settings(128, crf)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_flow_is_not_rendered(value: float) -> None:
    """Invalid model vectors cannot be silently rendered as usable motion."""
    with pytest.raises(ValueError, match="finite"):
        visualize_flow(np.full((1, 2, 2, 2), value, np.float32), 4, 4, 128)
