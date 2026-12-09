"""LeRobot mappings, episode boundaries, publication and workflow integration."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.flow_helpers import RecordingBackend, mapped_index, read_visualization_video
from dap.annotations.optical_flow.backend import process_shard
from dap.annotations.optical_flow.jobs import ShardJob
from dap.annotations.optical_flow.encoding import (DEFAULT_FLOW_CAP, encoding_settings, flow_output_size,
                                                   source_pixel_scales, visualize_flow)
from dap.annotations.optical_flow.schema import flow_feature_info

SETTINGS = dict(model="test-model",
                encoding=encoding_settings(DEFAULT_FLOW_CAP))
FLOW_KEY = "observation.optical_flow.top_left_camera"


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_shard_alignment_and_native_layout(shard: ShardJob, batch_size: int) -> None:
    """Preserve source geometry, selected-frame order, and episode boundaries."""
    assert [job.start_frame for job in shard.episodes] == [0, 3, 5]
    assert shard.episode_indices == (0, 1, 2)
    assert shard.total_frames == 6
    assert shard.video_relative == Path(f"videos/{FLOW_KEY}/chunk-001/file-007.mp4")
    backend = RecordingBackend()
    process_shard(shard, backend, batch_size=batch_size)
    assert len(backend.pairs) == 3  # 2 + 1 + 0, never the two episode transitions
    assert all(b-a < 50 for a,b in backend.pairs)
    assert backend.pairs[-1][0] > 180  # episode 1 pairs use its own video frames

    decoded = read_visualization_video(shard.output / shard.video_relative)
    assert decoded.shape == (6, 24, 32, 3)  # source resolution and temporal alignment
    sentinel_frames, flow_frames = [0, 3, 5], [1, 2, 4]
    assert decoded[sentinel_frames].max() <= 3
    assert decoded[flow_frames].max() > 3

    feature = flow_feature_info(shard, SETTINGS)
    assert feature["dtype"] == "video"
    assert feature["info"]["is_optical_flow"] and feature["info"]["video.pix_fmt"] == "yuv420p"
    assert feature["info"]["flow.recoverable_displacements"] is False
    assert "flow.dequantization" not in feature["info"]
    assert feature["info"]["video.preset"] == "medium"


def test_truncated_video_is_not_published(shard: ShardJob) -> None:
    """Reject incomplete source videos without publishing partial output."""
    longer = shard.episodes[:2] + (replace(shard.episodes[2], length=3),)
    job = ShardJob(longer)
    with pytest.raises(RuntimeError, match="Video ended"):
        process_shard(job, RecordingBackend(), 2)
    assert not (job.output / job.video_relative).exists()
    assert not list(job.output.rglob("*.tmp*"))


def test_shard_contiguity_required(shard: ShardJob) -> None:
    """Reject discontinuous intervals for full-file processing."""
    with pytest.raises(ValueError, match="contiguous"):
        ShardJob((shard.episodes[0], shard.episodes[2]))
    with pytest.raises(ValueError, match="start at frame 0"):
        ShardJob(shard.episodes[1:])


def test_partial_flow_skips_gaps_and_resets_each_episode(shard: ShardJob) -> None:
    """Disjoint selections encode only selected intervals, including singleton tails."""
    selected = ShardJob((shard.episodes[0], shard.episodes[2]), is_partial=True)
    backend = RecordingBackend()
    path = process_shard(selected, backend, 8)
    decoded = read_visualization_video(path)
    assert decoded.shape == (4, 24, 32, 3)
    assert len(backend.pairs) == 2
    assert decoded[[0, 3]].max() <= 3
    assert decoded[1:3].max() > 3


def test_flow_existing_output_is_not_overwritten(shard: ShardJob) -> None:
    """Both full-file and selected runs retain an existing result verbatim."""
    target = shard.output / shard.video_relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        process_shard(shard, RecordingBackend(), 8)
    assert target.read_bytes() == b"existing"


def test_failure_never_publishes_video(shard: ShardJob) -> None:
    """Prediction errors cannot leave a successful output file."""
    class BrokenBackend:
        """Fail at the model boundary."""

        def predict(self, sequence: list[np.ndarray]) -> np.ndarray:
            """Raise a deterministic model failure."""
            raise RuntimeError("inference failed")
    with pytest.raises(RuntimeError, match="inference failed"):
        process_shard(shard, BrokenBackend(), 2)
    assert not (shard.output / shard.video_relative).exists()
    assert not list(shard.output.rglob("*.tmp*"))


def test_rejects_index_mismatch(shard: ShardJob) -> None:
    """Source index validation catches shuffled frame indices."""
    path = shard.episodes[0].data
    table = pq.ParquetFile(path).read()
    table = table.set_column(table.column_names.index('frame_index'), 'frame_index', pa.array([0,2,1,0,1,0]))
    pq.write_table(table,path)
    with pytest.raises(ValueError, match="mapping mismatch"):
        mapped_index(shard.episodes[0])


@pytest.mark.parametrize("source, expected", [((1920, 1200), (504, 322)),
    ((640, 480), (504, 378)), ((720, 1280), (280, 504)), ((32, 24), (504, 378))])
def test_depth_aligned_output_size(source: tuple[int, int], expected: tuple[int, int]) -> None:
    """Match the colleague branch's long-side resize and nearest patch rounding."""
    assert flow_output_size(*source) == expected


@pytest.mark.parametrize("source", [(0, 480), (640, -1)])
def test_output_size_rejects_invalid_dimensions(source: tuple[int, int]) -> None:
    """Invalid external metadata cannot generate a processed grid."""
    with pytest.raises(ValueError, match="positive"):
        flow_output_size(*source)


def test_source_pixel_scales_are_axis_specific() -> None:
    """Patch rounding introduces different horizontal and vertical factors."""
    assert source_pixel_scales(1920, 1200, 504, 322) == (1920 / 504, 1200 / 322)


def test_flow_source_units_are_scaled_before_visualization(shard: ShardJob) -> None:
    """Real vector resizing and coloring use signed source-pixel displacement per axis."""
    writer = cv2.VideoWriter(str(shard.video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (192, 120))
    assert writer.isOpened()
    for value in (10, 30, 50, 190, 220, 240):
        writer.write(np.full((120, 192, 3), value, dtype=np.uint8))
    writer.release()
    job = ShardJob(tuple(replace(episode, width=192, height=120) for episode in shard.episodes))

    class Backend:
        """Emit distinct signed components and a displacement requiring clipping."""

        def predict(self, frames: list[np.ndarray]) -> np.ndarray:
            """Verify actual inference grid and emit deterministic grid-pixel flow."""
            assert all(frame.shape == (322, 504, 3) for frame in frames)
            flow = np.broadcast_to(np.array([200., -300.], dtype=np.float32),
                                   (len(frames) - 1, 322, 504, 2)).copy()
            flow[:, 0, 0] = [1000., -1000.]
            return flow

    path = process_shard(job, Backend(), 2)
    decoded = read_visualization_video(path)
    assert decoded.shape == (6, 120, 192, 3)
    expected_vectors = np.broadcast_to(np.array([200 * 192 / 504, -300 * 120 / 322], np.float32),
                                      (1, 322, 504, 2)).copy()
    expected = visualize_flow(expected_vectors, 192, 120, DEFAULT_FLOW_CAP)[0]
    # Compare a uniform interior region; H.264 chroma subsampling changes boundaries.
    np.testing.assert_allclose(decoded[1, 20:-20, 20:-20].mean(axis=(0, 1)),
                               expected[20:-20, 20:-20].mean(axis=(0, 1)), atol=5)
    feature = flow_feature_info(job, SETTINGS)
    assert feature["shape"] == [120, 192, 3]
    assert feature["info"]["flow.units"] == "source_pixels"
    assert feature["info"]["flow.scale_x"] == 192 / 504
    assert feature["info"]["flow.scale_y"] == 120 / 322


@pytest.mark.parametrize("flow_cap", [0., -1., float('inf'), float('nan')])
def test_encoding_settings_reject_invalid_cap(flow_cap: float) -> None:
    """Nonfinite or nonpositive ranges cannot define a valid persisted quantizer."""
    with pytest.raises(ValueError, match="finite and positive"):
        encoding_settings(flow_cap)


def test_source_pixel_scales_reject_invalid_grid() -> None:
    """Invalid output geometry cannot silently produce a displacement scale."""
    with pytest.raises(ValueError, match="positive"):
        source_pixel_scales(640, 480, 0, 378)
