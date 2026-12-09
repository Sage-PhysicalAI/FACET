"""Twenty pre-refactor flow numeric, mapping, isolation and output regressions."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.flow_helpers import mapped_jobs, mapped_index, read_visualization_video
from dap.annotations.optical_flow.backend import process_shard
from dap.annotations.optical_flow.jobs import contained_path, group_shard_jobs


@pytest.mark.parametrize("path", ["../escape", "/absolute", "videos/../../outside"])
def test_dataset_path_cannot_escape(tmp_path: Path, path: str) -> None:
    """Metadata paths cannot redirect reads outside the dataset root."""
    with pytest.raises(ValueError, match="Unsafe"):
        contained_path(tmp_path, path)


@pytest.mark.parametrize("mode", ["reversed", "two_cameras", "gap"])
def test_flow_grouping_obeys_video_and_episode_boundaries(lerobot_root: Path, tmp_path: Path, mode: str) -> None:
    """Grouping sorts episodes, isolates cameras and rejects incomplete shards."""
    jobs = list(mapped_jobs(lerobot_root, tmp_path / "input", tmp_path / "output"))
    if mode == "gap":
        with pytest.raises(ValueError, match="contiguous"):
            group_shard_jobs([jobs[0], replace(jobs[1], start_frame=4)])
        return
    if mode == "two_cameras":
        jobs += [replace(job, camera="observation.images.wrist") for job in jobs]
    shards = group_shard_jobs(reversed(jobs))
    assert len(shards) == (2 if mode == "two_cameras" else 1)
    for shard in shards:
        assert shard.episode_indices == (0, 1) and shard.total_frames == 6
        assert str(shard.video_relative).endswith("chunk-001/file-007.mp4")
        assert shard.data.name == "file-003.parquet"


@pytest.mark.parametrize("mode", ["valid", "frame_order", "global_index", "null"])
def test_flow_index_alignment(lerobot_root: Path, tmp_path: Path, mode: str) -> None:
    """Real Parquet reads preserve source row positions and reject corrupt indices."""
    job = list(mapped_jobs(lerobot_root, tmp_path / "input", tmp_path / "output"))[1]
    if mode != "valid":
        table = pq.ParquetFile(job.data).read()
        name = {"frame_order": "frame_index", "global_index": "index", "null": "task_index"}[mode]
        values = table[name].to_pylist()
        values[3] = None if mode == "null" else 99
        table = table.set_column(table.column_names.index(name), name, pa.array(values, type=table[name].type))
        pq.write_table(table, job.data)
        with pytest.raises(ValueError):
            mapped_index(job)
    else:
        table, positions = mapped_index(job)
        assert positions == [3, 4, 5]
        assert table.take(pa.array(positions))["frame_index"].to_pylist() == [0, 1, 2]


@pytest.mark.parametrize("batch_size", [1, 2, 20, -1])
def test_actual_flow_video_never_bridges_episodes(lerobot_root: Path, tmp_path: Path, batch_size: int) -> None:
    """Use real video codecs and substitute only the GPU predictor."""
    shard = group_shard_jobs(mapped_jobs(lerobot_root, tmp_path / "input", tmp_path / "output"))[0]
    pairs: list[tuple[float, float]] = []

    class Backend:
        """Record temporal adjacency and emit a known constant flow field."""

        def predict(self, frames: list[np.ndarray]) -> np.ndarray:
            """Fail deliberately or provide flow without accessing a model."""
            if batch_size == -1:
                raise RuntimeError("synthetic inference failure")
            pairs.extend((float(a.mean()), float(b.mean())) for a, b in zip(frames, frames[1:]))
            return np.ones((len(frames) - 1, *frames[0].shape[:2], 2), dtype=np.float32)

    if batch_size == -1:
        with pytest.raises(RuntimeError, match="synthetic"):
            process_shard(shard, Backend(), 1)
        assert not (shard.output / shard.video_relative).exists()
        assert not list(shard.output.rglob("*.tmp.mp4"))
    else:
        path = process_shard(shard, Backend(), batch_size)
        output = read_visualization_video(path)
        assert output.shape == (6, 24, 32, 3)
        assert len(pairs) == 4 and all(abs(b - a) < 50 for a, b in pairs)
        assert output[[0, 3]].max() <= 3
        assert output[[1, 2, 4, 5]].max() > 3
