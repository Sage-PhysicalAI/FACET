from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dfp.diagnostics.dataset import (
    read_row_times,
    read_video_index,
    render_video_path,
)
from dfp.lerobot.meta import EpisodeRow
from dfp.storage.local import LocalStorage

INFO = {
    "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    "chunks_size": 1000,
}


def write_episode_meta(root, table):
    path = root / "meta" / "episodes" / "chunk-000"
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path / "file-000.parquet")


def test_render_video_path_fills_every_field():
    assert render_video_path(INFO["video_path"], "observation.images.top", 0, 3) == (
        "videos/observation.images.top/chunk-000/file-003.mp4"
    )


def test_render_video_path_rejects_a_traversing_key():
    with pytest.raises(ValueError):
        render_video_path(INFO["video_path"], "../escape", 0, 0)


def test_video_index_reads_the_per_key_columns(tmp_path):
    write_episode_meta(
        tmp_path,
        pa.table(
            {
                "episode_index": [0, 1],
                "videos/observation.images.top/chunk_index": [0, 0],
                "videos/observation.images.top/file_index": [0, 1],
                "videos/observation.images.top/from_timestamp": [0.0, 97.5],
                "videos/observation.images.top/to_timestamp": [97.5, 174.5],
            }
        ),
    )
    storage = LocalStorage(str(tmp_path))

    index = read_video_index(storage, INFO, "observation.images.top")

    assert index[1].relpath == ("videos/observation.images.top/chunk-000/file-001.mp4")
    assert index[1].from_timestamp == 97.5
    assert index[1].to_timestamp == 174.5


def test_video_index_raises_on_a_non_integer_episode_index(tmp_path):
    write_episode_meta(tmp_path, pa.table({"episode_index": [float("nan")]}))
    storage = LocalStorage(str(tmp_path))

    with pytest.raises(ValueError, match="episode_index"):
        read_video_index(storage, INFO, "observation.images.top")


def test_video_index_raises_on_a_nan_chunk_index(tmp_path):
    write_episode_meta(
        tmp_path,
        pa.table(
            {
                "episode_index": [0],
                "videos/observation.images.top/chunk_index": [float("nan")],
                "videos/observation.images.top/file_index": [0],
            }
        ),
    )
    storage = LocalStorage(str(tmp_path))

    with pytest.raises(ValueError, match="chunk_index"):
        read_video_index(storage, INFO, "observation.images.top")


def test_video_index_raises_on_an_infinite_file_index(tmp_path):
    write_episode_meta(
        tmp_path,
        pa.table(
            {
                "episode_index": [0],
                "videos/observation.images.top/chunk_index": [0],
                "videos/observation.images.top/file_index": [float("inf")],
            }
        ),
    )
    storage = LocalStorage(str(tmp_path))

    with pytest.raises(ValueError, match="file_index"):
        read_video_index(storage, INFO, "observation.images.top")


def test_video_index_raises_on_a_nan_from_timestamp(tmp_path):
    write_episode_meta(
        tmp_path,
        pa.table(
            {
                "episode_index": [0],
                "videos/observation.images.top/chunk_index": [0],
                "videos/observation.images.top/file_index": [0],
                "videos/observation.images.top/from_timestamp": [float("nan")],
            }
        ),
    )
    storage = LocalStorage(str(tmp_path))

    with pytest.raises(ValueError, match="from_timestamp"):
        read_video_index(storage, INFO, "observation.images.top")


def test_video_index_raises_on_an_infinite_to_timestamp(tmp_path):
    write_episode_meta(
        tmp_path,
        pa.table(
            {
                "episode_index": [0],
                "videos/observation.images.top/chunk_index": [0],
                "videos/observation.images.top/file_index": [0],
                "videos/observation.images.top/to_timestamp": [float("inf")],
            }
        ),
    )
    storage = LocalStorage(str(tmp_path))

    with pytest.raises(ValueError, match="to_timestamp"):
        read_video_index(storage, INFO, "observation.images.top")


def test_video_index_falls_back_to_defaults_when_columns_are_absent(tmp_path):
    write_episode_meta(tmp_path, pa.table({"episode_index": [0, 1]}))
    storage = LocalStorage(str(tmp_path))

    index = read_video_index(storage, INFO, "observation.images.top")

    # chunk = index // chunks_size, file = index % chunks_size, offset 0.
    assert index[1].relpath == ("videos/observation.images.top/chunk-000/file-001.mp4")
    assert index[1].from_timestamp == 0.0
    assert index[1].to_timestamp is None


def test_row_times_prefer_the_timestamp_column(tmp_path):
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "frame_index": [0, 1, 2, 0, 1],
                "episode_index": [0, 0, 0, 1, 1],
                "timestamp": [0.0, 0.5, 1.0, 0.0, 0.5],
            }
        ),
        data / "file-000.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=1,
        chunk_index=0,
        file_index=0,
        dataset_from_index=3,
        dataset_to_index=5,
        length=2,
    )

    times, source = read_row_times(
        storage, "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", row, 30.0
    )

    assert source == "timestamp_column"
    assert times.tolist() == [0.0, 0.5]


def test_row_times_fall_back_to_frame_index_over_fps(tmp_path):
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table({"frame_index": [0, 1, 2], "episode_index": [0, 0, 0]}),
        data / "file-000.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=0,
        chunk_index=0,
        file_index=0,
        dataset_from_index=0,
        dataset_to_index=3,
        length=3,
    )

    times, source = read_row_times(
        storage, "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", row, 30.0
    )

    assert source == "frame_index_over_fps"
    assert times == pytest.approx([0.0, 1 / 30, 2 / 30])


def test_row_times_use_the_global_index_column_when_present(tmp_path):
    # Simulates a data file that is NOT the dataset's first: dataset_from_index
    # and dataset_to_index are dataset-global row offsets, not file-local
    # positions, so a file-local np.arange(len(table)) must not be used to
    # mask them -- that was the exact bug this test pins down.
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "frame_index": [0, 1, 2, 0, 1],
                "index": [1000, 1001, 1002, 1003, 1004],
                "timestamp": [10.0, 10.5, 11.0, 11.5, 12.0],
            }
        ),
        data / "file-001.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=42,
        chunk_index=0,
        file_index=1,
        dataset_from_index=1003,
        dataset_to_index=1005,
        length=2,
    )

    times, source = read_row_times(
        storage, "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", row, 30.0
    )

    assert source == "timestamp_column"
    assert times.tolist() == [11.5, 12.0]


def test_row_times_rejects_a_non_finite_frame_index(tmp_path):
    """A corrupt frame_index must not silently produce a NaN query time.

    Before this fix, this NaN would flow straight into decode_frames as a
    query time, where the cursor stalls on it forever (its advance condition
    is False for NaN) and every later, perfectly good frame is reported as
    unmatched. The timestamp column already gets this validation; frame_index
    is the other row-time source and must get exactly the same guard.
    """
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "frame_index": [0, 1, float("nan")],
                "episode_index": [0, 0, 0],
            }
        ),
        data / "file-000.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=0,
        chunk_index=0,
        file_index=0,
        dataset_from_index=0,
        dataset_to_index=3,
        length=3,
    )

    with pytest.raises(ValueError, match="frame_index"):
        read_row_times(
            storage,
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            row,
            30.0,
        )


def test_row_times_rejects_a_non_monotonic_frame_index(tmp_path):
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "frame_index": [0, 2, 1],
                "episode_index": [0, 0, 0],
            }
        ),
        data / "file-000.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=0,
        chunk_index=0,
        file_index=0,
        dataset_from_index=0,
        dataset_to_index=3,
        length=3,
    )

    with pytest.raises(ValueError, match="frame_index"):
        read_row_times(
            storage,
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            row,
            30.0,
        )


def test_row_times_raises_when_neither_index_nor_episode_index_is_present(tmp_path):
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table({"frame_index": [0, 1, 2]}),
        data / "file-000.parquet",
    )
    storage = LocalStorage(str(tmp_path))
    row = EpisodeRow(
        episode_index=0,
        chunk_index=0,
        file_index=0,
        dataset_from_index=0,
        dataset_to_index=3,
        length=3,
    )

    with pytest.raises(ValueError, match="index"):
        read_row_times(
            storage,
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            row,
            30.0,
        )
