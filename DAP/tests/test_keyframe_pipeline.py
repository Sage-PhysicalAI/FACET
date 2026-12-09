"""CPU regressions: pytest tests/test_keyframe_pipeline.py -q."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


from dap.annotations.keyframe.episode import EpisodeInput
from dap.annotations.keyframe.video import EpisodeVideo

CAMERAS = (
    "observation.images.top_left",
    "observation.images.top_right",
    "observation.images.wrist",
)


def make_dataset(
    root: Path, *, shared_video: bool = False, task_index_name: str | None = None
) -> Path:
    """Write two real episodes whose data and video shard numbers differ."""
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    tasks = pd.DataFrame(
        {"task_index": [0]}, index=pd.Index(["put cup on table"], name=task_index_name)
    )
    tasks.to_parquet(root / "meta/tasks.parquet")
    rows = [
        {
            "timestamp": frame / 30,
            "frame_index": frame,
            "episode_index": episode,
            "index": episode * 24 + frame,
            "task_index": 0,
            "observation.state": [0.0, 1.0],
        }
        for episode in range(2)
        for frame in range(24)
    ]
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"huggingface": json.dumps(
                {"info": {"features": {"old_source_column": {"dtype": "float32"}}}}
            ).encode(),
        }
    )
    pq.write_table(table, root / "data/chunk-000/file-007.parquet")
    episodes = [
        {
            "episode_index": ep,
            "length": 24,
            "tasks": [0],
            "dataset_from_index": ep * 24,
            "dataset_to_index": (ep + 1) * 24,
            "data/chunk_index": 0,
            "data/file_index": 7,
        }
        for ep in range(2)
    ]
    for camera in CAMERAS:
        directory = root / "videos" / camera / "chunk-000"
        directory.mkdir(parents=True)
        for shard in range(1 if shared_video else 2):
            writer = cv2.VideoWriter(
                str(directory / f"file-{shard:03d}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30,
                (64, 48),
            )
            assert writer.isOpened()
            for ep in range(2) if shared_video else [shard]:
                for frame in range(24):
                    writer.write(
                        np.full((48, 64, 3), ep * 100 + frame * 2, dtype=np.uint8)
                    )
            writer.release()
        for ep, metadata in enumerate(episodes):
            metadata.update(
                {
                    f"videos/{camera}/chunk_index": 0,
                    f"videos/{camera}/file_index": 0 if shared_video else ep,
                    f"videos/{camera}/from_timestamp": ep * 24 / 30
                    if shared_video
                    else 0.0,
                    f"videos/{camera}/to_timestamp": (ep + 1) * 24 / 30
                    if shared_video
                    else 24 / 30,
                }
            )
    pq.write_table(
        pa.Table.from_pylist(episodes),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_frames": 48,
        "total_episodes": 2,
        "total_tasks": 1,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            camera: {"dtype": "video", "shape": [48, 64, 3]} for camera in CAMERAS
        },
    }
    info["features"]["observation.state"] = {"dtype": "float32", "shape": [2]}
    (root / "meta/info.json").write_text(json.dumps(info))
    return root


def episode_input(root: Path, index: int = 0) -> EpisodeInput:
    """Use the production planner's mappings to construct keyframe work."""
    from dap.lerobot.reader import read_dataset
    from dap.storage.objects import ObjectStore

    info = json.loads((root / "meta/info.json").read_text())
    layout = read_dataset(ObjectStore(str(root)), info)
    return EpisodeInput.from_work({"local_source": str(root), "camera": CAMERAS[0], "info": info,
                                   "episodes": [layout["episodes"][index]]})


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Provide a schema-named LeRobot root without accessing production data."""
    return make_dataset(tmp_path / "input/ABC/train/task/schema=one")






@pytest.mark.parametrize("index_name", [None, "task_name", "task"])
def test_official_pandas_task_indices(tmp_path: Path, index_name: str | None) -> None:
    """Named and unnamed official pandas indices restore the instruction."""
    root = make_dataset(tmp_path / "dataset", task_index_name=index_name)
    assert episode_input(root).instruction == "put cup on table"


def test_explicit_and_missing_task_text(dataset: Path) -> None:
    """Support the former explicit-column format and reject malformed tables."""
    path = dataset / "meta/tasks.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": "explicit task"}]), path
    )
    assert episode_input(dataset).instruction == "explicit task"
    pq.write_table(pa.Table.from_pylist([{"task_index": 0}]), path)
    with pytest.raises(ValueError, match="missing task text"):
        episode_input(dataset)


def test_episode_offset_refinement_and_resize(tmp_path: Path) -> None:
    """Re-seeking for refinement stays inside the correct episode of a shared MP4."""
    root = make_dataset(tmp_path / "dataset", shared_video=True)
    source = episode_input(root, 1)
    with source.frame_source(32) as video:
        assert video[15].mean() == pytest.approx(130, abs=5)
        assert video[0].mean() == pytest.approx(100, abs=5)
        with pytest.raises(IndexError):
            video[24]

def test_video_errors_release_decoder(dataset: Path, tmp_path: Path) -> None:
    """Missing/truncated streams fail explicitly and close their handles."""
    with pytest.raises(RuntimeError, match="cannot open"):
        with EpisodeVideo(tmp_path / "missing.mp4", 10, 0):
            pass
    source = dataset / "videos" / CAMERAS[0] / "chunk-000/file-000.mp4"
    video = EpisodeVideo(source, 100, 0)
    with pytest.raises(RuntimeError, match="video ended"):
        with video:
            video[99]
    assert video.capture is None
