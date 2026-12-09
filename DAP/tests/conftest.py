"""Shared fixtures: a small, real LeRobot dataset used across the test suite."""

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dap.annotations.optical_flow.jobs import ShardJob
from dap.config import resolve_run

CAMERA = "observation.images.top"


@pytest.fixture
def lerobot_root(tmp_path: Path) -> Path:
    """Create two episodes sharing a video but using a different data file ID."""
    root = tmp_path / "input" / "task" / "schema=one"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    video = root / "videos" / CAMERA / "chunk-001/file-007.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    assert writer.isOpened()
    for value in [10, 20, 30, 200, 210, 220]:
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    columns = {
        "timestamp": pa.array([0, .1, .2, 0, .1, .2], type=pa.float32()),
        "frame_index": [0, 1, 2, 0, 1, 2], "episode_index": [0, 0, 0, 1, 1, 1],
        "index": list(range(6)), "task_index": [0] * 6,
    }
    pq.write_table(pa.table(columns), root / "data/chunk-000/file-003.parquet")
    rows = []
    for episode in range(2):
        rows.append({
            "episode_index": episode, "length": 3, "dataset_from_index": episode * 3,
            "dataset_to_index": episode * 3 + 3, "data/chunk_index": 0, "data/file_index": 3,
            f"videos/{CAMERA}/chunk_index": 1, f"videos/{CAMERA}/file_index": 7,
            f"videos/{CAMERA}/from_timestamp": episode * .3,
            f"videos/{CAMERA}/to_timestamp": (episode + 1) * .3,
        })
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    info = {
        "codebase_version": "v3.0", "fps": 10, "total_frames": 6, "total_episodes": 2,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {key: {"dtype": "int64", "shape": [1]} for key in columns},
    }
    info["features"]["timestamp"]["dtype"] = "float32"
    info["features"][CAMERA] = {"dtype": "video", "shape": [24, 32, 3]}
    (root / "meta/info.json").write_text(json.dumps(info))
    return root


@pytest.fixture
def run_yaml(tmp_path: Path, lerobot_root: Path) -> Path:
    """Write a deployable-shaped configuration using isolated local directories."""
    files: dict[str, Any] = {
        "dataset.yaml": {"schema_version": 1, "name": "fixture", "format": "lerobot_v3",
                         "source": {"root_uri": str(tmp_path / "input"), "scan_uri": str(lerobot_root)},
                         "nodes": [{"id": "flow", "config": "flow.yaml"}]},
        "flow.yaml": {"schema_version": 1, "type": "optical_flow", "runtime": "cpu_fixture", "max_workers": 2,
                      "resources": {"num_cpus": 1, "num_gpus": 0},
                      "params": {"model": str(tmp_path / "weights"), "model_revision": "fixture-v1"}},
        "env.yaml": {"schema_version": 1, "ray": {}, "scratch": {"directory": str(tmp_path / "scratch"), "max_task_bytes": 100000000},
                     "runtimes": {"cpu_fixture": {"python": sys.executable, "working_dir": str(Path.cwd()), "identity": "fixture-runtime-v1"}}},
        "run.yaml": {"schema_version": 1, "dataset": "dataset.yaml", "environment": "env.yaml",
                     "output": {"root_uri": str(tmp_path / "results")},
                     "execution": {"max_in_flight": 2, "max_attempts": 2, "task_timeout_seconds": 60}},
    }
    for name, value in files.items():
        (tmp_path / name).write_text(yaml.safe_dump(value, sort_keys=False))
    return tmp_path / "run.yaml"


@pytest.fixture
def run_config(run_yaml: Path) -> dict[str, Any]:
    """Resolve the same public configuration used by the CLI."""
    return resolve_run(run_yaml)


@pytest.fixture
def shard(tmp_path: Path) -> ShardJob:
    """Build the one complete physical-video shard of the synthetic flow dataset."""
    from tests.flow_helpers import flow_shard

    return flow_shard(tmp_path)
