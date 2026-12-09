"""Build synthetic LeRobot V3 datasets for tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def build_v3_dataset(
    root: Path,
    episodes: list[dict],
    *,
    fps: float = 30.0,
    state_dim: int = 7,
    names: object = "flat",
    files: list[list[int]] | None = None,
) -> None:
    """Build episodes from ``state`` and ``action`` arrays shaped ``[T, D]``.

    ``files`` groups episode indices into data files. By default all episodes
    are written to one file.
    """
    root = Path(root)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    if names == "flat":
        state_names = [f"joint_{i}.pos" for i in range(state_dim - 1)] + ["gripper.pos"]
    elif names == "missing":
        state_names = None
    else:
        state_names = {
            "arm": [f"joint_{i}" for i in range(state_dim - 1)],
            "hand": ["gripper"],
        }
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": [state_dim],
            **({"names": state_names} if state_names else {}),
        },
        "action": {
            "dtype": "float32",
            "shape": [state_dim],
            "names": [f"joint_{i}.pos" for i in range(state_dim - 1)] + ["gripper.pos"],
        },
    }
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": features,
        "data_path": DATA_PATH,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    if files is None:
        files = [[ep["index"] for ep in episodes]]
    ep_by_index = {ep["index"]: ep for ep in episodes}
    rows = {
        "episode_index": [],
        "data/chunk_index": [],
        "data/file_index": [],
        "dataset_from_index": [],
        "dataset_to_index": [],
        "length": [],
    }
    global_index = 0
    for file_i, ep_indices in enumerate(files):
        tables = []
        for ep_i in ep_indices:
            ep = ep_by_index[ep_i]
            T = len(ep["state"])
            tables.append(
                pa.table(
                    {
                        "index": pa.array(
                            range(global_index, global_index + T), pa.int64()
                        ),
                        "episode_index": pa.array([ep_i] * T, pa.int64()),
                        "frame_index": pa.array(range(T), pa.int64()),
                        "observation.state": pa.array(
                            [np.asarray(r, np.float32) for r in ep["state"]],
                            pa.list_(pa.float32(), -1),
                        ),
                        "action": pa.array(
                            [np.asarray(r, np.float32) for r in ep["action"]],
                            pa.list_(pa.float32(), -1),
                        ),
                    }
                )
            )
            rows["episode_index"].append(ep_i)
            rows["data/chunk_index"].append(0)
            rows["data/file_index"].append(file_i)
            rows["dataset_from_index"].append(global_index)
            rows["dataset_to_index"].append(global_index + T)
            rows["length"].append(T)
            global_index += T
        out = root / DATA_PATH.format(chunk_index=0, file_index=file_i)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), out)
    pq.write_table(
        pa.table(rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    tasks = pa.table(
        {
            "task_index": pa.array([0], pa.int64()),
            "task": pa.array(["pick and place"], pa.string()),
        }
    )
    pq.write_table(tasks, root / "meta" / "tasks.parquet")


def simple_episode(index: int, T: int = 60, state_dim: int = 7, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed + index)
    base = np.cumsum(rng.normal(0, 0.01, size=(T, state_dim)), axis=0)
    return {
        "index": index,
        "state": base,
        "action": base + rng.normal(0, 0.002, base.shape),
    }
