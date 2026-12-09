"""Small adapters from test datasets to the production flow work descriptor."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dap.annotations.optical_flow.encoding import probe_flow_video
from dap.annotations.optical_flow.jobs import EpisodeJob, ShardJob, episode_jobs, group_shard_jobs
from dap.lerobot.reader import INDEX_COLUMNS, read_dataset, read_episode_index

CAMERA = "observation.images.top_left_camera"
from dap.storage.objects import ObjectStore


def mapped_jobs(source: Path, dataset_root: Path, output: Path) -> list[EpisodeJob]:
    """Use the shared metadata reader and production descriptor conversion."""
    info = json.loads((source / 'meta/info.json').read_text())
    layout = read_dataset(ObjectStore(str(source)), info)
    work = {'local_source': str(source), 'info': info, 'episodes': layout['episodes'], 'camera': layout['cameras'][0]}
    return episode_jobs(work, output / 'optical_flow' / source.relative_to(dataset_root))


def mapped_index(job: EpisodeJob) -> tuple[pa.Table, list[int]]:
    """Validate through the common reader and retain original shard positions."""
    episode = {'episode_index': job.episode, 'length': job.length, 'data_spans': [
        {'path': job.data.relative_to(job.dataset).as_posix(), 'start': job.first_index,
         'stop': job.first_index + job.length, 'episode_start': 0}]}
    read_episode_index(job.dataset, episode)
    table = pq.ParquetFile(job.data).read(columns=list(INDEX_COLUMNS))
    return table, pc.indices_nonzero(pc.equal(table['episode_index'], job.episode)).to_pylist()


def read_visualization_video(path: Path) -> np.ndarray:
    """Decode a produced visualization MP4 into RGB uint8 [T, H, W, 3] for round-trip checks."""
    meta = probe_flow_video(path)
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        meta["frames"], meta["height"], meta["width"], 3)


def make_flow_dataset(root: Path) -> Path:
    """Create real videos and index metadata with three isolated episodes."""
    dataset = root / "input/task/schema=test"
    (dataset / "meta/episodes/chunk-000").mkdir(parents=True)
    (dataset / "data/chunk-000").mkdir(parents=True)
    video = dataset / "videos" / CAMERA / "chunk-001/file-007.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    assert writer.isOpened()
    for value in (10, 30, 50, 190, 220, 240):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    columns = dict(timestamp=pa.array([0, .1, .2, 0, .1, 0], type=pa.float32()),
                   frame_index=[0, 1, 2, 0, 1, 0], episode_index=[0, 0, 0, 1, 1, 2],
                   index=list(range(6)), task_index=[0] * 6)
    table = pa.table(columns)
    pq.write_table(table, dataset / "data/chunk-000/file-003.parquet")
    info = dict(codebase_version="v3.0", fps=10, total_frames=6, total_episodes=3,
                data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                features={key:dict(dtype="int64",shape=[1]) for key in columns})
    info["features"]["timestamp"]["dtype"] = "float32"
    info["features"][CAMERA] = dict(dtype="video",shape=[24,32,3])
    (dataset / "meta/info.json").write_text(json.dumps(info))
    rows = []
    for ep, start, length in [(0, 0, 3), (1, 3, 2), (2, 5, 1)]:
        row = {"episode_index":ep, "length":length, "dataset_from_index":start,
               "dataset_to_index":start+length, "data/chunk_index":0, "data/file_index":3}
        for cam in (CAMERA, "observation.images.right_wrist_camera"):
            row.update({f"videos/{cam}/chunk_index":1, f"videos/{cam}/file_index":7,
                        f"videos/{cam}/from_timestamp":start/10,
                        f"videos/{cam}/to_timestamp":(start+length)/10})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), dataset / "meta/episodes/chunk-000/file-000.parquet")
    return dataset


def flow_shard(root: Path) -> ShardJob:
    """Build the one complete physical-video shard of the synthetic three-episode dataset."""
    dataset = make_flow_dataset(root)
    shards = group_shard_jobs(mapped_jobs(dataset, root / "input", root / "output"))
    assert len(shards) == 1
    return shards[0]


class RecordingBackend:
    """Record source adjacency and emit constant grid-pixel vectors."""

    def __init__(self) -> None:
        """Start with an empty sequence of observed frame pairs."""
        self.pairs = []

    def predict(self, sequence: list[np.ndarray]) -> np.ndarray:
        """Emit one vector field per pair while recording temporal adjacency."""
        self.pairs.extend((float(a.mean()), float(b.mean())) for a,b in zip(sequence, sequence[1:]))
        return np.ones((len(sequence)-1, *sequence[0].shape[:2], 2), dtype=np.float32)
