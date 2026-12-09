"""Resolve LeRobot v3 episodes without assuming data/video shard numbers match."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from dap.registry import camera_feature_key


@dataclass(frozen=True)
class EpisodeJob:
    dataset: Path
    output: Path
    camera: str
    episode: int
    video: Path
    data: Path
    start_frame: int
    length: int
    first_index: int
    fps: float
    height: int
    width: int

    @property
    def feature(self) -> str:
        return camera_feature_key(self.camera, "optical_flow")


@dataclass(frozen=True)
class ShardJob:
    """Episodes selected from one source video, encoded as one flow video.

    Frame i of the flow video holds the flow from source frame i-1 to i;
    the first frame of every episode is a zero-flow sentinel, keeping the
    output aligned with selected source frames. Partial selections compact gaps.
    """

    episodes: tuple[EpisodeJob, ...]
    is_partial: bool = False

    def __post_init__(self) -> None:
        """Require ordered non-overlapping selections or complete contiguous files."""
        first = self.episodes[0]
        if not self.is_partial and first.start_frame != 0:
            raise ValueError(f"shard episodes do not start at frame 0: {first.video}")
        cursor = 0
        for job in self.episodes:
            if job.length <= 0 or job.start_frame < cursor or (not self.is_partial and job.start_frame != cursor):
                raise ValueError(
                    f"shard episodes are not contiguous at frame {cursor}: {job.video}")
            cursor = job.start_frame + job.length

    def __getattr__(self, name: str) -> Any:
        """Expose the first episode's shared video geometry and source paths."""
        # dataset/output/camera/video/data/fps/height/width are shard-wide.
        if name.startswith("_") or name == "episodes":  # pickle/copy safety
            raise AttributeError(name)
        return getattr(self.episodes[0], name)

    @property
    def feature(self) -> str:
        return self.episodes[0].feature

    @property
    def total_frames(self) -> int:
        return sum(job.length for job in self.episodes)

    @property
    def episode_indices(self) -> tuple[int, ...]:
        return tuple(job.episode for job in self.episodes)

    @property
    def video_relative(self) -> Path:
        """The output flow video mirrors the source shard's native video path."""
        relative = self.episodes[0].video.relative_to(self.episodes[0].dataset)
        parts = list(relative.parts)
        parts[parts.index("videos") + 1] = self.feature
        return Path(*parts)


def group_shard_jobs(jobs: list[EpisodeJob], *, is_partial: bool = False) -> list[ShardJob]:
    """Group ordered episode jobs into full files or compact selected intervals."""
    grouped: dict[tuple, list[EpisodeJob]] = {}
    for job in jobs:
        grouped.setdefault((job.dataset, job.camera, job.video), []).append(job)
    shards = []
    for members in grouped.values():
        members.sort(key=lambda job: job.start_frame)
        shards.append(ShardJob(tuple(members), is_partial=is_partial))
    return shards


def contained_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe dataset path: {relative}")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return result


def episode_jobs(work: dict[str, Any], output: Path) -> list[EpisodeJob]:
    """Adapt the shared plan to flow's sequential video decoder without scanning."""
    source = Path(work["local_source"])
    camera = work["camera"]
    height, width, _ = work["info"]["features"][camera]["shape"]
    jobs = []
    for episode in work["episodes"]:
        span = episode["videos"][camera][0]
        jobs.append(EpisodeJob(source, output, camera, episode["episode_index"],
                               contained_path(source, span["path"]),
                               contained_path(source, episode["data_spans"][0]["path"]),
                               span["start"], episode["length"], episode["first_index"],
                               float(work["info"]["fps"]), height, width))
    return jobs
