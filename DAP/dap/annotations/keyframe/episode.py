#!/usr/bin/env python3
"""Native Keyframe episode input and source-aligned review output."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dap.annotations.keyframe.video import EpisodeVideo



@dataclass
class EpisodeInput:
    """One planned episode with keyframe-specific instruction and state access."""

    root: Path
    camera_key: str
    fps: float
    episode: dict[str, Any]
    instruction: str
    tasks: dict[int, str]

    @classmethod
    def from_work(cls, work: dict[str, Any]) -> EpisodeInput:
        """Consume controller mappings, reading only the task-text sidecar."""
        from dap.lerobot.reader import read_tasks

        episode = work["episodes"][0]
        camera = work["camera"]
        if len(episode["data_spans"]) != 1 or len(episode["videos"][camera]) != 1:
            raise ValueError("Keyframe requires one data/video span per episode")
        root = Path(work["local_source"])
        tasks = read_tasks(root) if (root / "meta/tasks.parquet").exists() else {}
        row = episode["metadata_row"]
        task_ids = row.get("task_index", row.get("tasks", []))
        task_ids = task_ids if isinstance(task_ids, list) else [task_ids]
        parts = [task if isinstance(task, str) and not task.isdigit()
                 else tasks.get(int(task), str(task)) for task in task_ids if task is not None]
        return cls(root, camera, float(work["info"]["fps"]), episode, "; ".join(parts), tasks)

    def states(self, state_key: str) -> list[list[float] | None]:
        """Read optional state vectors with shared alignment and local time checks."""
        from dap.lerobot.reader import read_episode_index

        table = read_episode_index(self.root, self.episode, optional_columns=(state_key,))
        for index, row in enumerate(table.to_pylist()):
            if abs(float(row["timestamp"]) - index / self.fps) > max(1e-4, .01 / self.fps):
                raise ValueError(f"episode {self.episode['episode_index']}: timestamp disagrees with frame_index at {index}")
            if row["task_index"] < 0 or (self.tasks and row["task_index"] not in self.tasks):
                raise ValueError(f"episode {self.episode['episode_index']}: invalid task_index at {index}")
        return table[state_key].to_pylist() if state_key in table.column_names else [None] * table.num_rows

    def frame_source(self, image_max_width: int | None) -> EpisodeVideo:
        """Open the planned physical span with episode-relative frame indexing."""
        span = self.episode["videos"][self.camera_key][0]
        return EpisodeVideo(self.root / span["path"], self.episode["length"], span["start"],
                            image_max_width=image_max_width)






def finish_episode(source: EpisodeInput, segments: list[dict[str, Any]],
                   sampling: dict[str, Any]) -> dict[str, Any]:
    """Retain source alignment; detailed evidence remains with the model audit files."""
    episode = source.episode
    video = episode["videos"][source.camera_key][0]
    return {"episode_index": episode["episode_index"], "length": episode["length"],
            "fps": source.fps, "instruction": source.instruction,
            "video_from_timestamp": video["start"] / source.fps,
            "source_video": str((source.root / video["path"]).resolve()),
            "camera_key": source.camera_key, "video": video["path"],
            "dataset_from_index": episode["first_index"],
            "dataset_to_index": episode["first_index"] + episode["length"],
            "frame_count": episode["length"], "data_relative": episode["data_spans"][0]["path"],
            "sampling": sampling,
            "review_status": "pending", "review_note": "", "subtasks": segments}
