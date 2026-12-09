"""Adapt the color flow visualization implementation without its GPU scheduler."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from dap.contracts import ArtifactWriter
from dap.media.selection import video_frame_mapping


class OpticalFlowAnnotator:
    """One persistent FreeFlow backend processing full files or selected episodes."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Protect the device path without serializing input or output work."""
        self.inference_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Load a pinned local model on logical GPU zero within Ray's device mask."""
        from dap.annotations.optical_flow.backend import FreeFlowBackend

        if not Path(params["model"]).is_dir():
            raise ValueError("model must be a locally provisioned, pinned snapshot directory")
        self.params = params
        self.backend = FreeFlowBackend(params["model"], "cuda:0")

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Encode one shard with true episode resets and the source-resolution color visualization."""
        from dap.annotations.optical_flow.backend import process_shard
        from dap.annotations.optical_flow.jobs import episode_jobs, group_shard_jobs
        from dap.annotations.optical_flow.encoding import encoding_settings
        from dap.annotations.optical_flow.schema import flow_feature_info

        shards = group_shard_jobs(episode_jobs(work, output.root), is_partial=work.get("video_selection") == "selected")
        if len(shards) != 1:
            raise ValueError("Flow work must contain exactly one physical video")
        shard = shards[0]
        camera = work["camera"]
        path = process_shard(shard, self.backend, self.params["batch_size"], self.params["flow_cap"], self.params["crf"],
                             inference_lock=self.inference_lock if work.get('_episode_overlap') else None)
        relative = path.relative_to(output.root).as_posix()
        mapping = video_frame_mapping(work["episodes"], camera, work["video_path"])
        logical = f"optical_flow/{work['dataset_key']}/{relative}"
        report = relative + ".selection.json"
        output.path(report).write_text(json.dumps(dict(schema_version=1,
            source_video=f"{work['dataset_uri']}/{work['video_path']}", frames=shard.total_frames,
            fps=shard.fps, frame_mapping=mapping,
            feature=flow_feature_info(shard, {"encoding": encoding_settings(self.params["flow_cap"], self.params["crf"])}))))
        return [{"path": relative, "logical_path": logical,
                 "quality_status": "passed", "metadata": {"camera": camera, "source_video": work["video_path"],
                                                           "schema_version": 1, "frame_mapping": mapping,
                                                           "frames": shard.total_frames, "kind": "video"}},
                {"path": report, "logical_path": logical + ".selection.json", "quality_status": "passed",
                 "metadata": {"kind": "selection_report"}}]

    def close(self) -> None:
        """Drop model references; the runtime process owns CUDA cleanup."""
        self.backend = None
