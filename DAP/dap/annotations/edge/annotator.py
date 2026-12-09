"""Encode one assigned video with a resident SAUGE/MatchED model."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dap.contracts import ArtifactWriter
from dap.media.selection import video_frame_mapping


class EdgeAnnotator:
    """Own one SAUGE/MatchED backend and annotate selected source video spans."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Own the shared device/transfer entry independently of task writers."""
        self.inference_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Translate supported YAML parameters through the existing validated options."""
        from dap.annotations.edge.inference import _backend_options
        from dap.annotations.edge.edge_backends import SaugeMatchedBackend

        self.args = SimpleNamespace(**{key: value for key, value in params.items() if key != "model_revision"})
        self.backend = SaugeMatchedBackend(**_backend_options(self.args))

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Stream masks directly to a validated MP4 at the original video path."""
        from dap.annotations.edge.inference import _annotate_video
        from dap.annotations.edge.frame_source import VideoItem

        relative = work["video_path"]
        mapping = video_frame_mapping(work["episodes"], work["camera"], relative)
        item = VideoItem(str(Path(work["local_source"]) / relative), str(Path(relative).with_suffix("")))
        result = _annotate_video(item, self.args, self.backend, output.root,
                                 frame_ranges=[(span["source_start"], span["source_stop"]) for span in mapping]
                                 if work.get("video_selection") == "selected" else None,
                                 inference_lock=self.inference_lock if work.get('_episode_overlap') else None)
        path = Path(result["output"])
        if result["frames"] != mapping[-1]["output_stop"]:
            raise ValueError("Edge frame count differs from its episode mapping")
        local = path.relative_to(output.root).as_posix()
        logical = f"edge/{work['dataset_key']}/{path.relative_to(output.root / 'edge').as_posix()}"
        report = local + ".selection.json"
        output.path(report).write_text(json.dumps(dict(schema_version=1, source_video=f"{work['dataset_uri']}/{relative}",
            source_frames=result["source_frames"], frames=result["frames"], fps=result["video_info"]["fps"], frame_mapping=mapping)))
        return [{"path": local, "logical_path": logical,
                 "quality_status": "passed", "metadata": {"kind": "video", "schema_version": 1, "camera": work["camera"], "source_video": relative,
                                                           "frame_mapping": mapping,
                                                           "video_info": result["video_info"], "crf": self.args.crf,
                                                           "prediction_seconds": result["prediction_seconds"],
                                                           "processing_seconds": result["processing_seconds"]}},
                {"path": report, "logical_path": logical + ".selection.json", "quality_status": "passed",
                 "metadata": {"kind": "selection_report"}}]

    def close(self) -> None:
        """Release the composite model."""
        self.backend = None
