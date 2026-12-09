"""Preserve episode-local DA3 windows while emitting reusable video segments."""

from __future__ import annotations

import threading

from itertools import islice
from pathlib import Path
from typing import Any

from dap.contracts import ArtifactWriter
from dap.media.video import frames, probe


class DepthAnnotator:
    """Retain DA3 weights and reset all temporal state at each episode boundary."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Share the model while keeping window/fusion state in each call."""
        self.inference_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Load the existing validated backend on the runtime's logical GPU zero."""
        from dap.annotations.depth import inference as core

        self.core = core
        self.backend = core.load_backend()
        self.model = self.backend.initialize_gpu_worker(0, "Ray episode worker")

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Fuse episode windows continuously and split encoding at source file boundaries."""
        import cv2

        from dap.media.encoding import Gray12Encoder

        if len(work["episodes"]) != 1:
            raise ValueError("Depth annotation requires exactly one episode")
        episode = work["episodes"][0]
        spans = episode["videos"][work["camera"]]
        height, width, _ = work["info"]["features"][work["camera"]]["shape"]
        inference_width, inference_height = self.backend.depth_output_size(width, height)
        output_width, output_height = width, height
        source = frames(Path(work["local_source"]), spans)
        segment_index = 0
        in_segment = 0
        encoder: Gray12Encoder | None = None
        results: list[dict[str, Any]] = []

        def emit(depths: Any) -> None:
            """Encode fused depths without changing window state when a file changes."""
            nonlocal encoder, segment_index, in_segment
            for depth in depths:
                span = spans[segment_index]
                relative = f"segments/{episode['episode_index']:08d}-{segment_index:04d}.mp4"
                path = output.path(relative)
                if encoder is None:
                    encoder = Gray12Encoder(path, output_width, output_height, float(work["info"]["fps"]))
                if depth.shape != (output_height, output_width):
                    depth = cv2.resize(depth, (output_width, output_height), interpolation=cv2.INTER_LINEAR)
                code = self.backend.quantize_metric_depth(depth)
                encoder.write(code[None])
                in_segment += 1
                if in_segment == span["stop"] - span["start"]:
                    encoder.close()
                    encoder = None
                    details = probe(path)
                    if details["frames"] != in_segment or (details["height"], details["width"]) != (output_height, output_width):
                        raise ValueError("Depth segment validation failed")
                    results.append({"path": relative, "logical_path": f"depth/{work['dataset_key']}/_segments/{work['unit_id']}/{segment_index}.mp4",
                                    "quality_status": "passed", "metadata": {"kind": "depth_segment", "source_video": span["path"],
                                    "start": span["start"], "stop": span["stop"], "camera": work["camera"], "episode": episode["episode_index"],
                                    "video_info": details}})
                    segment_index += 1
                    in_segment = 0

        try:
            self.core.process_one_episode(self.model, self.core.EpisodeSpan(episode["episode_index"], 0, episode["length"]),
                                          lambda count: list(islice(source, count)), emit, inference_height, inference_width,
                                          Path(work["local_source"]), 0,
                                          **({'inference_lock': self.inference_lock} if work.get('_episode_overlap') else {}))
            if segment_index != len(spans) or in_segment:
                raise ValueError("Depth episode did not complete all mapped spans")
            return results
        finally:
            source.close()
            if encoder is not None:
                encoder.abort()

    def close(self) -> None:
        """Release the retained model before the runtime exits."""
        self.model = None
