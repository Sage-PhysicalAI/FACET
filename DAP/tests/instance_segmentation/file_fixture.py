"""Substitute inference only while retaining real frame, ReID and storage paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from dap.annotations.instance_segmentation.annotator import InstanceSegmentationAnnotator
from dap.annotations.instance_segmentation.coco_rle import encode_mask
from dap.annotations.instance_segmentation.records import EpisodeAnnotation, EpisodeFrames
from dap.contracts import ArtifactWriter


class InstanceFileFixture(InstanceSegmentationAnnotator):
    """Use deterministic masks with real decoding, serialization and CPU ReID."""

    def setup(self, params: dict[str, Any]) -> None:
        """Keep test parameters without loading SAM or VLM."""
        self.params = params
        self.clients = {}

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Substitute only annotate_episode inside the resident's production adapter."""
        def infer(episode: EpisodeFrames, directory: Path, fps: float, *, client_factory: Any, inventory_path: Path | None = None) -> EpisodeAnnotation:
            """Create finite, source-sized masks for every actual decoded frame."""
            import cv2

            image = cv2.imread(str(episode.frames_dir / "000000.jpg"))
            height, width = image.shape[:2]
            record = {"track_id": 1, "category_id": None, "category": "cup", "raw_prompt": "cup",
                      "bbox_xyxy_norm": [0., 0., 1., 1.], "area": height * width, "score": 1.,
                      "mask_height": height, "mask_width": width, "mask_rle": encode_mask(np.ones((height, width), dtype=np.uint8)),
                      "visible": True}
            import json

            prompts = json.loads(inventory_path.read_text())["objects"] if inventory_path is not None else ["cup"]
            is_empty = self.params.get("fixture_empty", False) or not prompts
            values = [[] for _ in range(episode.frame_count)] if is_empty else [[record] for _ in range(episode.frame_count)]
            if self.params.get("fixture_frame_scores", False) and not is_empty:
                values = [[{**record, "score": (index + 1) / (episode.frame_count + 1)}]
                          for index in range(episode.frame_count)]
            return EpisodeAnnotation(values, {"sam_prompts": prompts})

        with patch("dap.annotations.instance_segmentation.inference.annotate_episode", side_effect=infer):
            return super().annotate(work, output)
