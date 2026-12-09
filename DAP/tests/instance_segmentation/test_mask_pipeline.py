"""Bounded asynchronous mask encoding preserves predictor output snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import numpy as np
import pytest

from dap.annotations.instance_segmentation.tracking import sam


class Predictor:
    """Reuse a mutable output buffer like a streaming model implementation."""

    def __init__(self) -> None:
        """Allocate one mask buffer and record session cleanup."""
        self.mask = np.zeros((1, 8, 8), dtype=bool)
        self.is_closed = False

    def output(self, frame: int) -> dict[str, Any]:
        """Change mask geometry without replacing its backing array."""
        self.mask.fill(False)
        self.mask[0, :2, frame:frame + 2] = True
        return {"out_obj_ids": np.array([1]), "out_binary_masks": self.mask,
                "out_probs": np.array([0.9])}

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Provide deterministic prompt outputs and session lifecycle."""
        if request["type"] == "start_session":
            return {"session_id": "fixture"}
        if request["type"] == "close_session":
            self.is_closed = True
        return {"frame_index": 0, "outputs": self.output(0)}

    def handle_stream_request(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Produce enough frames to exercise queue backpressure."""
        for frame in range(1, 6):
            yield {"frame_index": frame, "outputs": self.output(frame)}


def run_tracker(root: Path, predictor: Predictor) -> Path:
    """Exercise real tracking, geometry and RLE without model inference."""
    frames = root / "frames"
    frames.mkdir()
    for frame in range(6):
        (frames / f"{frame:06d}.jpg").touch()
    prompts = root / "prompts.json"
    prompts.write_text(json.dumps(["cup"]))
    output = root / "output"
    sam.main(["--frames_dir", str(frames), "--object_list", str(prompts), "--out_dir", str(output),
              "--sam3_ckpt", "fixture", "--bpe_path", "fixture", "--min_area", "1",
              "--seed_search_frames", "0", "--min_duration_sec", "0", "--mask_storage", "rle"],
             predictor_factory=lambda **kwargs: predictor)
    return output / "instance_mask_manifest.json"


def test_streaming_masks_retain_frame_geometry(tmp_path: Path) -> None:
    """Later GPU outputs cannot mutate masks queued for CPU encoding."""
    predictor = Predictor()
    result = json.loads(run_tracker(tmp_path, predictor).read_text())
    detections = result["objects"][0]["instances"][0]["detections"]
    assert len(detections) == 6
    for frame, detection in enumerate(detections):
        assert detection["box"] == [float(frame), 0., float(frame + 2), 2.]
        assert detection["area"] == 4
        assert detection["centroid"] == [frame + .5, .5]
    assert predictor.is_closed


def test_encoding_failure_prevents_success_manifest(tmp_path: Path) -> None:
    """An asynchronous CPU error propagates and still closes the SAM session."""
    predictor = Predictor()
    with patch.object(sam, "mask_record", side_effect=OSError("encoding failed")):
        with pytest.raises(OSError, match="encoding failed"):
            run_tracker(tmp_path, predictor)
    assert predictor.is_closed
    assert not (tmp_path / "output/instance_mask_manifest.json").exists()
