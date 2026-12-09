"""Instance tracking inputs, results and prompt validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeFrames:
    """A materialized frame interval for one instance-tracking episode."""

    episode_index: int
    row_start: int
    row_stop: int
    frames_dir: Path

    @property
    def frame_count(self) -> int:
        """Return the length of the half-open frame interval."""
        return self.row_stop - self.row_start


@dataclass(frozen=True)
class EpisodeAnnotation:
    """Frame-aligned annotation plus the VLM audit record for one episode."""

    rows: list[list[dict[str, Any]]]
    vlm_task: dict[str, Any] | None = None


def normalized_xyxy(box: Any, width: int, height: int) -> list[float]:
    """Validate a tracker box and scale its half-open bounds to source dimensions."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise RuntimeError(f"bbox must contain four xyxy values, got: {box!r}")
    values = np.asarray(box, dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError(f"bbox contains a non-finite value: {box!r}")
    x1, y1, x2, y2 = values.tolist()
    if x2 < x1 or y2 < y1:
        raise RuntimeError(f"bbox has reversed xyxy bounds: {box!r}")
    normalized = np.asarray(
        [x1 / width, y1 / height, x2 / width, y2 / height],
        dtype=np.float32,
    )
    return np.clip(normalized, 0.0, 1.0).tolist()


def read_sam_prompts(inventory: Path) -> dict[str, Any]:
    """Read the one and only prompt list handed from VLM JSON to SAM."""
    payload = json.loads(inventory.read_text())
    objects = payload.get("objects") if isinstance(payload, dict) else None
    if not isinstance(objects, list):
        raise RuntimeError(f"inventory must contain an objects list: {inventory}")
    if not all(isinstance(item, str) and item.strip() for item in objects):
        raise RuntimeError(f"inventory prompts must be non-empty strings: {inventory}")
    return {"sam_prompts": objects}


