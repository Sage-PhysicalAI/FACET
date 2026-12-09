"""Depth feature paths, without dataset publication."""
from __future__ import annotations

from pathlib import Path
from dap.registry import camera_feature_key

OUTPUT_SCHEMA_VERSION = 1
RESIZE_POLICY = "source_size_bilinear_metric"


def video_output_path(relative_video: Path, camera: str) -> Path:
    """Preserve the source shard path while replacing its camera feature namespace."""
    return Path(relative_video.as_posix().replace(camera, camera_feature_key(camera, "depth"), 1))
