"""Validate an assembled clip table before it is delivered."""
from __future__ import annotations

from pathlib import Path

from dap.annotations.clip.config import validate_clip_input_size
from dap.annotations.visual_features.qc import validate_output_file


def validate_output(path: Path) -> None:
    """Reject tables whose rows or token geometry violate the model's output contract."""
    validate_output_file(path, pipeline_name="clip", validate_input_size=validate_clip_input_size)
