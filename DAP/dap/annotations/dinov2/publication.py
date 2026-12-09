"""Validate an assembled dinov2 table before it is delivered."""
from __future__ import annotations

from pathlib import Path

from dap.annotations.dinov2.config import validate_dinov2_input_size
from dap.annotations.visual_features.qc import validate_output_file


def validate_output(path: Path) -> None:
    """Reject tables whose rows or token geometry violate the model's output contract."""
    validate_output_file(path, pipeline_name="dinov2", validate_input_size=validate_dinov2_input_size)
