"""CLIP business entry point for the shared frame-feature processor."""

from dap.annotations.visual_features.annotator import VisualFeatureAnnotator


class ClipAnnotator(VisualFeatureAnnotator):
    """Extract CLIP features under its own schema and model identity."""

    pipeline = "clip"
