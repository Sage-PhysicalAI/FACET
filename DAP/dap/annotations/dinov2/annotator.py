"""DINOv2 business entry point for the shared frame-feature processor."""

from dap.annotations.visual_features.annotator import VisualFeatureAnnotator


class DinoV2Annotator(VisualFeatureAnnotator):
    """Extract DINOv2 features under its own schema and model identity."""

    pipeline = "dinov2"
