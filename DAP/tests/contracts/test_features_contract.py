"""Feature sampling, identity and namespace contracts."""


import pytest

from dap.annotations.visual_features.identity import MediaType, make_media_id, make_video_sample_id, normalize_source_relpath
from dap.annotations.visual_features.sampling import build_timestamp_grid
from dap.annotations.visual_features.storage.schema import feature_column_name


@pytest.mark.parametrize("duration,fps,expected", [
    (1, 2, (0,)), (500000, 2, (0,)), (500001, 2, (0, 500000)),
    (1000000, 3, (0, 333333, 666666)), (1000000, 2.5, (0, 400000, 800000)),
    (0, 2, None), (100, 1, None), (100, float("nan"), None),
])
def test_sampling_half_open_time_grid(duration: int, fps: float, expected: tuple[int, ...] | None) -> None:
    """Sampling neither drifts nor includes the episode end timestamp."""
    if expected is None:
        with pytest.raises(ValueError):
            build_timestamp_grid(duration_us=duration, sample_fps=fps)
    else:
        assert build_timestamp_grid(duration_us=duration, sample_fps=fps) == expected


@pytest.mark.parametrize("variant", ["same", "slashes", "unicode", "dataset", "file", "timestamp"])
def test_feature_ids_are_stable_and_source_specific(variant: str) -> None:
    """Equivalent paths share IDs; different data, media or times do not."""
    path = "videos/é.mp4"
    original = make_media_id("dataset", path, MediaType.VIDEO)
    dataset = "another" if variant == "dataset" else "dataset"
    changed_path = {"slashes": "videos\\é.mp4", "unicode": "videos/e\u0301.mp4", "file": "videos/other.mp4"}.get(variant, path)
    other = make_media_id(dataset, changed_path, MediaType.VIDEO)
    left = make_video_sample_id(original, 100)
    right = make_video_sample_id(other, 200 if variant == "timestamp" else 100)
    assert (left == right) is (variant in {"same", "slashes", "unicode"})


@pytest.mark.parametrize("relative", ["../bad", "/absolute", "", "data/../../bad"])
def test_feature_source_paths_reject_unsafe_input(relative: str) -> None:
    """Unsafe source identities are rejected before constructing output paths."""
    with pytest.raises(ValueError):
        normalize_source_relpath(relative)


@pytest.mark.parametrize("pipeline", ["dinov2", "clip"])
def test_feature_namespace_is_pipeline_scoped(pipeline: str) -> None:
    """DINO and CLIP retain distinct feature namespaces."""
    assert feature_column_name("observation.images.top", pipeline_name=pipeline) == f"observation.{pipeline}.top"
