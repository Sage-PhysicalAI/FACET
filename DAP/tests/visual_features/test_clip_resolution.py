"""CLIP letterbox geometry regressions."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dap.annotations.visual_features.constants import RESIZE_POLICY
from dap.annotations.visual_features.preprocessing import (
    dinov2_patch_padding_mask,
    prepare_resize_batch,
)
from dap.annotations.visual_features.records import FrameFeatures
from dap.annotations.visual_features.storage.schema import build_feature_schema


def test_224_input_preserves_source_pixels_and_masks_only_full_padding() -> None:
    """224x168 pixels survive unchanged; partially padded patches remain usable."""
    image = np.random.default_rng(0).integers(0, 256, (168, 224, 3), dtype=np.uint8)

    images, plans = prepare_resize_batch((image,), target_size=224, patch_size=16)
    canvas = images[0]
    plan = plans[0]
    mask = dinov2_patch_padding_mask(plan)

    assert canvas.shape == (224, 224, 3)
    np.testing.assert_array_equal(canvas[28:196], image)
    assert not canvas[:28].any()
    assert not canvas[196:].any()
    assert (plan.padding_top, plan.padding_bottom) == (28, 28)
    assert (plan.padding_left, plan.padding_right) == (0, 0)
    assert mask.shape == (14, 14)
    assert int(mask.sum()) == 28
    assert mask[0].all() and mask[-1].all()
    assert not mask[1:-1].any()


def test_clip_448_downscales_640_by_480_without_distortion() -> None:
    """The documented larger-source example retains aspect ratio and full content."""
    image = np.full((480, 640, 3), 127, dtype=np.uint8)

    images, plans = prepare_resize_batch((image,), target_size=448, patch_size=16)

    assert (plans[0].resized_width, plans[0].resized_height) == (448, 336)
    assert (plans[0].padding_top, plans[0].padding_bottom) == (56, 56)
    assert images[0].shape == (448, 448, 3)
    assert np.all(images[0][56:392] == 127)
    assert not images[0][:56].any()
    assert not images[0][392:].any()


def test_clip_224_parquet_retains_feature_dimensions(tmp_path: Path) -> None:
    """The existing Arrow schema persists a 196-code grid and 512 global values."""
    mask = np.zeros((14, 14), dtype=np.bool_)
    mask[[0, -1]] = True
    tokens = np.full((14, 14), 7, dtype=np.uint16)
    tokens[mask] = 8192
    feature = FrameFeatures(
        model_id="fixture-clip", model_revision="fixture-v1",
        input_height=224, input_width=224, resize_policy=RESIZE_POLICY,
        resized_height=168, resized_width=224,
        padding_top=28, padding_bottom=28, padding_left=0, padding_right=0,
        global_feature=np.ones(512, dtype=np.float16),
        patch_vq_model_id="fixture-vq", patch_vq_revision="fixture-v1",
        patch_codebook_size=8192, patch_tokens=tokens,
        padding_codes=np.full(28, 7, dtype=np.uint16),
    )
    schema = build_feature_schema(feature)
    fields = [schema.field(name) for name in ("global_feature", "patch_tokens", "padding_codes")]
    table = pa.Table.from_pylist([{
        "global_feature": feature.global_feature.tolist(),
        "patch_tokens": feature.patch_tokens.ravel().tolist(),
        "padding_codes": feature.padding_codes.tolist(),
    }], schema=pa.schema(fields))
    path = tmp_path / "clip224.parquet"

    pq.write_table(table, path)
    restored = pq.read_table(path)

    assert restored.schema.field("global_feature").type.list_size == 512
    assert restored.schema.field("patch_tokens").type.list_size == 196
    row = restored.to_pylist()[0]
    assert row["patch_tokens"].count(8192) == 28
    assert row["padding_codes"] == [7] * 28
