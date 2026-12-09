"""Mask encoding, normal visualization, dataset discovery and robot contracts."""

from pathlib import Path

import numpy as np
import pytest

from dap.annotations.instance_segmentation.coco_rle import decode_mask, encode_mask, uncompressed_counts
from dap.annotations.normal.normal_ops import normal_to_rgb, normalize
from dap.lerobot.discovery import discover
from dap.storage.objects import ObjectStore


@pytest.mark.parametrize("values", [
    [[0]], [[1]], [[0, 1, 0]], [[1], [0], [1]], [[1, 0], [0, 1]], [[0, 0, 1], [1, 1, 0]],
])
def test_tracking_masks_roundtrip_column_major(values: list[list[int]]) -> None:
    """RLE preserves shape, asymmetric masks and COCO column-major ordering."""
    mask = np.asarray(values, dtype=np.uint8)
    counts = uncompressed_counts(mask)
    assert sum(counts) == mask.size
    np.testing.assert_array_equal(decode_mask(encode_mask(mask), *mask.shape), mask)
    if values == [[1, 0], [0, 1]]:
        assert counts == [0, 1, 2, 1]


@pytest.mark.parametrize("vector,expected", [([0, 0, 1], [127, 127, 255]), ([0, 0, -1], [127, 127, 0]),
                                           ([0, 0, 0], [127, 127, 127]), ([float("nan"), 0, 0], [127, 127, 127])])
def test_normal_orientation_and_invalid_pixels(vector: list[float], expected: list[int]) -> None:
    """Normal visualization preserves camera axes and handles invalid vectors."""
    source = np.asarray(vector, dtype=np.float32).reshape(1, 1, 3)
    original = source.copy()
    assert normal_to_rgb(source)[0, 0].tolist() == expected
    assert np.isfinite(normalize(source)).all()
    np.testing.assert_array_equal(source, original)


@pytest.mark.parametrize("scan", ["", "ABC-130K-v3", "ABC-130K-v3/train"])
def test_calibration_preserves_abc_namespace(tmp_path: Path, scan: str) -> None:
    """A narrower scan retains the identity relative to the YAML collection root."""
    dataset = tmp_path / "ABC-130K-v3/train/task/schema=one"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text('{"codebase_version":"v3.0"}')
    found = discover(ObjectStore(str(tmp_path)), scan)
    assert [item["key"] for item in found] == ["ABC-130K-v3/train/task/schema=one"]
