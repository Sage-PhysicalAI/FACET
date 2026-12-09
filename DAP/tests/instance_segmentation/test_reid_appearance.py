"""Frame-level color reuse preserves the original per-mask appearance descriptors."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from dap.annotations.instance_segmentation.coco_rle import encode_mask
from dap.annotations.instance_segmentation.reid.merge_episode_tracks import (
    Detection, Node, appearance_feature, load_appearance,
)


def test_color_reuse_is_exact_and_transforms_frame_once() -> None:
    """Multiple masks and head/tail requests share colors without changing features."""
    frame = np.random.default_rng(42).integers(0, 256, (16, 20, 3), dtype=np.uint8)
    nodes = []
    expected = []
    for index in range(2):
        mask = np.zeros((16, 20), dtype=np.uint8)
        mask[2:14, index * 5:index * 5 + 10] = 1
        record = {'mask_height': 16, 'mask_width': 20, 'mask_rle': encode_mask(mask)}
        expected.append(appearance_feature(frame, record))
        nodes.append(Node(index, 0, 'object', frozenset(), {0: Detection(0, 0, record)}))
    with patch('dap.annotations.instance_segmentation.reid.merge_episode_tracks._appearance_frames',
               return_value=(image for image in [frame])), patch('cv2.cvtColor', wraps=cv2.cvtColor) as convert:
        report = load_appearance(nodes, Path('unused.mp4'), {0: 0}, samples=1)
    assert convert.call_count == 2
    assert report == {'requested_video_frames': 1, 'decoded_targets': 1}
    for node, feature in zip(nodes, expected):
        assert feature is not None
        # The existing median normalization still applies after per-mask extraction.
        normalized = feature / np.linalg.norm(feature)
        np.testing.assert_array_equal(node.head_feature, normalized)
        np.testing.assert_array_equal(node.tail_feature, normalized)
