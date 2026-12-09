"""Node-owned annotation schema and feature metadata."""
from __future__ import annotations

from typing import Any

import pyarrow as pa


def feature_arrow_type() -> pa.DataType:
    """Return the node's published Arrow annotation type."""
    bbox_type = pa.list_(pa.field("item", pa.float32(), nullable=False), 4)
    element = pa.struct(
        [
            pa.field("track_id", pa.int64(), nullable=False),
            pa.field("category_id", pa.int32(), nullable=True),
            pa.field("category", pa.string(), nullable=False),
            pa.field("raw_prompt", pa.string(), nullable=False),
            pa.field("bbox_xyxy_norm", bbox_type, nullable=False),
            pa.field("area", pa.int32(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
            pa.field("mask_height", pa.int32(), nullable=False),
            pa.field("mask_width", pa.int32(), nullable=False),
            pa.field("mask_rle", pa.binary(), nullable=False),
            pa.field("visible", pa.bool_(), nullable=False),
        ]
    )
    return pa.list_(pa.field("item", element, nullable=False))


def feature_info() -> dict[str, Any]:
    """Describe persisted fields, units and missing-value semantics."""
    return {
        "dtype": "list<struct>",
        "shape": [-1],
        "names": [
            "track_id", "category_id", "category", "raw_prompt",
            "bbox_xyxy_norm", "area", "score", "mask_height", "mask_width",
            "mask_rle", "visible",
        ],
        "info": {
            "encoding": "arrow_list_struct",
            "schema": "sam31_multiplex_instance_segmentation",
            "tracker": "SAM 3.1 native multiplex video tracking",
            "bbox_xyxy_norm": "normalized float32 xyxy in [0,1], half-open source bounds",
            "track_id": "canonical int64 stable within an episode; join with episode_index and camera feature",
            "category_id": "nullable; unset because no dataset-global ontology was supplied",
            "category": "VLM inventory name passed through without semantic normalization",
            "raw_prompt": "original VLM noun phrase retained for audit",
            "mask_encoding": "COCO compressed RLE bytes over a column-major binary mask",
            "mask_decode": "pycocotools.mask.decode({'size':[mask_height,mask_width],'counts':mask_rle})",
            "empty_frame": "empty list; null is reserved for unavailable annotation",
        },
    }
