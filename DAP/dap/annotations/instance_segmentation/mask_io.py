"""Compact mask transport for SAM and the Parquet adapter.

RLE is stored inline in temporary manifests; public Parquet retains binary RLE.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dap.annotations.instance_segmentation.coco_rle import decode_mask, encode_mask


def mask_record(mask: np.ndarray, path: Path, storage: str) -> dict[str, Any]:
    """Serialize a mask without PNG I/O when compact storage is selected."""
    if storage == "rle":
        return {
            "mask_rle": encode_mask(mask).decode("ascii"),
            "mask_height": mask.shape[0],
            "mask_width": mask.shape[1],
        }
    if storage != "png":
        raise ValueError(f"unknown mask storage: {storage}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f"failed to write mask: {path}")
    return {"mask": str(path)}


def detection_mask(detection: dict[str, Any]) -> np.ndarray:
    """Decode compact or historical PNG masks for overlap stitching."""
    if "mask_rle" in detection:
        return decode_mask(detection["mask_rle"], detection["mask_height"],
                           detection["mask_width"]).astype(bool)
    mask = cv2.imread(detection["mask"], cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(detection["mask"])
    return mask > 0
