"""Normal visualization in the OpenCV camera coordinate convention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


@dataclass(frozen=True)
class Intrinsics:
    """Camera intrinsics used for camera-facing normal orientation."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_focal(cls, focal: float, width: int, height: int) -> "Intrinsics":
        """Use the specified focal length and the image center."""
        return cls(fx=float(focal), fy=float(focal), cx=width / 2.0, cy=height / 2.0)


def normalize(normals: np.ndarray) -> np.ndarray:
    """Normalize vectors, leaving invalid or near-zero vectors at zero."""
    normals = np.nan_to_num(
        normals.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0
    )
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    out = normals / np.maximum(norm, EPS)
    out[np.broadcast_to(norm <= EPS, out.shape)] = 0.0
    return out


def normal_to_rgb(normals: np.ndarray) -> np.ndarray:
    """Map unit normals from [-1, 1] to uint8 RGB without changing the axes."""
    vis = (normalize(normals) + 1.0) * 0.5
    return np.clip(vis * 255.0, 0, 255).astype(np.uint8)
