from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig

RgbImage = NDArray[np.uint8]
Float16Array = NDArray[np.float16]


def resolve_inference_device(value: str) -> torch.device:
    """Validate and resolve an inference device."""

    import torch

    device = torch.device(value)

    if device.type not in {"cpu", "cuda"}:
        raise ValueError("inference device must be cpu or cuda")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")

        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {device.index}")

    return device


def validate_rgb_images(images: Sequence[RgbImage]) -> None:
    """Validate decoded uint8 RGB arrays without copying."""

    for index, image in enumerate(images):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image {index} must be a numpy array")
        if image.dtype != np.dtype(np.uint8):
            raise ValueError(f"image {index} must use uint8")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"image {index} must have shape [height, width, 3]")
        if image.shape[0] < 1 or image.shape[1] < 1:
            raise ValueError(f"image {index} dimensions must be positive")
        if not image.flags.c_contiguous:
            raise ValueError(f"image {index} must be C-contiguous")


def resolve_model_revision(
    config: PretrainedConfig,
    requested_revision: str | None,
) -> str:
    """Return the resolved Hub commit or explicit revision."""

    commit_hash = getattr(config, "_commit_hash", None)

    if isinstance(commit_hash, str) and commit_hash.strip():
        return commit_hash

    if requested_revision is not None and requested_revision.strip():
        return requested_revision

    raise RuntimeError(
        "model revision could not be resolved; "
        "set an explicit revision for local checkpoints"
    )


def tensor_to_fp16_numpy(
    value: torch.Tensor,
) -> Float16Array:
    """Move a tensor into contiguous CPU FP16 storage."""

    import torch

    return value.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()


def spatial_pair(
    value: int | Sequence[int],
) -> tuple[int, int]:
    """Normalize a scalar or pair-valued spatial setting."""

    if isinstance(value, int):
        pair = (value, value)
    else:
        pair = tuple(value)

    if len(pair) != 2:
        raise ValueError(f"expected a spatial pair, got: {value}")
    if not all(isinstance(item, int) for item in pair):
        raise TypeError("spatial dimensions must be integers")
    if min(pair) < 1:
        raise ValueError("spatial dimensions must be positive")

    return pair[0], pair[1]
