from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from dap.annotations.visual_features.model_utils import RgbImage, validate_rgb_images

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class PreparedFeatureBatch:
    """CPU-preprocessed feature-model inputs ready for device transfer."""

    pixel_values: torch.Tensor
    resize_plans: tuple[Dinov2ResizePlan, ...]

    def __post_init__(self) -> None:
        """Require a nonempty CPU tensor batch aligned with its resize plans."""

        if self.pixel_values.device.type != "cpu":
            raise ValueError("prepared pixel_values must remain on CPU")
        if self.pixel_values.ndim != 4:
            raise ValueError("prepared pixel_values must have four dimensions")
        if self.pixel_values.shape[0] != len(self.resize_plans):
            raise ValueError("prepared inputs and resize plans must align")
        if not self.resize_plans:
            raise ValueError("prepared batch must not be empty")


@dataclass(frozen=True, slots=True)
class Dinov2ResizePlan:
    """Geometry for aspect-preserving square DINOv2 preprocessing."""

    source_height: int
    source_width: int
    resized_height: int
    resized_width: int
    target_size: int
    patch_size: int
    padding_top: int
    padding_bottom: int
    padding_left: int
    padding_right: int

    def __post_init__(self) -> None:
        """Validate positive dimensions, patch alignment, and consistent padding."""

        positive = {
            "source_height": self.source_height,
            "source_width": self.source_width,
            "resized_height": self.resized_height,
            "resized_width": self.resized_width,
            "target_size": self.target_size,
            "patch_size": self.patch_size,
        }
        for name, value in positive.items():
            _validate_positive_int(name, value)

        for name in (
            "padding_top",
            "padding_bottom",
            "padding_left",
            "padding_right",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must not be negative")

        if self.target_size % self.patch_size:
            raise ValueError("target_size must be divisible by patch_size")
        if max(self.resized_height, self.resized_width) != self.target_size:
            raise ValueError("resized longest edge differs from target")
        if (
            self.padding_top
            + self.resized_height
            + self.padding_bottom
            != self.target_size
        ):
            raise ValueError("vertical padding does not match target size")
        if (
            self.padding_left
            + self.resized_width
            + self.padding_right
            != self.target_size
        ):
            raise ValueError("horizontal padding does not match target size")

    @property
    def input_height(self) -> int:
        """Return the square model input height in pixels."""

        return self.target_size

    @property
    def input_width(self) -> int:
        """Return the square model input width in pixels."""

        return self.target_size

    @property
    def patch_grid_height(self) -> int:
        """Return the number of patch rows in the output canvas."""

        return self.target_size // self.patch_size

    @property
    def patch_grid_width(self) -> int:
        """Return the number of patch columns in the output canvas."""

        return self.target_size // self.patch_size


def plan_dinov2_resize(
    source_height: int,
    source_width: int,
    *,
    target_size: int,
    patch_size: int,
) -> Dinov2ResizePlan:
    """Plan an aspect-preserving resize into a centered square canvas."""

    _validate_positive_int("source_height", source_height)
    _validate_positive_int("source_width", source_width)
    _validate_positive_int("target_size", target_size)
    _validate_positive_int("patch_size", patch_size)

    if target_size % patch_size:
        raise ValueError("target_size must be divisible by patch_size")

    if source_width >= source_height:
        resized_width = target_size
        resized_height = max(
            1,
            source_height * target_size // source_width,
        )
    else:
        resized_height = target_size
        resized_width = max(
            1,
            source_width * target_size // source_height,
        )

    remaining_height = target_size - resized_height
    remaining_width = target_size - resized_width

    padding_top = remaining_height // 2
    padding_left = remaining_width // 2

    return Dinov2ResizePlan(
        source_height=source_height,
        source_width=source_width,
        resized_height=resized_height,
        resized_width=resized_width,
        target_size=target_size,
        patch_size=patch_size,
        padding_top=padding_top,
        padding_bottom=remaining_height - padding_top,
        padding_left=padding_left,
        padding_right=remaining_width - padding_left,
    )


def prepare_resize_batch(
    rgb_images: Sequence[RgbImage],
    *,
    target_size: int,
    patch_size: int,
) -> tuple[tuple[RgbImage, ...], tuple[Dinov2ResizePlan, ...]]:
    """Validate RGB inputs once and return letterboxed images and their plans.

    Args:
        rgb_images: Nonempty sequence of contiguous uint8 RGB arrays.
        target_size: Side length of each square output image in pixels.
        patch_size: Model patch size used to align the output canvas.

    Returns:
        Resized images and matching geometry plans in input order.

    Raises:
        TypeError: If an image is not a NumPy array or a size is not an integer.
        ValueError: If inputs are empty or image layout or geometry is invalid.
    """

    if not rgb_images:
        raise ValueError("rgb_images must not be empty")
    validate_rgb_images(rgb_images)
    plans = tuple(
        plan_dinov2_resize(
            image.shape[0],
            image.shape[1],
            target_size=target_size,
            patch_size=patch_size,
        )
        for image in rgb_images
    )
    images = tuple(
        _apply_dinov2_resize(image, plan)
        for image, plan in zip(rgb_images, plans, strict=True)
    )
    return images, plans


def _apply_dinov2_resize(image: RgbImage, plan: Dinov2ResizePlan) -> RgbImage:
    """Resize a validated RGB image using its matching geometry plan."""

    source = Image.fromarray(image)

    if source.size == (plan.resized_width, plan.resized_height):
        resized = source
    else:
        resized = source.resize(
            (plan.resized_width, plan.resized_height),
            resample=Image.Resampling.BILINEAR,
        )

    canvas = Image.new(
        "RGB",
        (plan.target_size, plan.target_size),
        color=0,
    )
    canvas.paste(
        resized,
        (plan.padding_left, plan.padding_top),
    )

    return np.array(canvas, dtype=np.uint8, copy=True)


def _validate_positive_int(name: str, value: object) -> None:
    """Require an integer size greater than zero, excluding booleans."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")


def dinov2_patch_padding_mask(
    plan: Dinov2ResizePlan,
) -> np.ndarray:
    """Return True for patches containing only padding pixels."""

    if not isinstance(plan, Dinov2ResizePlan):
        raise TypeError("plan must be a Dinov2ResizePlan")

    patch_size = plan.patch_size

    row_starts = (
        np.arange(plan.patch_grid_height, dtype=np.int32)
        * patch_size
    )
    row_ends = row_starts + patch_size
    column_starts = (
        np.arange(plan.patch_grid_width, dtype=np.int32)
        * patch_size
    )
    column_ends = column_starts + patch_size

    content_top = plan.padding_top
    content_bottom = content_top + plan.resized_height
    content_left = plan.padding_left
    content_right = content_left + plan.resized_width

    content_rows = (
        (row_ends > content_top)
        & (row_starts < content_bottom)
    )
    content_columns = (
        (column_ends > content_left)
        & (column_starts < content_right)
    )
    content_mask = (
        content_rows[:, None]
        & content_columns[None, :]
    )

    return np.ascontiguousarray(
        ~content_mask,
        dtype=np.bool_,
    )
