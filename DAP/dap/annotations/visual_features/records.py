from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dap.annotations.visual_features.identity import MediaType, normalize_source_relpath, validate_dataset_id


@dataclass(frozen=True, slots=True)
class MediaItem:
    """One physical source video."""

    path: Path
    dataset_id: str
    source_relpath: str
    media_type: MediaType
    media_id: str


@dataclass(frozen=True, slots=True)
class FrameContext:
    """LeRobot row identity associated with one camera frame."""

    data_relpath: str
    camera_key: str
    timestamp: float
    frame_index: int
    episode_index: int
    index: int
    task_index: int

    def __post_init__(self) -> None:
        """Validate the source data path, camera key, timestamp, and row indices."""

        if normalize_source_relpath(self.data_relpath) != self.data_relpath:
            raise ValueError("data_relpath must already be normalized")
        if not self.data_relpath.startswith("data/"):
            raise ValueError("data_relpath must be inside the data directory")
        if not self.data_relpath.endswith(".parquet"):
            raise ValueError("data_relpath must name a Parquet file")
        _text("camera_key", self.camera_key)
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("timestamp must be finite and nonnegative")
        for name in (
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ):
            _nonnegative_int(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class FrameRequest:
    """One logical LeRobot frame and its physical video location."""

    sample_id: str
    media_id: str
    dataset_id: str
    source_relpath: str
    media_type: MediaType
    sample_index: int
    requested_timestamp_us: int
    source_timestamp_us: int
    source_start_timestamp_us: int
    source_end_timestamp_us: int
    context: FrameContext

    def __post_init__(self) -> None:
        """Validate video identity, frame context, and episode-relative timing."""

        _text("sample_id", self.sample_id)
        _text("media_id", self.media_id)
        validate_dataset_id(self.dataset_id)
        if self.media_type is not MediaType.VIDEO:
            raise ValueError("DINOv2 LeRobot requests require video media")
        _nonnegative_int("sample_index", self.sample_index)
        if normalize_source_relpath(self.source_relpath) != self.source_relpath:
            raise ValueError("source_relpath must already be normalized")
        if not isinstance(self.context, FrameContext):
            raise TypeError("context must be a FrameContext")
        for name in (
            "requested_timestamp_us",
            "source_timestamp_us",
            "source_start_timestamp_us",
            "source_end_timestamp_us",
        ):
            _nonnegative_int(name, getattr(self, name))
        if self.source_end_timestamp_us <= self.source_start_timestamp_us:
            raise ValueError("source interval must have positive duration")
        if self.requested_timestamp_us >= (
            self.source_end_timestamp_us - self.source_start_timestamp_us
        ):
            raise ValueError("requested timestamp lies outside its episode")
        if self.source_timestamp_us != (
            self.source_start_timestamp_us + self.requested_timestamp_us
        ):
            raise ValueError("source and logical timestamps are inconsistent")


@dataclass(frozen=True, slots=True)
class MediaSamplePlan:
    """Ordered requests sharing one physical MP4."""

    media: MediaItem
    requests: tuple[FrameRequest, ...]

    def __post_init__(self) -> None:
        """Require ordered frame requests belonging to one physical video."""

        if not isinstance(self.media, MediaItem):
            raise TypeError("media must be a MediaItem")
        if self.media.media_type is not MediaType.VIDEO:
            raise ValueError("DINOv2 LeRobot plans require video media")
        if not isinstance(self.requests, tuple) or not self.requests:
            raise ValueError("requests must be a non-empty tuple")
        identity = (
            self.media.media_id,
            self.media.dataset_id,
            self.media.source_relpath,
            self.media.media_type,
        )
        previous_timestamp = -1
        for index, request in enumerate(self.requests):
            if not isinstance(request, FrameRequest):
                raise TypeError("requests must contain FrameRequest values")
            if (
                request.media_id,
                request.dataset_id,
                request.source_relpath,
                request.media_type,
            ) != identity:
                raise ValueError("request does not belong to plan media")
            if request.sample_index != index:
                raise ValueError("sample_index must match plan order")
            if request.source_timestamp_us <= previous_timestamp:
                raise ValueError("source timestamps must be strictly increasing")
            previous_timestamp = request.source_timestamp_us


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """One decoded RGB frame aligned with a LeRobot request."""

    request: FrameRequest
    actual_timestamp_us: int
    actual_source_timestamp_us: int
    video_frame_index: int
    source_width: int
    source_height: int
    rgb: NDArray[np.uint8]

    def __post_init__(self) -> None:
        """Validate image dimensions and decoded timing within the source episode."""

        if self.source_width < 1 or self.source_height < 1:
            raise ValueError("source dimensions must be positive")
        for name in (
            "actual_timestamp_us",
            "actual_source_timestamp_us",
            "video_frame_index",
        ):
            _nonnegative_int(name, getattr(self, name))
        start = self.request.source_start_timestamp_us
        if not start <= self.actual_source_timestamp_us < (
            self.request.source_end_timestamp_us
        ):
            raise ValueError("decoded frame lies outside its episode")
        if self.actual_timestamp_us != self.actual_source_timestamp_us - start:
            raise ValueError("decoded logical and source timestamps differ")


Float16Array = NDArray[np.float16]
UInt16Array = NDArray[np.uint16]
_UINT16_MAX_TOKEN_ID = int(np.iinfo(np.uint16).max)


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    """Per-frame CLS feature and VQ-compressed patch features."""

    model_id: str
    model_revision: str
    input_height: int
    input_width: int
    resize_policy: str
    resized_height: int
    resized_width: int
    padding_top: int
    padding_bottom: int
    padding_left: int
    padding_right: int
    global_feature: Float16Array
    patch_vq_model_id: str
    patch_vq_revision: str
    patch_codebook_size: int
    patch_tokens: UInt16Array
    padding_codes: UInt16Array

    def __post_init__(self) -> None:
        """Validate model metadata, resize geometry, array layouts, and token ranges."""

        for name in (
            "model_id",
            "model_revision",
            "patch_vq_model_id",
            "patch_vq_revision",
            "resize_policy",
        ):
            _text(name, getattr(self, name))
        for name in (
            "input_height",
            "input_width",
            "resized_height",
            "resized_width",
        ):
            _positive_int(name, getattr(self, name))
        for name in (
            "padding_top",
            "padding_bottom",
            "padding_left",
            "padding_right",
        ):
            _nonnegative_int(name, getattr(self, name))
        if (
            self.padding_top + self.resized_height + self.padding_bottom
            != self.input_height
        ):
            raise ValueError("vertical resize geometry differs from input height")
        if (
            self.padding_left + self.resized_width + self.padding_right
            != self.input_width
        ):
            raise ValueError("horizontal resize geometry differs from input width")
        if (
            self.resized_height != self.input_height
            and self.resized_width != self.input_width
        ):
            raise ValueError("resized content must span one input axis")
        if self.padding_bottom - self.padding_top not in (0, 1):
            raise ValueError("vertical padding must be centered")
        if self.padding_right - self.padding_left not in (0, 1):
            raise ValueError("horizontal padding must be centered")
        _codebook_size("patch_codebook_size", self.patch_codebook_size)
        _fp16_array("global_feature", self.global_feature, ndim=1)
        _uint16_array("patch_tokens", self.patch_tokens, ndim=2)
        _uint16_array("padding_codes", self.padding_codes, ndim=1)
        if self.global_dim < 1 or min(self.patch_tokens.shape) < 1:
            raise ValueError("DINOv2 feature dimensions must be positive")
        _validate_token_range(self.patch_tokens, self.patch_codebook_size)
        _validate_code_range(self.padding_codes, self.patch_codebook_size)
        padding_count = int(
            np.count_nonzero(self.patch_tokens == self.patch_codebook_size)
        )
        if self.padding_codes.size != padding_count:
            raise ValueError(
                "padding_codes length differs from padding token count"
            )

    @property
    def global_dim(self) -> int:
        """Return the number of components in the global feature vector."""

        return self.global_feature.shape[0]

    @property
    def patch_grid_height(self) -> int:
        """Return the number of rows in the patch token grid."""

        return self.patch_tokens.shape[0]

    @property
    def patch_grid_width(self) -> int:
        """Return the number of columns in the patch token grid."""

        return self.patch_tokens.shape[1]

    @property
    def patch_token_count(self) -> int:
        """Return the total number of patch tokens in this frame."""

        return self.patch_grid_height * self.patch_grid_width


def _text(name: str, value: object) -> None:
    """Require nonempty text for a record field."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


def _nonnegative_int(name: str, value: object) -> None:
    """Require a nonnegative integer, excluding boolean values."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _positive_int(name: str, value: object) -> None:
    """Require a positive integer, excluding boolean values."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _fp16_array(name: str, value: object, *, ndim: int) -> None:
    """Require a contiguous FP16 NumPy array with the requested rank."""

    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.dtype != np.float16 or value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D float16")
    if not value.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


def _uint16_array(name: str, value: object, *, ndim: int) -> None:
    """Require a contiguous uint16 NumPy array with the requested rank."""

    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.dtype != np.uint16 or value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D uint16")
    if not value.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")


def _codebook_size(name: str, value: object) -> None:
    """Require a positive codebook size with a representable uint16 mask token."""

    _positive_int(name, value)
    if value > _UINT16_MAX_TOKEN_ID:
        raise ValueError(f"{name} exceeds the maximum uint16 mask token")


def _validate_token_range(tokens: UInt16Array, codebook_size: int) -> None:
    """Reject patch IDs above the codebook mask token."""

    if tokens.size and int(tokens.max()) > codebook_size:
        raise ValueError("patch_tokens contains an out-of-range token")


def _validate_code_range(tokens: UInt16Array, codebook_size: int) -> None:
    """Reject retained padding IDs outside the unmasked codebook range."""

    if tokens.size and int(tokens.max()) >= codebook_size:
        raise ValueError("padding_codes contains an out-of-range token")
