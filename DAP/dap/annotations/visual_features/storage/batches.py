from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dap.annotations.visual_features.constants import OUTPUT_SCHEMA_VERSION
from dap.annotations.visual_features.records import DecodedFrame, FrameFeatures
from dap.annotations.visual_features.storage.schema import (
    FEATURE_ITEM_FIELDS,
    FRAME_BATCH_SCHEMA,
    build_feature_schema,
    build_output_schema,
    feature_column_name,
)


@dataclass(frozen=True, slots=True)
class FeatureBatches:
    """Aligned decoded-frame metadata and DINOv2 feature batches."""

    frames: pa.RecordBatch
    features: pa.RecordBatch

    def __post_init__(self) -> None:
        """Require aligned, nonempty Arrow batches using the frame schema."""

        if not isinstance(self.frames, pa.RecordBatch) or not isinstance(
            self.features,
            pa.RecordBatch,
        ):
            raise TypeError("batch values must be Arrow RecordBatch objects")
        if self.frames.num_rows < 1 or self.frames.num_rows != self.features.num_rows:
            raise ValueError("DINOv2 batches must be non-empty and aligned")
        if self.frames.schema != FRAME_BATCH_SCHEMA:
            raise ValueError("frames batch schema differs")
        if self.frames.column("sample_id").to_pylist() != self.features.column(
            "sample_id"
        ).to_pylist():
            raise ValueError("frame and feature sample order differs")


def build_frames_batch(
    frames: Sequence[DecodedFrame],
    *,
    pipeline_name: str,
) -> pa.RecordBatch:
    """Convert decoded frames into normalized LeRobot alignment metadata."""

    if not frames:
        raise ValueError("frames must not be empty")
    if not all(isinstance(frame, DecodedFrame) for frame in frames):
        raise TypeError("frames must contain DecodedFrame values")
    rows = []
    for frame in frames:
        request = frame.request
        context = request.context
        rows.append(
            {
                "sample_id": request.sample_id,
                "data_relpath": context.data_relpath,
                "feature_column": feature_column_name(
                    context.camera_key,
                    pipeline_name=pipeline_name,
                ),
                "timestamp": context.timestamp,
                "frame_index": context.frame_index,
                "episode_index": context.episode_index,
                "index": context.index,
                "task_index": context.task_index,
                "requested_timestamp_us": request.requested_timestamp_us,
                "actual_timestamp_us": frame.actual_timestamp_us,
                "source_timestamp_us": request.source_timestamp_us,
                "actual_source_timestamp_us": frame.actual_source_timestamp_us,
                "source_width": frame.source_width,
                "source_height": frame.source_height,
            }
        )
    return pa.RecordBatch.from_pylist(rows, schema=FRAME_BATCH_SCHEMA)


def build_feature_batches(
    frames: pa.RecordBatch,
    features: Sequence[FrameFeatures],
) -> FeatureBatches:
    """Combine aligned frame metadata with DINOv2 features."""

    if not features:
        raise ValueError("features must not be empty")
    if not all(isinstance(item, FrameFeatures) for item in features):
        raise TypeError("features must contain FrameFeatures values")
    if frames.num_rows != len(features):
        raise ValueError("frames and features must align")
    if len({_feature_layout(item) for item in features}) != 1:
        raise ValueError("DINOv2 layout changed within the batch")
    sample_ids = frames.column("sample_id").to_pylist()
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_id values must be unique")
    return FeatureBatches(
        frames,
        _dinov2_features(sample_ids, features),
    )


def take_batches(batches: FeatureBatches, indices: Sequence[int]) -> FeatureBatches:
    """Select aligned rows from a normalized batch."""

    arrow_indices = pa.array(indices, type=pa.int64())
    return FeatureBatches(
        batches.frames.take(arrow_indices),
        batches.features.take(arrow_indices),
    )


def build_camera_table(
    batches: FeatureBatches,
    *,
    pipeline_name: str,
    schema_version: str = OUTPUT_SCHEMA_VERSION,
) -> pa.Table:
    """Build one single-camera, single-data-shard output table."""

    data_paths = set(batches.frames.column("data_relpath").to_pylist())
    columns = set(batches.frames.column("feature_column").to_pylist())
    if len(data_paths) != 1 or len(columns) != 1:
        raise ValueError("camera table rows must share data path and feature column")
    feature_column = next(iter(columns))
    first = _first_feature(batches.features)
    schema = build_output_schema(
        first,
        [feature_column],
        pipeline_name=pipeline_name,
        schema_version=schema_version,
    )
    arrays: list[pa.Array] = [
        batches.frames.column(name)
        for name in (
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        )
    ]
    arrays.append(_feature_list(batches, schema.field(feature_column).type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _dinov2_features(
    sample_ids: Sequence[str],
    features: Sequence[FrameFeatures],
) -> pa.RecordBatch:
    """Serialize validated frame features into the internal Arrow feature batch."""

    first = features[0]
    schema = build_feature_schema(first)
    count = len(features)
    constants = (
        first.model_id,
        first.model_revision,
        first.resize_policy,
        first.input_height,
        first.input_width,
        first.patch_vq_model_id,
        first.patch_vq_revision,
        first.patch_codebook_size,
        first.patch_grid_height,
        first.patch_grid_width,
    )
    types = (
        pa.string(),
        pa.string(),
        pa.string(),
        pa.int32(),
        pa.int32(),
        pa.string(),
        pa.string(),
        pa.int32(),
        pa.int32(),
        pa.int32(),
    )
    arrays = [
        pa.array(sample_ids, type=pa.string()),
        *[
            pa.array([value] * count, type=data_type)
            for value, data_type in zip(constants, types, strict=True)
        ],
        *[
            pa.array(
                [getattr(item, name) for item in features],
                type=pa.int32(),
            )
            for name in (
                "resized_height",
                "resized_width",
                "padding_top",
                "padding_bottom",
                "padding_left",
                "padding_right",
            )
        ],
        _fixed(
            np.stack([item.global_feature for item in features]),
            schema.field("global_feature").type,
        ),
        _fixed(
            np.stack([item.patch_tokens.reshape(-1) for item in features]),
            schema.field("patch_tokens").type,
        ),
        pa.array(
            [item.padding_codes for item in features],
            type=schema.field("padding_codes").type,
            from_pandas=False,
        ),
    ]
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _feature_list(batches: FeatureBatches, list_type: pa.ListType) -> pa.ListArray:
    """Combine feature and source metadata into single-element camera feature lists."""

    source = {
        name: batches.features.column(name)
        for name in (
            "model_id",
            "model_revision",
            "resize_policy",
            "input_height",
            "input_width",
            "patch_vq_model_id",
            "patch_vq_revision",
            "patch_codebook_size",
            "patch_grid_height",
            "patch_grid_width",
            "resized_height",
            "resized_width",
            "padding_top",
            "padding_bottom",
            "padding_left",
            "padding_right",
            "global_feature",
            "patch_tokens",
            "padding_codes",
        )
    }
    source.update(
        {
            "source_height": batches.frames.column("source_height"),
            "source_width": batches.frames.column("source_width"),
            "actual_timestamp_us": batches.frames.column("actual_timestamp_us"),
        }
    )
    item_type = list_type.value_type
    struct = pa.StructArray.from_arrays(
        [source[name] for name in FEATURE_ITEM_FIELDS],
        fields=list(item_type),
    )
    offsets = pa.array(
        np.arange(batches.frames.num_rows + 1, dtype=np.int32),
        type=pa.int32(),
    )
    return pa.ListArray.from_arrays(offsets, struct, type=list_type)


def _first_feature(batch: pa.RecordBatch) -> FrameFeatures:
    """Reconstruct the first feature row to derive the output schema dimensions."""

    patch_shape = (
        int(batch.column("patch_grid_height")[0].as_py()),
        int(batch.column("patch_grid_width")[0].as_py()),
    )
    global_values = batch.column("global_feature")[0].values.to_numpy(
        zero_copy_only=False
    )
    token_values = batch.column("patch_tokens")[0].values.to_numpy(
        zero_copy_only=False
    )
    padding_values = batch.column("padding_codes")[0].values.to_numpy(
        zero_copy_only=False
    )
    return FrameFeatures(
        model_id=batch.column("model_id")[0].as_py(),
        model_revision=batch.column("model_revision")[0].as_py(),
        resize_policy=batch.column("resize_policy")[0].as_py(),
        input_height=int(batch.column("input_height")[0].as_py()),
        input_width=int(batch.column("input_width")[0].as_py()),
        resized_height=int(batch.column("resized_height")[0].as_py()),
        resized_width=int(batch.column("resized_width")[0].as_py()),
        padding_top=int(batch.column("padding_top")[0].as_py()),
        padding_bottom=int(batch.column("padding_bottom")[0].as_py()),
        padding_left=int(batch.column("padding_left")[0].as_py()),
        padding_right=int(batch.column("padding_right")[0].as_py()),
        global_feature=np.ascontiguousarray(global_values, dtype=np.float16),
        patch_vq_model_id=batch.column("patch_vq_model_id")[0].as_py(),
        patch_vq_revision=batch.column("patch_vq_revision")[0].as_py(),
        patch_codebook_size=int(batch.column("patch_codebook_size")[0].as_py()),
        patch_tokens=np.ascontiguousarray(
            token_values.reshape(patch_shape),
            dtype=np.uint16,
        ),
        padding_codes=np.ascontiguousarray(padding_values, dtype=np.uint16),
    )


def _feature_layout(feature: FrameFeatures) -> tuple[object, ...]:
    """Return model and geometry fields that must remain constant within a batch."""

    return (
        feature.model_id,
        feature.model_revision,
        feature.resize_policy,
        feature.input_height,
        feature.input_width,
        feature.global_dim,
        feature.patch_vq_model_id,
        feature.patch_vq_revision,
        feature.patch_codebook_size,
        feature.patch_grid_height,
        feature.patch_grid_width,
    )


def _fixed(matrix: np.ndarray, data_type: pa.DataType) -> pa.FixedSizeListArray:
    """Flatten a dense matrix into an Arrow fixed-size list array."""

    values = pa.array(
        np.ascontiguousarray(matrix).reshape(-1),
        type=data_type.value_type,
        from_pandas=False,
    )
    return pa.FixedSizeListArray.from_arrays(values, type=data_type)
