from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa

from dap.annotations.visual_features.constants import (
    LEROBOT_V3_INDEX_COLUMNS,
    OUTPUT_SCHEMA_VERSION,
)
from dap.annotations.visual_features.records import FrameFeatures

FRAME_BATCH_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("data_relpath", pa.string(), nullable=False),
        pa.field("feature_column", pa.string(), nullable=False),
        pa.field("timestamp", pa.float32(), nullable=False),
        pa.field("frame_index", pa.int64(), nullable=False),
        pa.field("episode_index", pa.int64(), nullable=False),
        pa.field("index", pa.int64(), nullable=False),
        pa.field("task_index", pa.int64(), nullable=False),
        pa.field("requested_timestamp_us", pa.int64(), nullable=False),
        pa.field("actual_timestamp_us", pa.int64(), nullable=False),
        pa.field("source_timestamp_us", pa.int64(), nullable=False),
        pa.field("actual_source_timestamp_us", pa.int64(), nullable=False),
        pa.field("source_width", pa.int32(), nullable=False),
        pa.field("source_height", pa.int32(), nullable=False),
    ]
)

DINOV2_COLUMN_NAMES = (
    "sample_id",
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

FEATURE_ITEM_FIELDS = (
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
    "source_height",
    "source_width",
    "actual_timestamp_us",
    "global_feature",
    "patch_tokens",
    "padding_codes",
)


def feature_column_name(
    camera_key: str,
    *,
    pipeline_name: str,
) -> str:
    """Replace the `images` namespace segment with the pipeline name."""

    _validate_pipeline_name(pipeline_name)
    if not isinstance(camera_key, str):
        raise TypeError("camera_key must be a string")
    parts = camera_key.split(".")
    if len(parts) < 3 or parts[1] != "images" or any(not part for part in parts):
        raise ValueError("camera_key must match '<root>.images.<camera>'")
    return ".".join((parts[0], pipeline_name, *parts[2:]))


def build_feature_schema(feature: FrameFeatures) -> pa.Schema:
    """Build the normalized internal DINOv2 batch schema."""

    if not isinstance(feature, FrameFeatures):
        raise TypeError("feature must be FrameFeatures")
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("model_id", pa.string(), nullable=False),
            pa.field("model_revision", pa.string(), nullable=False),
            pa.field("resize_policy", pa.string(), nullable=False),
            pa.field("input_height", pa.int32(), nullable=False),
            pa.field("input_width", pa.int32(), nullable=False),
            pa.field("patch_vq_model_id", pa.string(), nullable=False),
            pa.field("patch_vq_revision", pa.string(), nullable=False),
            pa.field("patch_codebook_size", pa.int32(), nullable=False),
            pa.field("patch_grid_height", pa.int32(), nullable=False),
            pa.field("patch_grid_width", pa.int32(), nullable=False),
            pa.field("resized_height", pa.int32(), nullable=False),
            pa.field("resized_width", pa.int32(), nullable=False),
            pa.field("padding_top", pa.int32(), nullable=False),
            pa.field("padding_bottom", pa.int32(), nullable=False),
            pa.field("padding_left", pa.int32(), nullable=False),
            pa.field("padding_right", pa.int32(), nullable=False),
            pa.field(
                "global_feature",
                _fixed_list(pa.float16(), feature.global_dim),
                nullable=False,
            ),
            pa.field(
                "patch_tokens",
                _fixed_list(pa.uint16(), feature.patch_token_count),
                nullable=False,
            ),
            pa.field("padding_codes", _list(pa.uint16()), nullable=False),
        ]
    )


def build_output_schema(
    feature: FrameFeatures,
    feature_columns: Sequence[str],
    *,
    pipeline_name: str,
    schema_version: str = OUTPUT_SCHEMA_VERSION,
) -> pa.Schema:
    """Build one LeRobot-aligned output schema with dynamic camera columns."""

    columns = tuple(feature_columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("feature_columns must be non-empty and unique")
    feature_type = pa.list_(
        pa.field(
            "element",
            build_feature_item_type(feature),
            nullable=False,
        )
    )
    fields = [
        pa.field("timestamp", pa.float32(), nullable=False),
        pa.field("frame_index", pa.int64(), nullable=False),
        pa.field("episode_index", pa.int64(), nullable=False),
        pa.field("index", pa.int64(), nullable=False),
        pa.field("task_index", pa.int64(), nullable=False),
    ]
    fields.extend(
        pa.field(name, feature_type, nullable=False) for name in sorted(columns)
    )
    return pa.schema(
        fields,
        metadata=_output_metadata(pipeline_name, schema_version),
    )


def build_feature_item_type(feature: FrameFeatures) -> pa.StructType:
    """Build the struct stored inside each non-null camera list."""

    return pa.struct(
        [
            pa.field("model_id", pa.string(), nullable=False),
            pa.field("model_revision", pa.string(), nullable=False),
            pa.field("resize_policy", pa.string(), nullable=False),
            pa.field("input_height", pa.int32(), nullable=False),
            pa.field("input_width", pa.int32(), nullable=False),
            pa.field("patch_vq_model_id", pa.string(), nullable=False),
            pa.field("patch_vq_revision", pa.string(), nullable=False),
            pa.field("patch_codebook_size", pa.int32(), nullable=False),
            pa.field("patch_grid_height", pa.int32(), nullable=False),
            pa.field("patch_grid_width", pa.int32(), nullable=False),
            pa.field("resized_height", pa.int32(), nullable=False),
            pa.field("resized_width", pa.int32(), nullable=False),
            pa.field("padding_top", pa.int32(), nullable=False),
            pa.field("padding_bottom", pa.int32(), nullable=False),
            pa.field("padding_left", pa.int32(), nullable=False),
            pa.field("padding_right", pa.int32(), nullable=False),
            pa.field("source_height", pa.int32(), nullable=False),
            pa.field("source_width", pa.int32(), nullable=False),
            pa.field("actual_timestamp_us", pa.int64(), nullable=False),
            pa.field(
                "global_feature",
                _fixed_list(pa.float16(), feature.global_dim),
                nullable=False,
            ),
            pa.field(
                "patch_tokens",
                _fixed_list(pa.uint16(), feature.patch_token_count),
                nullable=False,
            ),
            pa.field("padding_codes", _list(pa.uint16()), nullable=False),
        ]
    )


def validate_feature_schema(schema: pa.Schema) -> None:
    """Validate the normalized internal DINOv2 schema."""

    if tuple(schema.names) != DINOV2_COLUMN_NAMES:
        raise ValueError("DINOv2 schema has unexpected columns")
    for name in ("global_feature", "patch_tokens"):
        field = schema.field(name)
        if field.nullable or not pa.types.is_fixed_size_list(field.type):
            raise ValueError(f"{name} must be a non-null fixed-size list")
    field = schema.field("padding_codes")
    if field.nullable or not pa.types.is_list(field.type):
        raise ValueError("padding_codes must be a non-null list")


def validate_output_schema(
    schema: pa.Schema,
    *,
    pipeline_name: str,
    schema_version: str = OUTPUT_SCHEMA_VERSION,
) -> tuple[str, ...]:
    """Validate a DINOv2 LeRobot output schema and return feature columns."""

    _validate_pipeline_name(pipeline_name)
    if not isinstance(schema_version, str) or not schema_version:
        raise ValueError("schema_version must be non-empty text")
    if tuple(schema.names[:5]) != LEROBOT_V3_INDEX_COLUMNS:
        raise ValueError("output must start with the five LeRobot index columns")
    expected_types = (
        pa.float32(),
        pa.int64(),
        pa.int64(),
        pa.int64(),
        pa.int64(),
    )
    for name, data_type in zip(
        LEROBOT_V3_INDEX_COLUMNS,
        expected_types,
        strict=True,
    ):
        field = schema.field(name)
        if field.type != data_type or field.nullable:
            raise ValueError(f"output {name} has an invalid type")
    feature_columns = tuple(schema.names[5:])
    if not feature_columns:
        raise ValueError("output must contain at least one feature camera column")
    for name in feature_columns:
        if (
            feature_column_name(
                _camera_column(name, pipeline_name),
                pipeline_name=pipeline_name,
            )
            != name
        ):
            raise ValueError(f"invalid feature column: {name}")
        field = schema.field(name)
        if field.nullable or not pa.types.is_list(field.type):
            raise ValueError(f"{name} must be a non-null list")
        item_type = field.type.value_type
        if not pa.types.is_struct(item_type):
            raise ValueError(f"{name} list values must be structs")
        if tuple(item_type.names) != FEATURE_ITEM_FIELDS:
            raise ValueError(f"{name} has an invalid feature struct")
    if schema.metadata != _output_metadata(pipeline_name, schema_version):
        raise ValueError("output schema metadata differs")
    return feature_columns


def _camera_column(feature_column: str, pipeline_name: str) -> str:
    """Convert a pipeline feature column back to its source image camera key."""

    parts = feature_column.split(".")
    if len(parts) < 3 or parts[1] != pipeline_name:
        raise ValueError("invalid feature column")
    return ".".join((parts[0], "images", *parts[2:]))


def _fixed_list(value_type: pa.DataType, size: int) -> pa.DataType:
    """Build a fixed-size Arrow list type with non-null elements."""

    return pa.list_(
        pa.field("element", value_type, nullable=False),
        list_size=size,
    )


def _list(value_type: pa.DataType) -> pa.DataType:
    """Build a variable-size Arrow list type with non-null elements."""

    return pa.list_(pa.field("element", value_type, nullable=False))


def _output_metadata(
    pipeline_name: str,
    schema_version: str,
) -> dict[bytes, bytes]:
    """Encode pipeline identity and schema version as Arrow metadata."""

    return {
        f"{pipeline_name}.pipeline".encode("ascii"): pipeline_name.encode("ascii"),
        f"{pipeline_name}.schema_version".encode("ascii"): schema_version.encode(
            "ascii"
        ),
    }


def _validate_pipeline_name(value: object) -> None:
    """Require a lowercase identifier for the pipeline namespace."""

    if not isinstance(value, str) or not value.isidentifier() or not value.islower():
        raise ValueError("pipeline_name must be a lowercase identifier")
