from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dap.annotations.visual_features.constants import (
    RESIZE_POLICY,
    LEROBOT_V3_INDEX_COLUMNS,
    OUTPUT_SCHEMA_VERSION,
)
from dap.annotations.visual_features.storage.schema import validate_output_schema


@dataclass(frozen=True, slots=True)
class VqCheckpointSummary:
    """Validated VQ tokenizer identity and codebook size."""

    model_id: str
    model_revision: str
    codebook_size: int


@dataclass(frozen=True, slots=True)
class FeatureQcSummary:
    """Validated DINOv2 model and stored feature layout."""

    model_id: str
    model_revision: str
    input_height: int
    input_width: int
    global_dim: int
    patch_shape: tuple[int, int]
    patch_vq: VqCheckpointSummary
    resize_policy: str


@dataclass(frozen=True, slots=True)
class OutputFileQcReport:
    """Structural and numerical QC for one output data shard."""

    path: Path
    row_count: int
    feature_columns: tuple[str, ...]
    features: FeatureQcSummary


def validate_output_file(
    path: str | Path,
    *,
    pipeline_name: str,
    schema_version: str = OUTPUT_SCHEMA_VERSION,
    resize_policy: str = RESIZE_POLICY,
    validate_input_size: Callable[[object], None],
    feature_label: str = "DINOv2",
    batch_size: int | None = None,
) -> OutputFileQcReport:
    """Validate one LeRobot-aligned DINOv2 Parquet output."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"output file does not exist: {resolved}")
    if batch_size is not None:
        return _validate_streamed_file(resolved, pipeline_name=pipeline_name, schema_version=schema_version,
                                       resize_policy=resize_policy, validate_input_size=validate_input_size,
                                       feature_label=feature_label, batch_size=batch_size)
    table = pq.read_table(
        resolved,
        partitioning=None,
        page_checksum_verification=True,
    ).combine_chunks()
    feature_columns = validate_output_schema(
        table.schema,
        pipeline_name=pipeline_name,
        schema_version=schema_version,
    )
    if table.num_rows < 1:
        raise ValueError("output data shard must not be empty")
    _validate_indices(table)
    summaries = tuple(
        _validate_feature_column(
            table,
            name,
            resize_policy=resize_policy,
            validate_input_size=validate_input_size,
            feature_label=feature_label,
        )
        for name in feature_columns
    )
    if any(summary != summaries[0] for summary in summaries[1:]):
        raise ValueError(f"{feature_label} layout differs across camera columns")
    return OutputFileQcReport(
        path=resolved,
        row_count=table.num_rows,
        feature_columns=feature_columns,
        features=summaries[0],
    )


def _validate_streamed_file(path: Path, *, pipeline_name: str, schema_version: str, resize_policy: str,
                            validate_input_size: Callable[[object], None], feature_label: str,
                            batch_size: int) -> OutputFileQcReport:
    """Apply the same numerical QC in bounded batches, including file-wide invariants."""
    if batch_size < 1:
        raise ValueError("QC batch_size must be positive")
    parquet = pq.ParquetFile(path, page_checksum_verification=True)
    columns = validate_output_schema(parquet.schema_arrow, pipeline_name=pipeline_name, schema_version=schema_version)
    summaries: dict[str, FeatureQcSummary] = {}
    previous_index = -1
    count = 0
    for batch in parquet.iter_batches(batch_size=batch_size):
        table = pa.Table.from_batches([batch])
        _validate_indices(table)
        if table["index"][0].as_py() <= previous_index:
            raise ValueError("output index values must be strictly increasing")
        previous_index = table["index"][-1].as_py()
        count += table.num_rows
        for name in columns:
            values = table[name].combine_chunks()
            if not len(values.values):
                if values.null_count:
                    raise ValueError(f"{name} contains nulls")
                continue
            summary = _validate_feature_column(table, name, resize_policy=resize_policy,
                                               validate_input_size=validate_input_size, feature_label=feature_label)
            if summaries and summary != next(iter(summaries.values())):
                raise ValueError(f"{feature_label} layout differs across batches or camera columns")
            summaries[name] = summary
    if not count or set(summaries) != set(columns):
        raise ValueError("output data shard is empty or a camera contains no features")
    return OutputFileQcReport(path, count, columns, next(iter(summaries.values())))


def _validate_indices(table: pa.Table) -> None:
    """Require finite timestamps and nonnegative, ordered output row indices."""

    for name in LEROBOT_V3_INDEX_COLUMNS:
        if table.column(name).null_count:
            raise ValueError(f"output {name} contains nulls")
    timestamps = _numpy(table, "timestamp", np.float64)
    if not np.isfinite(timestamps).all() or np.any(timestamps < 0):
        raise ValueError("output timestamps must be finite and nonnegative")
    indices = _numpy(table, "index", np.int64)
    if indices.size > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError("output index values must be strictly increasing")
    for name in ("frame_index", "episode_index", "index", "task_index"):
        if np.any(_numpy(table, name, np.int64) < 0):
            raise ValueError(f"output {name} values must be nonnegative")


def _validate_feature_column(
    table: pa.Table,
    name: str,
    *,
    resize_policy: str,
    validate_input_size: Callable[[object], None],
    feature_label: str,
) -> FeatureQcSummary:
    """Validate camera feature cardinality, metadata, geometry, and arrays."""

    column = table.column(name).combine_chunks()
    lengths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
    if np.any((lengths < 0) | (lengths > 1)):
        raise ValueError(f"{name} rows must contain zero or one feature")
    values = column.values
    if len(values) < 1:
        raise ValueError(f"{name} contains no {feature_label} features")
    summary = _summary(
        values,
        resize_policy=resize_policy,
        validate_input_size=validate_input_size,
        feature_label=feature_label,
    )
    _validate_geometry(values, summary, feature_label=feature_label)
    _validate_global_features(values, summary.global_dim)
    _validate_patch_tokens(values, summary, feature_label=feature_label)
    return summary


def _summary(
    values: pa.StructArray,
    *,
    resize_policy: str,
    validate_input_size: Callable[[object], None],
    feature_label: str,
) -> FeatureQcSummary:
    """Validate constant feature metadata and summarize the stored model layout."""

    model_id = _constant_text(values, "model_id", feature_label=feature_label)
    model_revision = _constant_text(
        values,
        "model_revision",
        feature_label=feature_label,
    )
    actual_resize_policy = _constant_text(
        values,
        "resize_policy",
        feature_label=feature_label,
    )
    if actual_resize_policy != resize_policy:
        raise ValueError(f"{feature_label} resize policy differs")
    input_height = _constant_int(
        values,
        "input_height",
        feature_label=feature_label,
    )
    input_width = _constant_int(
        values,
        "input_width",
        feature_label=feature_label,
    )
    validate_input_size(input_height)
    if input_height != input_width:
        raise ValueError(f"{feature_label} input dimensions must be square")
    grid_height = _constant_int(
        values,
        "patch_grid_height",
        feature_label=feature_label,
    )
    grid_width = _constant_int(
        values,
        "patch_grid_width",
        feature_label=feature_label,
    )
    if input_height % grid_height or input_width % grid_width:
        raise ValueError(
            f"{feature_label} patch grid differs from input dimensions"
        )
    codebook_size = _constant_int(
        values,
        "patch_codebook_size",
        feature_label=feature_label,
    )
    if not 0 < codebook_size <= np.iinfo(np.uint16).max:
        raise ValueError(f"{feature_label} patch codebook size is invalid")
    global_type = values.type.field("global_feature").type
    patch_type = values.type.field("patch_tokens").type
    if not pa.types.is_fixed_size_list(global_type):
        raise ValueError("global_feature must be a fixed-size list")
    if not pa.types.is_fixed_size_list(patch_type):
        raise ValueError("patch_tokens must be a fixed-size list")
    if patch_type.list_size != grid_height * grid_width:
        raise ValueError("patch token count differs from patch grid")
    return FeatureQcSummary(
        model_id=model_id,
        model_revision=model_revision,
        input_height=input_height,
        input_width=input_width,
        global_dim=global_type.list_size,
        patch_shape=(grid_height, grid_width),
        patch_vq=VqCheckpointSummary(
            model_id=_constant_text(
                values,
                "patch_vq_model_id",
                feature_label=feature_label,
            ),
            model_revision=_constant_text(
                values,
                "patch_vq_revision",
                feature_label=feature_label,
            ),
            codebook_size=codebook_size,
        ),
        resize_policy=actual_resize_policy,
    )


def _validate_geometry(
    values: pa.StructArray,
    summary: FeatureQcSummary,
    *,
    feature_label: str,
) -> None:
    """Check each stored resize and padding geometry against its source dimensions."""

    rows = pa.Table.from_arrays(
        [
            values.field(name)
            for name in (
                "source_height",
                "source_width",
                "resized_height",
                "resized_width",
                "padding_top",
                "padding_bottom",
                "padding_left",
                "padding_right",
            )
        ],
        names=(
            "source_height",
            "source_width",
            "resized_height",
            "resized_width",
            "padding_top",
            "padding_bottom",
            "padding_left",
            "padding_right",
        ),
    ).to_pylist()
    for index, row in enumerate(rows):
        source_height = row["source_height"]
        source_width = row["source_width"]
        resized_height = row["resized_height"]
        resized_width = row["resized_width"]
        if min(source_height, source_width, resized_height, resized_width) < 1:
            raise ValueError(f"{feature_label} row {index} has invalid dimensions")
        if source_width >= source_height:
            expected = (
                max(1, source_height * summary.input_width // source_width),
                summary.input_width,
            )
        else:
            expected = (
                summary.input_height,
                max(1, source_width * summary.input_height // source_height),
            )
        if (resized_height, resized_width) != expected:
            raise ValueError(f"{feature_label} row {index} resize geometry differs")
        padding = (
            row["padding_top"],
            row["padding_bottom"],
            row["padding_left"],
            row["padding_right"],
        )
        if any(value < 0 for value in padding):
            raise ValueError(f"{feature_label} row {index} has negative padding")
        if padding[0] + resized_height + padding[1] != summary.input_height:
            raise ValueError(f"{feature_label} row {index} vertical geometry differs")
        if padding[2] + resized_width + padding[3] != summary.input_width:
            raise ValueError(
                f"{feature_label} row {index} horizontal geometry differs"
            )
        if padding[1] - padding[0] not in (0, 1):
            raise ValueError(
                f"{feature_label} row {index} vertical padding is off-center"
            )
        if padding[3] - padding[2] not in (0, 1):
            raise ValueError(
                f"{feature_label} row {index} horizontal padding is off-center"
            )


def _validate_global_features(values: pa.StructArray, width: int) -> None:
    """Reject non-finite global features and all-zero feature rows."""

    column = values.field("global_feature")
    matrix = column.values.to_numpy(zero_copy_only=False).reshape(len(column), width)
    for start in range(0, len(matrix), 8):
        block = matrix[start : start + 8]
        if not np.isfinite(block).all():
            raise ValueError("global_feature contains non-finite values")
        if not np.any(block != 0, axis=1).all():
            raise ValueError("global_feature contains an all-zero row")


def _validate_patch_tokens(
    values: pa.StructArray,
    summary: FeatureQcSummary,
    *,
    feature_label: str,
) -> None:
    """Check patch IDs, padding masks, and retained padding-code counts."""

    grid_height, grid_width = summary.patch_shape
    codebook_size = summary.patch_vq.codebook_size
    token_column = values.field("patch_tokens")
    grids = token_column.values.to_numpy(zero_copy_only=False).reshape(
        len(values),
        grid_height,
        grid_width,
    )
    if grids.size and int(grids.max()) > codebook_size:
        raise ValueError("patch_tokens contains a token above the mask token")
    resized_heights = values.field("resized_height").to_numpy()
    resized_widths = values.field("resized_width").to_numpy()
    padding_tops = values.field("padding_top").to_numpy()
    padding_lefts = values.field("padding_left").to_numpy()
    padding_codes = values.field("padding_codes")
    patch_height = summary.input_height // grid_height
    patch_width = summary.input_width // grid_width
    row_starts = np.arange(grid_height) * patch_height
    row_ends = row_starts + patch_height
    column_starts = np.arange(grid_width) * patch_width
    column_ends = column_starts + patch_width
    for row in range(len(values)):
        content_top = int(padding_tops[row])
        content_left = int(padding_lefts[row])
        content_bottom = content_top + int(resized_heights[row])
        content_right = content_left + int(resized_widths[row])
        valid_rows = (row_ends > content_top) & (row_starts < content_bottom)
        valid_columns = (column_ends > content_left) & (
            column_starts < content_right
        )
        expected_mask = ~(valid_rows[:, None] & valid_columns[None, :])
        actual_mask = grids[row] == codebook_size
        if not np.array_equal(actual_mask, expected_mask):
            raise ValueError(f"{feature_label} row {row} padding mask differs")
        codes = padding_codes[row].values.to_numpy(zero_copy_only=False)
        if codes.size != int(actual_mask.sum()):
            raise ValueError(
                f"{feature_label} row {row} padding_codes count differs"
            )
        if codes.size and int(codes.max()) >= codebook_size:
            raise ValueError(
                f"{feature_label} row {row} padding_codes is out of range"
            )


def _constant_text(
    values: pa.StructArray,
    name: str,
    *,
    feature_label: str,
) -> str:
    """Read a nonempty text field that is constant across all feature rows."""

    column = values.field(name)
    if column.null_count or pc.count_distinct(column).as_py() != 1:
        raise ValueError(f"{feature_label} {name} must be constant")
    value = column[0].as_py()
    if not isinstance(value, str) or not value:
        raise ValueError(f"{feature_label} {name} must contain text")
    return value


def _constant_int(
    values: pa.StructArray,
    name: str,
    *,
    feature_label: str,
) -> int:
    """Read a positive integer field that is constant across all feature rows."""

    column = values.field(name)
    if column.null_count or pc.count_distinct(column).as_py() != 1:
        raise ValueError(f"{feature_label} {name} must be constant")
    value = column[0].as_py()
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{feature_label} {name} must be a positive integer")
    return value


def _numpy(table: pa.Table, name: str, dtype: object) -> np.ndarray:
    """Read an Arrow table column as a NumPy array with the requested dtype."""

    return np.asarray(
        table.column(name).to_numpy(zero_copy_only=False),
        dtype=dtype,
    )
