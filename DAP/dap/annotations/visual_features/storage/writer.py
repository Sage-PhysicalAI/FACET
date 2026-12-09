"""Bounded task-local feature parts; dataset assembly belongs to dap.outputs."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dap.contracts import ArtifactWriter
from dap.annotations.visual_features.constants import LEROBOT_V3_INDEX_COLUMNS, OUTPUT_SCHEMA_VERSION
from dap.annotations.visual_features.storage.batches import FeatureBatches, build_camera_table, take_batches
from dap.annotations.visual_features.storage.schema import validate_feature_schema


@dataclass(frozen=True, slots=True)
class WrittenPart:
    """One validated task part addressed to its source data shard."""

    data_relpath: str
    path: Path
    row_count: int
    feature_columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ModelLayout:
    """Model identity and feature dimensions that remain fixed throughout a run."""

    model_id: str
    model_revision: str
    resize_policy: str
    input_height: int
    input_width: int
    global_dim: int
    patch_vq_model_id: str
    patch_vq_revision: str
    patch_codebook_size: int
    patch_grid_height: int
    patch_grid_width: int


class _OutputFileQcReport(Protocol):
    """QC result fields consumed by the shared Parquet writer."""

    row_count: int
    feature_columns: tuple[str, ...]


class FeaturePartWriter:
    """Write and check isolated batches without merging cameras or publishing metadata."""

    def __init__(self, output: ArtifactWriter, *, pipeline_name: str, dataset_id: str,
                 validate_file: Callable[[Path], _OutputFileQcReport]) -> None:
        """Allocate parts only beneath this worker's attempt directory."""
        self.output = output
        self.dataset_id = dataset_id
        self._pipeline_name = pipeline_name
        self._schema_version = OUTPUT_SCHEMA_VERSION
        self._validate_file = validate_file
        self._files: list[WrittenPart] = []
        self._paths: list[Path] = []
        self._indices: dict[tuple[str, str], set[int]] = defaultdict(set)
        self._model: _ModelLayout | None = None
        self._finalized = False

    def write_part(self, batches: FeatureBatches) -> None:
        """Persist one bounded batch per source shard/camera and check numerical QC."""
        if self._finalized:
            raise RuntimeError("writer is already finalized")
        validate_feature_schema(batches.features.schema)
        model = _model_layout(batches.features)
        if self._model is not None and self._model != model:
            raise ValueError("feature model layout changed during the run")
        self._model = model
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for row, key in enumerate(zip(batches.frames["data_relpath"].to_pylist(),
                                      batches.frames["feature_column"].to_pylist(), strict=True)):
            groups[key].append(row)
        for (data_relpath, column), rows in groups.items():
            table = build_camera_table(take_batches(batches, rows), pipeline_name=self._pipeline_name)
            indices = table["index"].to_pylist()
            seen = self._indices[(data_relpath, column)]
            if len(set(indices)) != len(indices) or seen.intersection(indices):
                raise ValueError("one camera contains duplicate LeRobot index values")
            path = self.output.path(f"parts/part-{len(self._files):06d}.parquet")
            _write_parquet(table.sort_by([("index", "ascending")]), path)
            self._paths.append(path)
            report = self._validate_file(path)
            self._files.append(WrittenPart(data_relpath, path, report.row_count, report.feature_columns))
            seen.update(indices)

    def finalize(self) -> tuple[WrittenPart, ...]:
        """Return checked parts; the controller owns all dataset-wide assembly."""
        if self._finalized:
            raise RuntimeError("writer is already finalized")
        if not self._files:
            raise RuntimeError("writer contains no feature rows")
        self._finalized = True
        return tuple(self._files)

    @property
    def info(self) -> dict[str, object]:
        """Describe model identity and feature fields for the publication receipt."""
        if self._model is None:
            raise RuntimeError("writer contains no feature rows")
        columns = sorted({column for part in self._files for column in part.feature_columns})
        return self._info(columns, model=self._model)

    def abort(self) -> None:
        """Remove only this writer's files after an unsuccessful attempt."""
        self._finalized = True
        for path in self._paths:
            path.unlink(missing_ok=True)

    def _info(
        self,
        feature_columns: list[str],
        *,
        model: _ModelLayout,
    ) -> dict[str, object]:
        """Build output metadata from the model validated during finalization."""

        feature_schema = {
            "dtype": "list<struct>",
            "missing_value": [],
            "global_feature": {
                "dtype": "float16",
                "shape": [model.global_dim],
            },
            "patch_tokens": {
                "dtype": "uint16",
                "shape": [model.patch_grid_height, model.patch_grid_width],
                "padding_token": model.patch_codebook_size,
            },
            "padding_codes": {"dtype": "uint16", "shape": [None]},
        }
        return {
            "codebase_version": "v3.0",
            "pipeline": self._pipeline_name,
            "schema_version": self._schema_version,
            "dataset_id": self.dataset_id,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "index_columns": list(LEROBOT_V3_INDEX_COLUMNS),
            "features": {
                column: feature_schema for column in feature_columns
            },
            "model": {
                "model_id": model.model_id,
                "model_revision": model.model_revision,
                "resize_policy": model.resize_policy,
                "input_size": [model.input_height, model.input_width],
                "patch_vq_model_id": model.patch_vq_model_id,
                "patch_vq_revision": model.patch_vq_revision,
                "patch_codebook_size": model.patch_codebook_size,
            },
        }


def _model_layout(batch: pa.RecordBatch) -> _ModelLayout:
    """Extract constant model metadata and feature dimensions from a batch."""

    return _ModelLayout(
        model_id=_single(batch, "model_id"),
        model_revision=_single(batch, "model_revision"),
        resize_policy=_single(batch, "resize_policy"),
        input_height=_single_int(batch, "input_height"),
        input_width=_single_int(batch, "input_width"),
        global_dim=batch.schema.field("global_feature").type.list_size,
        patch_vq_model_id=_single(batch, "patch_vq_model_id"),
        patch_vq_revision=_single(batch, "patch_vq_revision"),
        patch_codebook_size=_single_int(batch, "patch_codebook_size"),
        patch_grid_height=_single_int(batch, "patch_grid_height"),
        patch_grid_width=_single_int(batch, "patch_grid_width"),
    )


def _single(batch: pa.RecordBatch, name: str) -> str:
    """Read a constant nonempty text column from an internal feature batch."""

    values = batch.column(name)
    if values.null_count or pc.count_distinct(values).as_py() != 1:
        raise ValueError(f"{name} must be constant")
    value = values[0].as_py()
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must contain text")
    return value


def _single_int(batch: pa.RecordBatch, name: str) -> int:
    """Read a constant integer column from an internal feature batch."""

    values = batch.column(name)
    if values.null_count or pc.count_distinct(values).as_py() != 1:
        raise ValueError(f"{name} must be constant")
    value = values[0].as_py()
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must contain integers")
    return value


def _write_parquet(table: pa.Table, path: Path) -> None:
    """Create a checksummed part exclusively and verify its persisted schema."""
    with path.open("xb") as stream:
        try:
            pq.write_table(table, stream, row_group_size=min(table.num_rows, 16_384), version="2.6",
                           compression="zstd", compression_level=3, use_dictionary=False,
                           write_statistics=list(LEROBOT_V3_INDEX_COLUMNS), write_page_checksum=True)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    try:
        if pq.read_metadata(path).num_rows != table.num_rows:
            raise RuntimeError(f"Parquet row count mismatch: {path}")
        if not pq.read_schema(path).equals(table.schema, check_metadata=True):
            raise RuntimeError(f"Parquet schema mismatch: {path}")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
