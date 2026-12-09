"""Source-indexed annotation parts and conflict-aware incremental table assembly."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from dap.contracts import ArtifactWriter
from dap.lerobot.reader import INDEX_COLUMNS, read_episode_index


def verify_table(path: Path, expected: Any) -> None:
    """Verify persisted values, including the calibration schema's missing NaN vectors."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    actual = pq.ParquetFile(path).read()
    if not actual.schema.equals(expected.schema) or actual.schema.metadata != expected.schema.metadata or len(actual) != len(expected):
        raise ValueError("Persisted Parquet schema or row count changed")
    for field in expected.schema:
        if pa.types.is_fixed_size_list(field.type) and pa.types.is_floating(field.type.value_type):
            same = np.array_equal(np.asarray(actual[field.name].to_pylist()), np.asarray(expected[field.name].to_pylist()), equal_nan=True)
        else:
            same = actual[field.name].equals(expected[field.name])
        if not same:
            raise ValueError(f"Persisted Parquet values changed: {field.name}")


def write_episode_part(work: dict[str, Any], output: ArtifactWriter, values: list[Any], dtype: Any,
                       feature: str, *, namespace: str | None = None) -> list[dict[str, Any]]:
    """Persist one episode's exact index rows and typed annotation values."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    episode = work["episodes"][0]
    if len(work["episodes"]) != 1 or len(values) != episode["length"]:
        raise ValueError("Episode feature count differs from its input mapping")
    index = read_episode_index(Path(work["local_source"]), episode)
    annotations = pa.array(values, type=dtype)
    if annotations.null_count:
        raise ValueError("A completed episode must use valid values or empty detections, not null")
    table = index.append_column(feature, annotations)
    artifacts = []
    for position, span in enumerate(episode["data_spans"]):
        length = span["stop"] - span["start"]
        part = table.slice(span["episode_start"], length)
        relative = f"parts/{namespace or work['node']}/{position:04d}.parquet"
        path = output.path(relative)
        pq.write_table(part, path, compression="zstd")
        verify_table(path, part)
        artifacts.append({"path": relative, "logical_path": f"{namespace or work['node']}/{work['dataset_key']}/{span['path']}",
                          "quality_status": "passed", "metadata": {"kind": "parquet_part", "source_data": span["path"],
                                                                    "camera": work["camera"], "dense": True}})
    return artifacts


def missing_value(dtype: Any, dense: bool) -> Any:
    """Return the cell of a row without an annotation for one feature.

    Sparse tables use empty lists; dense tables use null, except fixed floating
    vectors such as camera poses, which are filled with NaN.
    """
    import pyarrow as pa

    if not dense:
        return []
    if pa.types.is_fixed_size_list(dtype) and pa.types.is_floating(dtype.value_type):
        return [float("nan")] * dtype.list_size
    return None


def is_missing_value(value: Any, dtype: Any, dense: bool) -> bool:
    """Whether a stored cell carries no annotation, including all-NaN fixed vectors."""
    import pyarrow as pa

    if value is None or (not dense and value == []):
        return True
    return (pa.types.is_fixed_size_list(dtype) and isinstance(value, list)
            and all(isinstance(item, float) and math.isnan(item) for item in value))


def merge_parts(source: Any, previous: Any | None, parts: list[Any], *, dense: bool) -> Any:
    """Merge independently computed rows without overwriting existing annotations.

    Args:
        source: Original Arrow table with the five source index columns.
        previous: Optional table from the parent published revision.
        parts: New episode/camera tables with source indices and feature columns.
        dense: Include all source rows; sparse feature outputs include annotated rows.
    """
    import pyarrow as pa

    source = source.select(list(INDEX_COLUMNS))
    if any(source[name].null_count for name in INDEX_COLUMNS):
        raise ValueError("Source alignment columns cannot contain nulls")
    source_rows = source.to_pylist()
    positions = {row["index"]: position for position, row in enumerate(source_rows)}
    if len(positions) != len(source):
        raise ValueError("Source index values must be unique within a shard")
    tables = ([previous] if previous is not None else []) + parts
    feature_types = {}
    feature_fields = {}
    by_index: dict[int, dict[str, Any]] = {}
    for table in tables:
        if any(name not in table.column_names for name in INDEX_COLUMNS):
            raise ValueError("Annotation part lacks source alignment columns")
        for name in INDEX_COLUMNS:
            if table[name].type != source[name].type:
                raise ValueError(f"Annotation index dtype changed: {name}")
        names = [name for name in table.column_names if name not in INDEX_COLUMNS]
        for name in names:
            dtype = table[name].type
            if name in feature_types and feature_types[name] != dtype:
                raise ValueError(f"Annotation feature schema changed: {name}")
            feature_types[name] = dtype
            feature_fields[name] = table.schema.field(name)
        seen = set()
        for row in table.to_pylist():
            index = row["index"]
            if index in seen or index not in positions:
                raise ValueError("Annotation part has duplicate or unknown source indices")
            seen.add(index)
            original = source_rows[positions[index]]
            if any(row[name] != original[name] for name in INDEX_COLUMNS):
                raise ValueError(f"Annotation part source mapping changed at index {index}")
            target = by_index.setdefault(index, {})
            for name in names:
                value = row[name]
                if is_missing_value(value, feature_types[name], dense):
                    continue
                if name in target and not pa.scalar(target[name], type=feature_types[name]).equals(pa.scalar(value, type=feature_types[name])):
                    raise ValueError(f"Incremental result conflicts at index={index} feature={name}")
                target[name] = value
    selected = list(range(len(source))) if dense else sorted(positions[index] for index in by_index)
    result = source.take(pa.array(selected, type=pa.int64()))
    for name, dtype in sorted(feature_types.items()):
        missing = missing_value(dtype, dense)
        values = [by_index.get(source_rows[position]["index"], {}).get(name, missing) for position in selected]
        result = result.append_column(name, pa.array(values, type=dtype))
    if not dense:
        template = tables[0].schema
        schema = pa.schema([template.field(name) for name in INDEX_COLUMNS] + [feature_fields[name] for name in sorted(feature_fields)],
                           metadata=template.metadata)
        return pa.Table.from_arrays(result.columns, schema=schema)
    from dap.outputs.metadata import table_metadata

    return table_metadata(result, feature_types)
