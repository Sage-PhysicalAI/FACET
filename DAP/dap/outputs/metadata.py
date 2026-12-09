"""Arrow-to-Hugging-Face metadata with each output contract's list convention."""

from __future__ import annotations

import json
from typing import Any, Iterable

import pyarrow as pa

CALIBRATION_FEATURE_MARKERS = (".camera_pose.", ".ee_trace.")


def table_metadata(table: pa.Table, feature_names: Iterable[str]) -> pa.Table:
    """Attach the feature-metadata convention of the node that owns ``feature_names``.

    Camera calibration publishes fixed camera vectors and variable endpoint lists
    with its own sequence convention; other tables use the Hugging Face one.
    """
    if any(marker in name for name in feature_names for marker in CALIBRATION_FEATURE_MARKERS):
        return calibration_metadata(table)
    return add_huggingface_metadata(table)


def calibration_metadata(table: pa.Table) -> pa.Table:
    """Describe variable lists and fixed vectors without transposing list-of-struct."""
    def feature(dtype: pa.DataType) -> dict[str, Any] | list[Any]:
        """Encode the existing calibration convention for each nested Arrow type."""
        if pa.types.is_list(dtype):
            return [feature(dtype.value_type)]
        if pa.types.is_fixed_size_list(dtype):
            return {"feature": feature(dtype.value_type), "length": dtype.list_size, "_type": "Sequence"}
        if pa.types.is_struct(dtype):
            return {field.name: feature(field.type) for field in dtype}
        return hf_feature(dtype)

    metadata = dict(table.schema.metadata or {})
    metadata[b"huggingface"] = json.dumps({"info": {"features": {field.name: feature(field.type) for field in table.schema}}}, separators=(",", ":")).encode()
    return table.replace_schema_metadata(metadata)


def hf_feature(arrow_type: pa.DataType) -> dict[str, Any]:
    """Describe native Arrow values using Hugging Face List metadata."""
    if pa.types.is_list(arrow_type):
        return {"feature": hf_feature(arrow_type.value_type), "_type": "List"}
    if pa.types.is_fixed_size_list(arrow_type):
        return {
            "feature": hf_feature(arrow_type.value_type),
            "length": arrow_type.list_size,
            "_type": "List",
        }
    if pa.types.is_string(arrow_type):
        return {"dtype": "string", "_type": "Value"}
    if pa.types.is_binary(arrow_type):
        return {"dtype": "binary", "_type": "Value"}
    if pa.types.is_boolean(arrow_type):
        return {"dtype": "bool", "_type": "Value"}
    if pa.types.is_struct(arrow_type):
        return {field.name: hf_feature(field.type) for field in arrow_type}
    if pa.types.is_float32(arrow_type):
        return {"dtype": "float32", "_type": "Value"}
    if pa.types.is_float64(arrow_type):
        return {"dtype": "float64", "_type": "Value"}
    if any(check(arrow_type) for check in (pa.types.is_int8, pa.types.is_int16, pa.types.is_int32, pa.types.is_int64,
                                             pa.types.is_uint8, pa.types.is_uint16, pa.types.is_uint32, pa.types.is_uint64)):
        return {"dtype": str(arrow_type), "_type": "Value"}
    raise TypeError(f"unsupported annotation Arrow type: {arrow_type}")


def add_huggingface_metadata(table: pa.Table) -> pa.Table:
    """Attach feature descriptions while retaining unrelated schema metadata."""
    features = {field.name: hf_feature(field.type) for field in table.schema}
    payload = json.dumps(
        {"info": {"features": features}}, separators=(",", ":")
    ).encode()
    metadata = dict(table.schema.metadata or {})
    metadata[b"huggingface"] = payload
    return table.replace_schema_metadata(metadata)
