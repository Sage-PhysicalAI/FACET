"""Storage protocol and path-safety boundaries."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.parquet as pq

MAX_OBJECT_BYTES = 2 * 1024**3


class StorageError(Exception):
    pass


class ObjectMissingError(StorageError):
    pass


class DatasetChangedError(StorageError):
    pass


class StorageAuthError(StorageError):
    pass


@dataclass(frozen=True)
class ObjectInfo:
    relpath: str
    size: int
    etag: str | None
    version_id: str | None
    mtime_ns: int | None
    inode: int | None = None
    device: int | None = None


def validate_bare_uri(uri: str) -> str:
    """Reject query strings, fragments, and whitespace in a storage URI.

    Root URIs reach worklists, manifests, logs, and error text, so anything
    that can carry a credential or a volatile parameter must not survive into
    them. Every backend applies the same rule.
    """
    if any(ch.isspace() for ch in uri) or "?" in uri or "#" in uri:
        raise ValueError(f"query, fragment, or whitespace in uri: {uri!r}")
    return uri


def validate_relpath(relpath: str) -> str:
    if not relpath:
        raise ValueError("empty relpath")
    if "\\" in relpath:
        raise ValueError(f"backslash in relpath: {relpath!r}")
    if relpath.startswith("/"):
        raise ValueError(f"absolute relpath: {relpath!r}")
    parts = relpath.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"non-canonical relpath: {relpath!r}")
    return relpath


def parquet_table(
    data: bytes,
    columns: list[str] | None = None,
    optional_columns: list[str] | None = None,
) -> pa.Table:
    """Read parquet bytes, adding whichever optional columns the file carries.

    Every backend's read_parquet reduces to this once the bytes are in hand, so
    the optional-column semantics live here rather than once per backend.
    """
    parquet = pq.ParquetFile(io.BytesIO(data))
    if optional_columns and columns is not None:
        available = set(parquet.schema_arrow.names)
        columns = columns + [
            name
            for name in optional_columns
            if name in available and name not in columns
        ]
    return parquet.read(columns=columns)


@runtime_checkable
class Storage(Protocol):
    def provenance(self) -> dict[str, Any]: ...
    def exists(self, relpath: str) -> bool: ...
    def stat(self, relpath: str) -> ObjectInfo: ...
    def list_objects(
        self, prefix: str, suffix: str | None = None
    ) -> list[ObjectInfo]: ...
    def list_dirs(self, relprefix: str) -> list[str]: ...
    def get_bytes(self, relpath: str, *, expect: ObjectInfo | None = None) -> bytes: ...
    def get_json(self, relpath: str, *, expect: ObjectInfo | None = None) -> Any: ...
    def read_parquet(
        self,
        relpath: str,
        columns: list[str] | None = None,
        *,
        optional_columns: list[str] | None = None,
        expect: ObjectInfo | None = None,
    ) -> pa.Table: ...
