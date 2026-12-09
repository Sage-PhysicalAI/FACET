"""Local POSIX backend with conditional reads guarded by two fstat calls."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .base import (
    MAX_OBJECT_BYTES,
    DatasetChangedError,
    ObjectInfo,
    ObjectMissingError,
    StorageError,
    parquet_table,
    validate_relpath,
)


class LocalStorage:
    def __init__(self, root: str, max_object_bytes: int = MAX_OBJECT_BYTES) -> None:
        self._root = Path(root).resolve()
        if not self._root.is_dir():
            raise StorageError(f"storage root not a directory: {root}")
        self._max_bytes = max_object_bytes

    @property
    def root_path(self) -> Path:
        return self._root

    def provenance(self) -> dict[str, str]:
        return {"kind": "local"}

    def _abspath(self, relpath: str) -> Path:
        validate_relpath(relpath)
        path = (self._root / relpath).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError(f"relpath escapes storage root: {relpath!r}")
        return path

    def exists(self, relpath: str) -> bool:
        return self._abspath(relpath).is_file()

    def _info_from_stat(self, relpath: str, st: os.stat_result) -> ObjectInfo:
        return ObjectInfo(
            relpath=relpath,
            size=st.st_size,
            etag=None,
            version_id=None,
            mtime_ns=st.st_mtime_ns,
            inode=st.st_ino,
            device=st.st_dev,
        )

    def stat(self, relpath: str) -> ObjectInfo:
        path = self._abspath(relpath)
        try:
            return self._info_from_stat(relpath, path.stat())
        except FileNotFoundError:
            raise ObjectMissingError(relpath) from None

    def list_objects(self, prefix: str, suffix: str | None = None) -> list[ObjectInfo]:
        base = self._abspath(prefix.rstrip("/")) if prefix else self._root
        if not base.is_dir():
            return []
        out = []
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            # rglob follows file symlinks, so recheck every resolved target and
            # exclude metadata for targets outside the storage root.
            if not path.resolve().is_relative_to(self._root):
                continue
            rel = path.relative_to(self._root).as_posix()
            if suffix and not rel.endswith(suffix):
                continue
            out.append(self._info_from_stat(rel, path.stat()))
        return out

    def list_dirs(self, relprefix: str) -> list[str]:
        base = self._abspath(relprefix.rstrip("/")) if relprefix else self._root
        if not base.is_dir():
            return []
        # ``is_dir`` follows symlinks, so recheck every symlinked target and drop
        # the ones outside the storage root, exactly as ``list_objects`` does.
        # Listing one would hand the caller a name whose every subsequent read
        # raises out of ``_abspath``, aborting a traversal instead of skipping.
        # ``base`` is already resolved and inside the root, so a non-symlinked
        # child cannot escape and is spared the full realpath walk.
        return sorted(
            p.name
            for p in base.iterdir()
            if p.is_dir()
            and (not p.is_symlink() or p.resolve().is_relative_to(self._root))
        )

    def get_bytes(self, relpath: str, *, expect: ObjectInfo | None = None) -> bytes:
        path = self._abspath(relpath)
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            if expect is not None:
                raise DatasetChangedError(
                    f"{relpath}: snapshot object disappeared before read"
                ) from None
            raise ObjectMissingError(relpath) from None
        try:
            pre = os.fstat(fd)
            if pre.st_size > self._max_bytes:
                raise StorageError(
                    f"{relpath}: size {pre.st_size} exceeds max_object_bytes {self._max_bytes}"
                )
            if expect is not None:
                observed = (pre.st_dev, pre.st_ino, pre.st_size, pre.st_mtime_ns)
                wanted = (expect.device, expect.inode, expect.size, expect.mtime_ns)
                if observed != wanted:
                    raise DatasetChangedError(f"{relpath}: pre-fstat != expect")
            buf = bytearray()
            while len(buf) < pre.st_size:
                chunk = os.read(fd, min(1 << 20, pre.st_size - len(buf)))
                if not chunk:
                    break
                buf += chunk
            data = bytes(buf)
            post = os.fstat(fd)
            if (post.st_dev, post.st_ino, post.st_size, post.st_mtime_ns) != (
                pre.st_dev,
                pre.st_ino,
                pre.st_size,
                pre.st_mtime_ns,
            ):
                raise DatasetChangedError(f"{relpath}: object changed during read")
            if len(data) != pre.st_size:
                error_type = DatasetChangedError if expect is not None else StorageError
                raise error_type(
                    f"{relpath}: short read ({len(data)} != {pre.st_size})"
                )
            return data
        finally:
            os.close(fd)

    def get_json(self, relpath: str, *, expect: ObjectInfo | None = None) -> Any:
        return json.loads(self.get_bytes(relpath, expect=expect).decode("utf-8"))

    def read_parquet(
        self,
        relpath: str,
        columns: list[str] | None = None,
        *,
        optional_columns: list[str] | None = None,
        expect: ObjectInfo | None = None,
    ):
        data = self.get_bytes(relpath, expect=expect)
        return parquet_table(data, columns, optional_columns)
