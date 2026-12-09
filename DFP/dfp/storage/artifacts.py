"""Pinned artifacts and bounded streaming downloads."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from . import is_s3_uri, open_storage
from .base import DatasetChangedError, validate_relpath
from ..utils.serialization import canonical_json_bytes

_CACHE_TIMINGS = {}


def cache_timings(reset=False):
    value = dict(_CACHE_TIMINGS)
    if reset:
        _CACHE_TIMINGS.clear()
    return value


def _record(name, value=1):
    _CACHE_TIMINGS[name] = _CACHE_TIMINGS.get(name, 0) + value


def digest(value):
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def split_uri(uri):
    if is_s3_uri(uri):
        from .s3 import parse_storage_uri, format_storage_uri

        section, bucket, key = parse_storage_uri(uri)
        if "/" not in key:
            return format_storage_uri(section, bucket, ""), key
        prefix, name = key.rsplit("/", 1)
        return format_storage_uri(section, bucket, prefix), name
    path = Path(uri).resolve()
    return str(path.parent), path.name


def read_artifact(uri, sha256):
    root, name = split_uri(uri)
    raw = open_storage(root).get_bytes(name)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("artifact SHA-256 mismatch")
    return json.loads(raw)


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        start = time.perf_counter()
        fcntl.flock(lock, fcntl.LOCK_EX)
        _record("lock_wait_seconds", time.perf_counter() - start)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class ObjectCache:
    """Shared-host disk LRU; active consumers lock files against eviction."""

    def __init__(self, directory, max_bytes=20 * 1024**3, max_downloads=4):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.max_downloads = max_downloads
        if max_bytes < 1 or max_downloads < 1:
            raise ValueError("cache budget and download concurrency must be positive")

    def _reserved(self):
        total = 0
        for path in self.directory.glob("*.reserve"):
            with path.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    total += int(path.read_text())
                else:
                    # The owner died. Its stable per-object lock is retained.
                    key = path.stem
                    for temporary in self.directory.glob(key + ".part-*"):
                        temporary.unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
        return total

    def _make_room(self, size):
        if size > self.max_bytes:
            raise ValueError("object exceeds cache_max_bytes")
        reserved = self._reserved()
        files = sorted(
            self.directory.glob("*.object"), key=lambda p: p.stat().st_mtime_ns
        )
        used = sum(p.stat().st_size for p in files)
        for candidate in files:
            if used + reserved + size <= self.max_bytes:
                break
            with candidate.open("rb") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                used -= candidate.stat().st_size
                candidate.unlink()
        if used + reserved + size > self.max_bytes:
            raise ValueError(
                "cache budget exhausted by files in use or downloads; increase cache_max_bytes"
            )

    @contextmanager
    def _download_slot(self):
        deadline = time.monotonic() + 300
        held = None
        while held is None:
            for i in range(self.max_downloads):
                handle = (self.directory / f".slot-{i}.lock").open("a+b")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held = handle
                    break
                except BlockingIOError:
                    handle.close()
            if held is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("cache download slot wait exceeded")
                time.sleep(0.05)
        try:
            yield
        finally:
            held.close()

    def _open_hit(self, target):
        if not target.exists():
            return None
        handle = target.open("rb")
        fcntl.flock(handle, fcntl.LOCK_SH)
        os.utime(target, None)
        return handle

    @contextmanager
    def local_file(self, storage, relpath, expect=None):
        validate_relpath(relpath)
        info = expect or storage.stat(relpath)
        if hasattr(storage, "root_path"):
            path = storage._abspath(relpath)
            if storage.stat(relpath) != info:
                raise DatasetChangedError("local object changed before read")
            yield path
            if storage.stat(relpath) != info:
                raise DatasetChangedError("local object changed during read")
            return
        key = digest(
            {
                "bucket": storage._bucket,
                "key": storage._key(relpath),
                "provenance": storage.provenance(),
                "object": asdict(info),
            }
        )
        target = self.directory / (key + ".object")
        with file_lock(self.directory / ".download.lock"):
            handle = self._open_hit(target)
        if handle is None:
            _record("object_misses")
            with file_lock(self.directory / (key + ".lock")):
                with file_lock(self.directory / ".download.lock"):
                    handle = self._open_hit(target)
                if handle is None:
                    with self._download_slot():
                        reservation = self.directory / (key + ".reserve")
                        with file_lock(self.directory / ".download.lock"):
                            self._make_room(info.size)
                            reserved_handle = reservation.open("w+b")
                            fcntl.flock(reserved_handle, fcntl.LOCK_EX)
                            reserved_handle.write(str(info.size).encode())
                            reserved_handle.flush()
                            fd, temporary = tempfile.mkstemp(
                                dir=self.directory, prefix=key + ".part-"
                            )
                        try:
                            start = time.perf_counter()
                            with os.fdopen(fd, "wb") as out:
                                storage.download_to(relpath, out, expect=info)
                                out.flush()
                                os.fsync(out.fileno())
                            _record("download_seconds", time.perf_counter() - start)
                            _record("download_bytes", info.size)
                            if Path(temporary).stat().st_size != info.size:
                                raise DatasetChangedError(
                                    "download size differs from pinned object"
                                )
                            with file_lock(self.directory / ".download.lock"):
                                os.replace(temporary, target)
                                reservation.unlink(missing_ok=True)
                                handle = self._open_hit(target)
                        finally:
                            with file_lock(self.directory / ".download.lock"):
                                Path(temporary).unlink(missing_ok=True)
                                reservation.unlink(missing_ok=True)
                                reserved_handle.close()
        else:
            _record("object_hits")
        try:
            yield target
        finally:
            handle.close()


class GeneratedCache:
    """Bounded derived artifacts; generation is per-key, readers pin entries.

    The budget applies to published artifacts. Each active generator can also
    hold one temporary output; abandoned temporary outputs are reclaimed.
    Stable lock files are deliberately retained to avoid split lock identities.
    """

    def __init__(self, directory, max_bytes, suffix):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.suffix = suffix
        if max_bytes < 1:
            raise ValueError("derived cache budget must be positive")

    def _cleanup(self):
        for temporary in self.directory.glob("*.part-*"):
            key = temporary.name.split(".part-", 1)[0]
            with (self.directory / (key + ".lock")).open("a+b") as owner:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                temporary.unlink(missing_ok=True)

    @contextmanager
    def get(self, key, build):
        target = self.directory / (key + self.suffix)
        with file_lock(self.directory / (key + ".lock")):
            with file_lock(self.directory / ".budget.lock"):
                self._cleanup()
                if target.exists():
                    handle = target.open("rb")
                    fcntl.flock(handle, fcntl.LOCK_SH)
                    os.utime(target, None)
                    _record("derived_hits")
                else:
                    handle = None
            if handle is None:
                _record("derived_misses")
                fd, temporary = tempfile.mkstemp(
                    dir=self.directory, prefix=key + ".part-"
                )
                os.close(fd)
                try:
                    build(Path(temporary))
                    size = Path(temporary).stat().st_size
                    if size > self.max_bytes:
                        raise ValueError("derived artifact exceeds cache budget")
                    with file_lock(self.directory / ".budget.lock"):
                        files = sorted(
                            self.directory.glob("*" + self.suffix),
                            key=lambda p: p.stat().st_mtime_ns,
                        )
                        used = sum(p.stat().st_size for p in files)
                        for candidate in files:
                            if used + size <= self.max_bytes:
                                break
                            with candidate.open("rb") as active:
                                try:
                                    fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                except BlockingIOError:
                                    continue
                                used -= candidate.stat().st_size
                                candidate.unlink()
                        if used + size > self.max_bytes:
                            raise ValueError(
                                "derived cache budget exhausted by files in use"
                            )
                        os.replace(temporary, target)
                        handle = target.open("rb")
                        fcntl.flock(handle, fcntl.LOCK_SH)
                finally:
                    Path(temporary).unlink(missing_ok=True)
        try:
            yield target
        finally:
            handle.close()


def write_artifact(uri, raw):
    """Commit complete statistics once; identical retries are safe on local/S3."""
    root, name = split_uri(uri)
    if is_s3_uri(uri):
        storage = open_storage(root)
        if storage.exists(name):
            if storage.get_bytes(name) != raw:
                raise ValueError("statistics output differs; use a new output_uri")
            return
        try:
            storage.put_bytes_if_absent(name, raw)
        except DatasetChangedError:
            # Another publisher, or a successful PUT whose response was lost.
            if storage.get_bytes(name) != raw:
                raise ValueError(
                    "statistics output differs; use a new output_uri"
                ) from None
        return
    target = Path(root) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=root, prefix=".quantiles-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                raise ValueError(
                    "statistics output differs; use a new output_uri"
                ) from None
    finally:
        os.unlink(temporary)
