"""Bounded host-local input cache shared by independently scheduled Actors."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from dap.contracts import ObjectRef, fingerprint
from dap.storage.objects import ObjectStore


def stage_input(store: ObjectStore, reference: ObjectRef, destination: Path, directory: Path, max_bytes: int) -> None:
    """Pin a cached immutable input with a hard link for the attempt's lifetime.

    Only downloads of the same object serialize. Eviction holds a short host
    lock and removes unpinned entries. In-flight attempts use scratch capacity
    separately from the bounded cache; oversized files bypass the cache.
    """
    from filelock import FileLock

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not max_bytes or reference.size > max_bytes:
        store.download(reference, destination)
        return
    directory.mkdir(parents=True, exist_ok=True)
    key = fingerprint({"uri": store.uri, "reference": asdict(reference)})
    entry = directory / f"{key}.object"
    with FileLock(str(directory / f".{key}.lock")):
        with FileLock(str(directory / ".cache.lock")):
            if entry.exists():
                if entry.stat().st_size != reference.size:
                    raise ValueError("Cached source size changed; clear the damaged cache entry")
                os.utime(entry)
                os.link(entry, destination)
                return
        # Download under the per-object lock, never the cache-wide eviction lock.
        store.download(reference, destination)
        with FileLock(str(directory / ".cache.lock")):
            entries = sorted(directory.glob("*.object"), key=lambda path: path.stat().st_mtime_ns)
            usage = sum(path.stat().st_size for path in entries)
            for path in entries:
                if usage + reference.size <= max_bytes:
                    break
                if path.stat().st_nlink == 1:
                    usage -= path.stat().st_size
                    path.unlink()
            if usage + reference.size <= max_bytes:
                os.link(destination, entry)
                entry.chmod(0o444)
