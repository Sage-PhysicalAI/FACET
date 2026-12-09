"""Discover local/S3 datasets without descending into their media trees."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from dap.contracts import relative_key
from dap.storage.objects import ObjectStore


def discover(store: ObjectStore, scan: str = "", *, dataset_key: str | None = None) -> list[dict[str, Any]]:
    """Find datasets including the selected root; malformed candidates fail loudly."""
    if scan:
        relative_key(scan)
    pending = [(scan, 0)]
    datasets = []
    while pending:
        prefix, depth = pending.pop()
        if depth > 32:
            raise ValueError(f"Collection exceeds 32 directory levels: {prefix}")
        key = f"{prefix}/meta/info.json" if prefix else "meta/info.json"
        try:
            reference = store.stat(key)
        except FileNotFoundError:
            children = store.directories(prefix)
            pending.extend((child, depth + 1) for child in reversed(children)
                           if child.rsplit("/", 1)[-1] not in {"data", "videos", "meta"})
            continue
        info = json.loads(store.read(key, reference))
        if not isinstance(info, dict) or not str(info.get("codebase_version", "")).startswith("v3."):
            raise ValueError(f"Expected LeRobot v3 metadata: {key}")
        identity = prefix or dataset_key
        if not identity:
            raise ValueError("A single dataset at source.root_uri needs an explicit dataset_key")
        datasets.append({"key": relative_key(identity), "prefix": prefix,
                         "uri": store.uri + (f"/{prefix}" if prefix else ""),
                         "info": info, "info_ref": asdict(reference)})
    if not datasets:
        raise ValueError("No LeRobot datasets found")
    return sorted(datasets, key=lambda item: item["key"])
