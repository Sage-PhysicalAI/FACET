"""Two-pass episode similarity statistics using existing storage/worklist interfaces."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import io
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config.models import DatasetSchema
from ..config.validation import validate_dataset_config
from ..lerobot.meta import load_meta
from ..runner.work import build_work_items
from ..storage import open_storage, canonicalize_root_uri, is_s3_uri
from ..storage.artifacts import (
    ObjectCache,
    digest,
    split_uri,
    write_artifact,
    file_lock,
)
from ..utils.serialization import canonical_json_bytes
from .runner import checked_yaml, episode_batches, _check_output
from .episode_similarity import (
    FEATURE_VERSION,
    describe,
    normalize,
    select_representatives,
)


@dataclass
class SimilaritySchema:
    dataset: str = ""
    worklist: str | None = None
    output_uri: str = ""
    state_key: str = "observation.state"
    valid_key: str = "valid.state"
    alignment: str = "none"
    min_valid_ratio: float = 0.95
    max_gap_frames: int = 5
    distance_threshold: float = 0.05
    candidate_k: int = 20
    backend: str = "faiss"
    workers: int = 8
    threads: int = 8
    batch_size: int = 65536
    search_batch_size: int = 2048
    cache_dir: str = "/tmp/dfp-object-cache"
    cache_max_bytes: int = 20 * 1024**3


def compute_similarity(config_path):
    path = Path(config_path).resolve()
    cfg = checked_yaml(path, SimilaritySchema)
    if not cfg["dataset"] or not cfg["output_uri"]:
        raise ValueError("dataset and output_uri are required")
    if (
        cfg["alignment"] not in ("none", "translation")
        or cfg["backend"] not in ("faiss", "exact")
        or not np.isfinite(cfg["distance_threshold"])
        or cfg["distance_threshold"] < 0
        or not np.isfinite(cfg["min_valid_ratio"])
        or not 0 < cfg["min_valid_ratio"] <= 1
        or cfg["max_gap_frames"] < 0
        or any(
            cfg[k] < 1
            for k in (
                "candidate_k",
                "workers",
                "threads",
                "batch_size",
                "search_batch_size",
                "cache_max_bytes",
            )
        )
        or not cfg["state_key"]
        or cfg["state_key"] == cfg["valid_key"]
    ):
        raise ValueError("invalid similarity configuration")
    if cfg["backend"] == "faiss":
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "install data-filter-pipeline[similarity] for FAISS"
            ) from exc
    dataset = checked_yaml(path.parent / cfg["dataset"], DatasetSchema)
    validate_dataset_config(dataset)
    if cfg["worklist"]:
        from ..collection.worklist import load_worklist

        roots = [
            r["root_uri"]
            for r in load_worklist(path.parent / cfg["worklist"])["datasets"]
        ]
    else:
        roots = [dataset["root_uri"]]
    roots = sorted(canonicalize_root_uri(r) for r in roots)
    if not roots or len(roots) != len(set(roots)):
        raise ValueError("input roots must be nonempty and unique")
    output = cfg["output_uri"]
    output = (
        canonicalize_root_uri(output)
        if is_s3_uri(output)
        else str((path.parent / output).resolve())
    )
    output_root, filename = split_uri(output)
    if not filename.endswith(".json"):
        raise ValueError("output_uri must name a .json manifest")
    for root in roots:
        _check_output(root, output)
    cache = ObjectCache(
        path.parent / cfg["cache_dir"],
        cfg["cache_max_bytes"],
        max_downloads=max(4, cfg["workers"]),
    )
    extraction = {
        k: cfg[k]
        for k in (
            "state_key",
            "valid_key",
            "alignment",
            "min_valid_ratio",
            "max_gap_frames",
        )
    }
    extraction["feature_version"] = FEATURE_VERSION
    started = time.perf_counter()

    def scan(root):
        storage = open_storage(root)
        meta = load_meta(storage, dataset["duplicate_episode_policy"])
        if meta.features.get(cfg["state_key"], {}).get("shape") != [20]:
            raise ValueError(
                f"{root}: expected right10,left10 HiFi state with shape [20]"
            )
        if cfg["valid_key"] and cfg["valid_key"] not in meta.features:
            raise ValueError(f"{root}: missing validity feature {cfg['valid_key']}")
        snapshot = {k: asdict(v) for k, v in sorted(meta.snapshot.items())}
        identity = {
            "root_uri": root,
            "snapshot": snapshot,
            "extraction": extraction,
            "duplicate_episode_policy": dataset["duplicate_episode_policy"],
        }
        key = digest(identity)
        uri = output_root + "/episode-similarity-features/" + key + ".parquet"
        shard_root, shard_name = split_uri(uri)
        if not is_s3_uri(uri):
            Path(shard_root).mkdir(parents=True, exist_ok=True)
        store = open_storage(shard_root)
        if store.exists(shard_name):
            table = pq.read_table(io.BytesIO(store.get_bytes(shard_name)))
        else:
            specs = {"state": SimpleNamespace(source_key=cfg["state_key"])}
            if cfg["valid_key"]:
                specs["valid"] = SimpleNamespace(source_key=cfg["valid_key"])
            rows = [
                row
                for item in build_work_items(meta)
                for row in sorted(item.episode_rows, key=lambda r: r.dataset_from_index)
            ]
            vectors, quality, eligible = [], [], []
            count = 0
            for raw in episode_batches(storage, meta, specs, cache, cfg["batch_size"]):
                vector, q, ok = describe(
                    raw["state"],
                    raw.get("valid", np.ones(len(raw["state"]))),
                    meta.fps,
                    alignment=cfg["alignment"],
                    min_valid_ratio=cfg["min_valid_ratio"],
                    max_gap_frames=cfg["max_gap_frames"],
                )
                vectors.append(vector)
                quality.append(q)
                eligible.append(ok)
                count += 1
            if count != len(rows):
                raise ValueError("episode feature count mismatch")
            matrix = np.asarray(vectors, dtype=np.float32).reshape(-1, 256)
            table = pa.table(
                {
                    "episode_index": [r.episode_index for r in rows],
                    "length": [r.length for r in rows],
                    "quality": quality,
                    "eligible": eligible,
                    "feature": pa.FixedSizeListArray.from_arrays(
                        pa.array(matrix.ravel()), 256
                    ),
                }
            )
            buffer = io.BytesIO()
            pq.write_table(table, buffer)
            write_artifact(uri, buffer.getvalue())
        raw = store.get_bytes(shard_name)
        # Detect mutation while scanning, before publishing a reusable result.
        current = load_meta(storage, dataset["duplicate_episode_policy"])
        if snapshot != {k: asdict(v) for k, v in sorted(current.snapshot.items())}:
            raise ValueError("dataset changed during similarity scan")
        print(f"Similarity features: {root}: {len(table)} episodes", flush=True)
        return {
            "root_uri": root,
            "snapshot_sha256": digest(snapshot),
            "features_uri": uri,
            "features_sha256": hashlib.sha256(raw).hexdigest(),
        }, table

    with file_lock(cache.directory / (digest(output) + ".similarity.lock")):
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            results = list(pool.map(scan, roots))
        tables = [t for _, t in results]
        features = np.concatenate(
            [
                np.asarray(t["feature"].combine_chunks().values).reshape(-1, 256)
                for t in tables
            ]
        )
        quality = np.concatenate([np.asarray(t["quality"]) for t in tables])
        eligible = np.concatenate([np.asarray(t["eligible"]) for t in tables]).astype(
            bool
        )
        vectors, center, scale = normalize(features, eligible)
        representative, distances = select_representatives(
            vectors,
            quality,
            eligible,
            cfg["distance_threshold"],
            backend=cfg["backend"],
            candidate_k=cfg["candidate_k"],
            batch_size=cfg["search_batch_size"],
            threads=cfg["threads"],
        )
        locations = [
            (root, int(eid))
            for root, t in zip(roots, tables)
            for eid in t["episode_index"].to_pylist()
        ]
        analysis = {k: cfg[k] for k in ("distance_threshold", "candidate_k", "backend")}
        run_key = digest(
            {
                "sources": [s for s, _ in results],
                "analysis": analysis,
                "version": FEATURE_VERSION,
            }
        )
        sources, offset = [], 0
        for source, table in results:
            decisions = {}
            for i, (eid, length) in enumerate(
                zip(table["episode_index"].to_pylist(), table["length"].to_pylist()),
                offset,
            ):
                rep = int(representative[i])
                decisions[str(eid)] = {
                    "keep": rep == i,
                    "length": length,
                    "eligible": bool(eligible[i]),
                    "representative_root": locations[rep][0],
                    "representative_episode_index": locations[rep][1],
                    "distance": float(distances[i]),
                }
            uri = (
                output_root
                + "/"
                + filename
                + ".decisions/"
                + run_key
                + "/"
                + digest(source["root_uri"])
                + ".json"
            )
            raw = canonical_json_bytes({"decisions": decisions})
            write_artifact(uri, raw)
            sources.append(
                dict(
                    source,
                    decisions_uri=uri,
                    decisions_sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            offset += len(table)
        artifact = {
            "format_version": 1,
            "method": FEATURE_VERSION,
            "extraction": extraction,
            "analysis": analysis,
            "sources": sources,
            "center": center.tolist(),
            "scale": scale.tolist(),
            "total_episodes": len(features),
            "eligible_episodes": int(eligible.sum()),
            "dropped_episodes": int((representative != np.arange(len(features))).sum()),
        }
        raw = canonical_json_bytes(artifact)
        write_artifact(output, raw)
        print(f"similarity_sha256: {hashlib.sha256(raw).hexdigest()}", flush=True)
        print(f"Similarity elapsed: {time.perf_counter()-started:.2f}s", flush=True)
    return output
