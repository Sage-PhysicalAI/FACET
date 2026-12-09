"""Global quantile computation: one coordinator, bounded batches, pinned output."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from ..config.models import DatasetSchema
from ..config.source import load_yaml, strict_merge, validate_layer
from ..config.validation import validate_dataset_config
from ..lerobot.signal_config import (
    build_signal_specs,
    validate_signal_specs,
    validate_signal_features,
    serialize_signal_spec,
)
from ..lerobot.signals import build_signal, derive_layout
from ..lerobot.meta import load_meta, flatten_feature_names
from ..runner.work import build_work_items
from ..security import reject_credential_keys
from ..storage import open_storage, canonicalize_root_uri, is_s3_uri
from ..storage.artifacts import (
    ObjectCache,
    digest,
    file_lock,
    split_uri,
    write_artifact,
)
from ..utils.serialization import canonical_json_bytes
from .grouping import GroupingSchema, validate_grouping, select_group
from .quantiles import TailQuantiles


@dataclass
class DeviceConfig:
    dataset: str = ""
    columns: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class QuantileSchema:
    dataset_name: str = ""
    dataset: str = ""
    worklist: str | None = None
    output_uri: str = ""
    grouping: GroupingSchema = field(default_factory=GroupingSchema)
    device_configs: dict[str, DeviceConfig] = field(default_factory=dict)
    cache_dir: str = "/tmp/dfp-object-cache"
    cache_max_bytes: int = 20 * 1024**3
    expected_rows: int = 40000000
    tail_fraction: float = 0.02
    batch_size: int = 65536
    columns: dict[str, list[int]] = field(default_factory=dict)


def checked_yaml(path, schema):
    raw = load_yaml(Path(path))
    reject_credential_keys(raw)
    validate_layer(raw, schema, str(path))
    return strict_merge(schema, raw)


def selected_contract(specs, layouts, columns):
    contract = {}
    for name, dims in sorted(columns.items()):
        layout = layouts[name]
        if not dims or len(set(dims)) != len(dims):
            raise ValueError(f"{name}: dimensions must be nonempty and unique")
        for dim in dims:
            if type(dim) is not int or not 0 <= dim < len(layout.final_names):
                raise ValueError(f"{name}: dimension out of range: {dim}")
            if layout.final_roles[dim] == "gripper":
                raise ValueError(f"{name}: gripper dimensions must be excluded")
        contract[name] = {
            "spec": serialize_signal_spec(specs[name]),
            "names": layout.final_names,
            "roles": layout.final_roles,
            "dims": dims,
        }
    return contract


def episode_batches(storage, meta, specs, cache, batch_size):
    """Stream Parquet batches; assemble at most one episode for rotations.

    Requires rows ordered by episode/global index, as standard LeRobot exports.
    Validates frame continuity and all selected episode lengths.
    """
    keys = sorted({s.source_key for s in specs.values()})
    for item in build_work_items(meta):
        rows = sorted(item.episode_rows, key=lambda r: r.dataset_from_index)
        with cache.local_file(
            storage, item.relpath, meta.snapshot[item.relpath]
        ) as path:
            parquet = pq.ParquetFile(path)
            names = parquet.schema_arrow.names
            index_key = "index" if "index" in names else "episode_index"
            if index_key not in names:
                raise ValueError("data needs index or episode_index")
            row_pos, count = 0, 0
            parts = {key: [] for key in keys}
            for batch in parquet.iter_batches(
                batch_size=batch_size,
                columns=list(dict.fromkeys(keys + ["frame_index", index_key])),
            ):
                table = batch.to_pydict()
                ids = np.asarray(table[index_key])
                frames = np.asarray(table["frame_index"])
                cursor = 0
                while cursor < len(ids):
                    if row_pos >= len(rows):
                        raise ValueError("unexpected rows outside episode metadata")
                    row = rows[row_pos]
                    take = min(row.length - count, len(ids) - cursor)
                    sel = slice(cursor, cursor + take)
                    expected = (
                        np.arange(
                            row.dataset_from_index + count,
                            row.dataset_from_index + count + take,
                        )
                        if index_key == "index"
                        else np.full(take, row.episode_index)
                    )
                    if not np.array_equal(ids[sel], expected) or not np.array_equal(
                        frames[sel], np.arange(count, count + take)
                    ):
                        raise ValueError(
                            "Quantile computation requires contiguous episode rows matching metadata"
                        )
                    for key in keys:
                        parts[key].append(
                            np.asarray(table[key][sel], dtype=np.float64).reshape(
                                take, -1
                            )
                        )
                    cursor += take
                    count += take
                    if count == row.length:
                        yield {
                            name: np.concatenate(parts[spec.source_key], axis=0)
                            for name, spec in specs.items()
                        }
                        parts = {key: [] for key in keys}
                        count = 0
                        row_pos += 1
            if count or row_pos != len(rows):
                raise ValueError("incomplete Parquet episode rows")


def _load_definition(path, selection):
    if not selection["dataset"] or not selection["columns"]:
        raise ValueError("each statistics group requires dataset and explicit columns")
    dataset = checked_yaml(path.parent / selection["dataset"], DatasetSchema)
    validate_dataset_config(dataset)
    all_specs = build_signal_specs(dataset["signals"])
    validate_signal_specs(all_specs)
    if set(selection["columns"]) - set(all_specs):
        raise ValueError("statistics columns reference unknown signals")
    return dataset, {name: all_specs[name] for name in selection["columns"]}


def _check_output(root, output):
    if is_s3_uri(output):
        if is_s3_uri(root):
            from ..storage.s3 import parse_storage_uri

            _, bucket, prefix = parse_storage_uri(root)
            _, out_bucket, key = parse_storage_uri(output)
            if bucket == out_bucket and (
                not prefix or key == prefix or key.startswith(prefix + "/")
            ):
                raise ValueError("statistics output must be outside input root")
    else:
        from ..runner.layout import validate_input_output_disjoint

        validate_input_output_disjoint(root, Path(output))


def _scan_group(
    sources, dataset, specs, columns, cache, batch_size, capacity, contract
):
    accumulators = {
        name: {d: TailQuantiles(capacity) for d in dims}
        for name, dims in columns.items()
    }
    total = 0
    pending = {name: [] for name in specs}
    pending_rows = 0

    def flush():
        for name, chunks in pending.items():
            if not chunks:
                continue
            values = np.concatenate(chunks, axis=0)
            for column, dim in enumerate(columns[name]):
                accumulators[name][dim].update(values[:, column])
            chunks.clear()

    for source in sources:
        storage = open_storage(source["root_uri"])
        meta = load_meta(storage, dataset["duplicate_episode_policy"])
        if {k: asdict(v) for k, v in sorted(meta.snapshot.items())} != source[
            "snapshot"
        ]:
            from ..storage import DatasetChangedError

            raise DatasetChangedError("dataset changed after quantile preflight")
        layouts = {
            n: derive_layout(s, flatten_feature_names(meta.features[s.source_key]))
            for n, s in specs.items()
        }
        for raw in episode_batches(storage, meta, specs, cache, batch_size):
            length = len(next(iter(raw.values())))
            selected = {}
            for name, spec in specs.items():
                # Statistics and filtering must use the same dataset signal
                # mapping and conversion rules (dimensions, order, units,
                # and rotation representation). Persist spec/layout for the
                # filter to reject mismatches before applying thresholds.
                data = build_signal(raw[name], spec, layouts[name])
                dims = columns[name]
                values = data.values[:, dims].copy()
                values[~(data.finite_mask[:, dims] & data.valid_dims[dims])] = np.nan
                selected[name] = values
            for start in range(0, length, batch_size):
                end = min(length, start + batch_size)
                for name in specs:
                    pending[name].append(selected[name][start:end].copy())
                pending_rows += end - start
                if pending_rows >= batch_size:
                    flush()
                    pending_rows = 0
            total += length
        print(
            f"Quantile computation scanned {total} group frames: {source['root_uri']}",
            flush=True,
        )
    flush()
    return {
        "total_frames": total,
        "signals": {
            name: dict(
                contract[name],
                quantiles={str(d): a.finalize() for d, a in dims.items()},
            )
            for name, dims in accumulators.items()
        },
    }


def compute_quantiles(config_path):
    path = Path(config_path).resolve()
    cfg = checked_yaml(path, QuantileSchema)
    if not cfg["dataset_name"].strip() or not cfg["output_uri"]:
        raise ValueError("compute-quantiles requires dataset_name and output_uri")
    if (
        cfg["expected_rows"] < 1
        or cfg["batch_size"] < 1
        or not math.isfinite(cfg["tail_fraction"])
        or not 0.01 < cfg["tail_fraction"] <= 0.5
        or cfg["cache_max_bytes"] < 1
    ):
        raise ValueError(
            "invalid expected_rows, batch_size, tail_fraction or cache_max_bytes"
        )
    validate_grouping(cfg["grouping"])
    grouped = cfg["grouping"]["mode"] == "path_component"
    if grouped:
        if cfg["dataset"] or cfg["columns"]:
            raise ValueError(
                "path_component grouping uses device_configs, not top-level dataset/columns"
            )
        if not cfg["worklist"] or set(cfg["device_configs"]) != set(
            cfg["grouping"]["devices"]
        ):
            raise ValueError(
                "device_configs must cover every device and worklist is required"
            )
        selections = cfg["device_configs"]
    else:
        if cfg["device_configs"]:
            raise ValueError("single grouping cannot declare device_configs")
        selections = {"default": {"dataset": cfg["dataset"], "columns": cfg["columns"]}}
    definitions = {
        name: _load_definition(path, selection)
        for name, selection in selections.items()
    }
    if cfg["worklist"]:
        from ..collection.worklist import load_worklist

        roots = [
            entry["root_uri"]
            for entry in load_worklist(path.parent / cfg["worklist"])["datasets"]
        ]
    else:
        roots = [definitions["default"][0]["root_uri"]]
    roots = sorted(canonicalize_root_uri(root) for root in roots)
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("input roots must be nonempty and unique")
    output = cfg["output_uri"]
    output = (
        canonicalize_root_uri(output)
        if is_s3_uri(output)
        else str((path.parent / output).resolve())
    )
    output_root, filename = split_uri(output)
    if not filename or not filename.endswith(".json"):
        raise ValueError("output_uri must name a .json file")
    assigned = {name: [] for name in selections}
    for root in roots:
        _check_output(root, output)
        assigned[select_group(root, cfg["grouping"])].append(root)
    if any(not values for values in assigned.values()):
        raise ValueError("configured device has no input roots")
    inputs, contracts = {}, {}
    for group, group_roots in assigned.items():
        dataset, specs = definitions[group]
        inputs[group] = []
        for root in group_roots:
            meta = load_meta(open_storage(root), dataset["duplicate_episode_policy"])
            validate_signal_features(specs, meta.features)
            layouts = {
                n: derive_layout(s, flatten_feature_names(meta.features[s.source_key]))
                for n, s in specs.items()
            }
            contract = selected_contract(specs, layouts, selections[group]["columns"])
            if group in contracts and contracts[group] != contract:
                raise ValueError(f"incompatible signal layouts within group {group}")
            contracts[group] = contract
            inputs[group].append(
                {
                    "root_uri": root,
                    "snapshot": {
                        k: asdict(v) for k, v in sorted(meta.snapshot.items())
                    },
                }
            )
    identity = {
        "dataset_name": cfg["dataset_name"],
        "grouping": cfg["grouping"],
        "statistics": {
            key: cfg[key] for key in ("expected_rows", "tail_fraction", "batch_size")
        },
        "signals": contracts,
        "inputs": inputs,
        "duplicate_episode_policies": {
            g: d[0]["duplicate_episode_policy"] for g, d in definitions.items()
        },
    }
    fingerprint = digest(identity)
    cache = ObjectCache(path.parent / cfg["cache_dir"], cfg["cache_max_bytes"])
    with file_lock(cache.directory / (digest(output) + ".quantiles.lock")):
        if not is_s3_uri(output):
            Path(output_root).mkdir(parents=True, exist_ok=True)
        destination = open_storage(output_root)
        if destination.exists(filename):
            old = destination.get_json(filename)
            if old.get("format_version") != 2 or old.get("fingerprint") != fingerprint:
                raise ValueError("statistics output differs; use a new output_uri")
            expected_digest = old.pop("payload_sha256", None)
            if expected_digest != digest(old):
                raise ValueError("statistics artifact checksum mismatch")
            # Reuse a completed result without rescanning numeric data. The
            # payload digest excludes itself; the filter pins the whole file.
            existing = destination.get_bytes(filename)
            restored = dict(old, payload_sha256=expected_digest)
            if existing != canonical_json_bytes(restored):
                raise ValueError("statistics artifact changed during reuse")
            print(
                f"statistics_sha256: {hashlib.sha256(existing).hexdigest()}", flush=True
            )
            return output
        capacity = math.ceil(cfg["expected_rows"] * cfg["tail_fraction"]) + 2
        # Process groups sequentially: capacity uses the same global row budget,
        # but only one group's tail arrays need to be resident at a time.
        groups = {
            group: _scan_group(
                inputs[group],
                *definitions[group],
                selections[group]["columns"],
                cache,
                cfg["batch_size"],
                capacity,
                contracts[group],
            )
            for group in sorted(selections)
        }
        artifact = {
            "format_version": 2,
            "dataset_name": cfg["dataset_name"],
            "fingerprint": fingerprint,
            "method": "linear",
            "grouping": cfg["grouping"],
            "total_frames": sum(g["total_frames"] for g in groups.values()),
            "capacity_per_tail": capacity,
            "groups": groups,
            "provenance": identity,
        }
        # A single completed JSON is the commit unit. No successful artifact is
        # written if any input, group, column or finalization fails.
        artifact["payload_sha256"] = digest(artifact)
        raw = canonical_json_bytes(artifact)
        write_artifact(output, raw)
        print(f"statistics_sha256: {hashlib.sha256(raw).hexdigest()}", flush=True)
    return output
