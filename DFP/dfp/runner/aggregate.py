"""Merge shard results from a work root into the final output directory."""

from __future__ import annotations

from pathlib import Path

from ..io.results import assign_event_seq, read_jsonl, summarize
from ..utils.validation import is_strict_int, is_strict_int_at_least
from . import layout


def _discover_dataset_name(work_root: Path) -> str:
    """Infer the single dataset directory a work root holds."""
    candidates = sorted(
        entry.name for entry in Path(work_root).iterdir() if (entry / "shards").is_dir()
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"work root must hold exactly one dataset, found {candidates}"
        )
    return candidates[0]


def _load_shards(work_root: Path, dataset_name: str) -> list[tuple[str, dict, dict]]:
    """Return (shard_id, marker, config) for each completed shard, index-ordered."""
    root = layout.shards_root(work_root, dataset_name)
    if not root.is_dir():
        raise RuntimeError(f"no shards directory under {root}")
    loaded: list[tuple[str, dict, dict]] = []
    for entry in sorted(root.iterdir()):
        marker = layout.read_json_dict(entry, layout.COMPLETE_NAME)
        if marker is None:
            continue
        config = layout.read_json_dict(entry, layout.CONFIG_NAME)
        if config is None:
            raise RuntimeError(
                f"{entry.name}: completion marker without {layout.CONFIG_NAME}"
            )
        loaded.append((entry.name, marker, config))
    return loaded


def _validate_consistency(shards: list[tuple[str, dict, dict]]) -> tuple[int, dict]:
    """Check every shard agrees on config, dataset state, and partition size.

    Returns the partition size and the base shard's dataset counts, so the
    counts reach run_aggregate already checked instead of through a bare
    subscript that would surface a hand-edited marker as "error: 'dataset'",
    naming neither the shard nor the file.
    """
    base_id, base_marker, base_config = shards[0]
    num_shards = base_marker.get("num_shards")
    if not is_strict_int_at_least(num_shards, 1):
        raise RuntimeError(f"{base_id}: num_shards must be an integer >= 1")
    base_counts = base_marker.get("dataset")
    if not isinstance(base_counts, dict):
        raise RuntimeError(
            f"{base_id}: {layout.COMPLETE_NAME} records no 'dataset' counts"
        )
    base_schema_version = base_marker.get("output_schema_version")
    if base_schema_version != layout.OUTPUT_SCHEMA_VERSION:
        raise RuntimeError(
            f"{base_id} was written with output_schema_version "
            f"{base_schema_version}, current dfp requires "
            f"{layout.OUTPUT_SCHEMA_VERSION}; rerun this work root's shards "
            "with the current dfp version"
        )
    # Canonicalizing the base once keeps the loop's cost linear in the shard
    # count; config_matches would redo it on both sides of every comparison.
    base_config_key = layout.config_key(base_config)
    for shard_id, marker, config in shards[1:]:
        if layout.config_key(config) != base_config_key:
            raise RuntimeError(
                f"{shard_id} config differs from {base_id}\n"
                + layout.config_diff(
                    base_config, config, label_a=base_id, label_b=shard_id
                )
                + "\nthis work root may have been reused by two different jobs"
            )
        if not layout.counts_match(marker.get("dataset"), base_counts):
            raise RuntimeError(
                f"{shard_id} saw {marker.get('dataset', {}).get('episodes')} "
                f"episodes, {base_id} saw "
                f"{base_counts.get('episodes')}; "
                "the dataset changed while the run was in flight"
            )
        if marker.get("num_shards") != num_shards:
            raise RuntimeError(f"{shard_id}: num_shards differs from {base_id}")
        if marker.get("output_schema_version") != base_schema_version:
            raise RuntimeError(
                f"{shard_id} was written with output_schema_version "
                f"{marker.get('output_schema_version')}, {base_id} with "
                f"{base_schema_version}; this work root may hold shards written "
                "by two different dfp versions"
            )
    return num_shards, base_counts


def run_aggregate(
    work_root: Path,
    output_root: Path,
    *,
    force: bool = False,
    allow_incomplete: bool = False,
) -> Path:
    work_root = Path(work_root)
    output_root = Path(output_root)
    dataset_name = _discover_dataset_name(work_root)
    shards = _load_shards(work_root, dataset_name)
    if not shards:
        raise RuntimeError(f"no completed shards under {work_root}")
    num_shards, counts = _validate_consistency(shards)

    present = set()
    for shard_id, marker, _ in shards:
        index = marker.get("shard_index")
        if not is_strict_int(index) or layout.shard_name(index) != shard_id:
            raise RuntimeError(f"{shard_id}: shard_index mismatch")
        if index in present:
            raise RuntimeError(f"{shard_id}: duplicate shard")
        present.add(index)
    missing = [layout.shard_name(i) for i in range(num_shards) if i not in present]
    if missing:
        if not allow_incomplete:
            raise RuntimeError(
                f"missing {len(missing)} shard(s): {', '.join(missing)}; "
                "rerun them, or pass --allow-incomplete"
            )
        # A shard is absent here whether it never ran or its marker became
        # unreadable, and the second case is recoverable. Naming the shards
        # keeps that decision visible instead of leaving the operator with a
        # zero exit code and a silently short result.
        print(
            f"--allow-incomplete: {len(missing)} shard(s) absent, their episodes "
            f"are omitted: {', '.join(missing)}",
            flush=True,
        )

    base_config = shards[0][2]
    target = layout.dataset_dir(output_root, dataset_name)
    layout.validate_input_output_disjoint(base_config["dataset"]["root_uri"], target)
    layout.validate_work_output_disjoint(
        layout.dataset_dir(work_root, dataset_name), target
    )
    existing = layout.read_json_dict(target, layout.MANIFEST_NAME)
    if existing is not None and not force:
        reason = layout.mismatch_reason(
            label_a="existing",
            label_b="this aggregation",
            config_a=existing.get("config"),
            config_b=base_config,
            counts_a=existing.get("dataset"),
            counts_b=counts,
            schema_version_a=existing.get("schema_version"),
            schema_version_b=layout.OUTPUT_SCHEMA_VERSION,
            completed_shards_a=existing.get("partition", {}).get("completed_shards"),
            completed_shards_b=len(present),
        )
        if reason is None:
            print(f"results already up to date, skipping: {target}", flush=True)
            return target
        raise ValueError(
            f"{target} exists and differs from this aggregation:\n"
            + reason
            + "\nuse a different --output path, or pass --force to overwrite"
        )

    merged_rows: list[dict] = []
    merged_events: list[dict] = []
    root = layout.shards_root(work_root, dataset_name)
    for shard_id, marker, _ in shards:
        rows = read_jsonl(root / shard_id / layout.EPISODES_NAME)
        if len(rows) != marker.get("episode_count"):
            raise RuntimeError(f"{shard_id}: episode_count mismatch")
        merged_rows.extend(rows)
        merged_events.extend(read_jsonl(root / shard_id / layout.EVENTS_NAME))

    merged_rows.sort(key=lambda row: row["episode_index"])
    indices = [row["episode_index"] for row in merged_rows]
    if len(indices) != len(set(indices)):
        raise RuntimeError("duplicate episode_index across shards")
    merged_events = assign_event_seq(merged_events)

    manifest = layout.build_manifest(
        dataset_name=dataset_name,
        root_uri=base_config["dataset"]["root_uri"],
        counts=counts,
        config=base_config,
        num_shards=num_shards,
        completed_shards=len(present),
        complete=not missing,
        created_at=layout.utc_timestamp(),
    )
    summary = summarize(merged_rows)
    summary["partition"] = manifest["partition"]
    layout.publish_result(
        target,
        episode_rows=merged_rows,
        events=merged_events,
        summary=summary,
        manifest=manifest,
    )
    return target
