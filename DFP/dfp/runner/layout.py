"""Output and work directory layout, completion markers, and config matching."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

from ..io import results as io_results
from ..io.results import OUTPUT_SCHEMA_VERSION
from ..utils.serialization import canonical_json

MANIFEST_NAME = "manifest.json"
COMPLETE_NAME = "_COMPLETE.json"
EPISODES_NAME = "episodes.jsonl"
EVENTS_NAME = "events.jsonl"
SUMMARY_NAME = "summary.json"
CONFIG_NAME = "config.json"


def utc_timestamp() -> str:
    """The single `created_at` format every manifest and marker is stamped with."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def dataset_dir(root: Path, dataset_name: str) -> Path:
    return Path(root) / dataset_name


def shards_root(work_root: Path, dataset_name: str) -> Path:
    return dataset_dir(work_root, dataset_name) / "shards"


def shard_name(shard_index: int) -> str:
    """The on-disk directory name for a shard.

    This padding is a wire format: run_aggregate compares the name it builds
    here against directory names read back off disk, so widening it in one
    place alone would make every aggregation reject every existing shard.
    """
    return f"shard_{shard_index:04d}"


def shard_dir(work_root: Path, dataset_name: str, shard_index: int) -> Path:
    return shards_root(work_root, dataset_name) / shard_name(shard_index)


def dataset_counts(meta) -> dict[str, int]:
    """Readable dataset-state markers that replace the SHA-256 fingerprint.

    These detect a re-upload or an added/removed episode, but not an in-place
    edit that leaves every count unchanged. That limit is deliberate and
    recorded in the design spec.
    """
    return {
        "episodes": len(meta.episodes),
        "frames": sum(row.length for row in meta.episodes),
        "meta_files": sum(
            1 for relpath in meta.snapshot if relpath.startswith("meta/")
        ),
    }


# Fields compared to decide whether the dataset changed between runs.
# meta_files is recorded for audit but excluded from the comparison: an
# unrelated file landing in meta/ must not force a rerun.
COMPARED_COUNT_FIELDS = ("episodes", "frames")


def counts_match(a: dict | None, b: dict | None) -> bool:
    """Compare the dataset-state counts that decide whether a rerun is needed."""
    if a is None or b is None:
        return False
    return all(a.get(field) == b.get(field) for field in COMPARED_COUNT_FIELDS)


def _as_persisted(value: Any) -> Any:
    """Normalize a live config to the shape it takes after a JSON round-trip.

    Integer dict keys become strings when written to disk, and sort_keys orders
    the original keys -- so an in-memory config and its own persisted copy sort
    differently once a mapping has both one- and two-digit integer keys (e.g. a
    trend_alignment dim_map for a 14-DoF arm). Comparing both sides in
    persisted form removes that asymmetry.
    """
    return json.loads(canonical_json(value))


def config_key(value: Any) -> str:
    """Canonicalize a resolved config so equal keys mean equal configs.

    Exposed separately from config_matches so a caller comparing many configs
    against one base -- run_aggregate, over every shard in a work root -- can
    canonicalize the base once instead of once per comparison.
    """
    return canonical_json(_as_persisted(value))


def config_matches(a: Any, b: Any) -> bool:
    """Compare two resolved configs. canonical_json sorts keys, so key order
    differences in the source YAML are immune; list order is not."""
    return config_key(a) == config_key(b)


def _flatten(tree: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(tree, dict):
        for key in sorted(tree):
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten(tree[key], child)
    elif isinstance(tree, list):
        for index, item in enumerate(tree):
            yield from _flatten(item, f"{prefix}[{index}]")
    else:
        yield prefix, tree


def _describe_config(value: Any) -> str:
    return "<present>" if isinstance(value, dict) else "<missing or unreadable>"


def config_diff(a: Any, b: Any, *, label_a: str, label_b: str) -> str:
    """Render the first differing field path so the operator can act on it."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        # A non-dict side flattens to a single entry under the empty path, and
        # the loop below would render it as a blank field name that identifies
        # nothing. Callers that know which file is unreadable should say so
        # themselves; this only keeps the generic rendering honest.
        return (
            f"  <whole config>:\n"
            f"    {label_a}: {_describe_config(a)}\n"
            f"    {label_b}: {_describe_config(b)}"
        )
    flat_a = dict(_flatten(_as_persisted(a)))
    flat_b = dict(_flatten(_as_persisted(b)))
    missing = "<missing>"
    for path in sorted(set(flat_a) | set(flat_b)):
        left = flat_a.get(path, missing)
        right = flat_b.get(path, missing)
        if left != right:
            return f"  {path}:\n    {label_a}: {left}\n    {label_b}: {right}"
    return "  (no field-level difference; list order may still differ)"


def read_json_dict(directory: Path, name: str) -> dict | None:
    """Return a parsed JSON object from a directory, or None when unusable.

    Serves both completion markers and config.json. An unreadable file is
    treated as absent so a half-written directory is overwritten rather than
    mistaken for a finished result.
    """
    try:
        payload = json.loads((Path(directory) / name).read_text(encoding="utf-8"))
    except (
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        json.JSONDecodeError,
        UnicodeDecodeError,
    ):
        return None
    return payload if isinstance(payload, dict) else None


def build_manifest(
    *,
    dataset_name: str,
    root_uri: str,
    counts: dict[str, int],
    config: Any,
    num_shards: int,
    completed_shards: int,
    complete: bool,
    created_at: str,
) -> dict:
    """Build a result manifest.

    `complete` is supplied rather than derived from the two counts: a work root
    holding a hand-edited shard_index outside [0, num_shards) can reach
    completed_shards == num_shards while a shard in range is still absent, and
    only the caller knows which indices it actually found. Callers reuse the
    returned "partition" block for summary.json so the two files cannot
    disagree about the same run.
    """
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "dataset": {"name": dataset_name, "root_uri": root_uri, **counts},
        "config": config,
        "partition": {
            "num_shards": num_shards,
            "completed_shards": completed_shards,
            "complete": complete,
        },
        "created_at": created_at,
    }


def paths_overlap(a: Path, b: Path) -> bool:
    """Whether two resolved paths are the same directory or nest one inside the
    other. `is_relative_to` is reflexive, so equality needs no separate term."""
    return a.is_relative_to(b) or b.is_relative_to(a)


def validate_input_output_disjoint(root_uri: Any, target: Path) -> None:
    """Refuse a destination that overlaps the dataset's own root.

    Takes the root URI rather than an open Storage so run_aggregate, which
    never opens the dataset, shares this guard with run_shard instead of
    going without one. A URI that arrives here from a resolved-config snapshot
    has been through redact_tree, so a local root whose own name carries a
    query string compares as a different path and the guard passes -- the same
    blind spot redaction already imposes on every other consumer of a
    persisted root_uri.
    """
    from ..storage import is_s3_uri

    if not isinstance(root_uri, str) or is_s3_uri(root_uri):
        return
    dataset_root = Path(root_uri).resolve()
    output_root = Path(target).resolve()
    if paths_overlap(output_root, dataset_root):
        raise ValueError(
            "local dataset input and output paths must be disjoint: "
            f"dataset={dataset_root}, output={output_root}"
        )


def validate_work_output_disjoint(work_dataset_dir: Path, target: Path) -> None:
    """Refuse an aggregation target that overlaps the work root it merges.

    `dfp aggregate --work W --output W` resolves the target to W/<dataset>,
    which is the directory already holding shards/. publish_result would then
    drop its four files in beside it, and the published directory silently
    stops being the "exactly four files, safe to ship as-is" set that
    publish_result, docs/outputs.md and the README all promise. Worse, the
    next aggregation reads that manifest, finds it up to date and skips, so
    the pollution is never noticed.

    Only the two dataset directories are compared, not the roots: a target
    beside the shards (--work W --output W/final) publishes a clean directory
    and stays allowed.
    """
    work_dir = Path(work_dataset_dir).resolve()
    out_dir = Path(target).resolve()
    if paths_overlap(out_dir, work_dir):
        raise ValueError(
            "aggregation work and output paths must be disjoint: "
            f"work={work_dir}, output={out_dir}"
        )


def publish_directory(
    target: Path,
    *,
    episode_rows: list[dict],
    events: list[dict],
    payload_name: str,
    payload: dict,
    marker_name: str,
    marker: dict,
) -> None:
    """Write one four-file generation, its completion marker last.

    The marker is what every reader uses to decide a directory is finished, so
    it is removed before any payload is rewritten and written only after every
    payload has landed: a crash mid-publication must leave a directory that
    reruns replace rather than skip. Both destinations -- a published result
    (summary.json + manifest.json) and a work-root shard (config.json +
    _COMPLETE.json) -- go through here so they cannot drift apart on
    publication order.
    """
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    marker_path = target / marker_name
    marker_path.unlink(missing_ok=True)
    io_results.write_jsonl_atomic(target / EPISODES_NAME, episode_rows)
    io_results.write_jsonl_atomic(target / EVENTS_NAME, events)
    io_results.write_json_atomic(target / payload_name, payload)
    io_results.write_json_atomic(marker_path, marker)


def publish_result(
    target: Path,
    *,
    episode_rows: list[dict],
    events: list[dict],
    summary: dict,
    manifest: dict,
) -> None:
    """Publish the four-file result directory, manifest last.

    Both producers (run_shard's direct-output branch and run_aggregate) call
    this so they cannot drift apart on publication shape.

    Deliberately does not take a lock: a locked-only-during-publish file would
    violate the "exactly four files" contract for a directory whose stated
    purpose is being shipped to colleagues as-is. Two concurrent writers to the
    same result directory can therefore still interleave; that window is
    unguarded by design here (unlike the shard path, which does hold a lock and
    is not a shipped artifact).
    """
    publish_directory(
        target,
        episode_rows=episode_rows,
        events=events,
        payload_name=SUMMARY_NAME,
        payload=summary,
        marker_name=MANIFEST_NAME,
        marker=manifest,
    )


def mismatch_reason(
    *,
    label_a: str,
    label_b: str,
    config_a: Any,
    config_b: Any,
    counts_a: dict | None,
    counts_b: dict | None,
    schema_version_a: Any = None,
    schema_version_b: Any = None,
    completed_shards_a: Any = None,
    completed_shards_b: Any = None,
) -> str | None:
    """Render the actual differing dimension behind a mismatch, config last.

    Returns None when the two sides agree on every dimension, which is exactly
    the condition for skipping an already-finished target. Callers therefore
    ask once instead of spelling the same comparison twice -- as a boolean to
    decide "skip", then again as arguments to render "why not" -- two lists
    that could only be kept in sync by hand.

    Dataset counts, schema version, and completed_shards are reachable
    mismatch causes that are not config differences. Falling through to
    config_diff for those reports "(no field-level difference; list order
    may still differ)" and points the operator nowhere; this renders the
    dimension that actually differs instead, falling back to config_diff only
    when the configs themselves genuinely differ.
    """
    lines: list[str] = []
    if schema_version_a != schema_version_b:
        lines.append(
            f"  schema_version:\n    {label_a}: {schema_version_a}\n"
            f"    {label_b}: {schema_version_b}"
        )
    if not counts_match(counts_a, counts_b):
        for field in COMPARED_COUNT_FIELDS:
            old = (counts_a or {}).get(field)
            new = (counts_b or {}).get(field)
            if old != new:
                lines.append(
                    f"  dataset.{field}:\n    {label_a}: {old}\n    {label_b}: {new}"
                )
    if completed_shards_a != completed_shards_b:
        lines.append(
            f"  completed_shards:\n    {label_a}: {completed_shards_a}\n"
            f"    {label_b}: {completed_shards_b}"
        )
    if lines:
        return "\n".join(lines)
    if config_matches(config_a, config_b):
        return None
    return config_diff(config_a, config_b, label_a=label_a, label_b=label_b)
