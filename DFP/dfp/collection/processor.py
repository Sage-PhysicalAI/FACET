"""Selection, preflight, and per-dataset execution for collection worklists."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import load_run_config
from ..runner.pipeline import run_shard
from ..runner.progress import validate_progress_options
from ..utils.validation import require_strict_int_at_least
from .scheduler import SupervisorSpec, process_entries_parallel
from .worklist import load_worklist, resolve_output_mapping


def _validate_config_output_workers(
    *, config: Path, output: Path, workers: int
) -> tuple[Path, Path]:
    config_path = Path(config)
    if not config_path.is_file():
        raise ValueError(f"config must be an existing file: {config_path}")

    output_path = Path(output)
    if not output_path.is_absolute():
        raise ValueError(f"output must be an absolute path: {output_path}")
    # Same predicate and wording ``validate_run_invocation`` applies later, so a
    # bad --workers reads identically whether it is caught here or by the run.
    require_strict_int_at_least(workers, "workers", 1)
    return config_path.resolve(), output_path.resolve()


def _require_single_shard(cfg: Any) -> None:
    if cfg.partition["num_shards"] != 1:
        raise ValueError(
            "collection processing requires partition.num_shards == 1, "
            f"got {cfg.partition['num_shards']!r}"
        )


def select_entries(
    entries: list[dict], *, index: int | None, start_index: int | None
) -> list[dict]:
    """Choose one contiguous portion of a validated worklist."""

    if index is not None and start_index is not None:
        raise ValueError("index and start_index cannot be used together")
    selector = index if index is not None else start_index
    if selector is not None:
        require_strict_int_at_least(selector, "collection index", 0)
        if selector >= len(entries):
            raise ValueError(
                f"collection index {selector} out of range for {len(entries)} entries"
            )
    if index is not None:
        return [entries[index]]
    if start_index is not None:
        return entries[start_index:]
    return entries


def resolve_entry_config(entry: dict, *, config: Path, output: Path, workers: int):
    """Resolve one collection entry into its single-shard run config.

    Returns the config plus the output parent the final results go under.
    """

    config_path, output_root = _validate_config_output_workers(
        config=config, output=output, workers=workers
    )
    output_parent, dataset_name = resolve_output_mapping(
        output_root, entry["relative_path"]
    )
    overrides = [
        f"dataset.name={json.dumps(dataset_name)}",
        f"dataset.root_uri={json.dumps(entry['root_uri'])}",
    ]
    # Shard 0 is the only shard a collection run may have. Asking for it
    # explicitly keeps the num_shards check below reachable: passing None makes
    # ``validate_run_invocation`` reject a sharded config first, with a
    # ``--shard-index`` hint that the collection CLI cannot act on.
    cfg = load_run_config(
        str(config_path),
        dotlist=overrides,
        shard_index=0,
        executor_kind="pool",
        workers=workers,
    )
    _require_single_shard(cfg)
    return cfg, output_parent


def process_entry(
    entry: dict,
    *,
    config: Path,
    output: Path,
    workers: int,
    progress: str,
    progress_interval: float,
    force: bool = False,
    run=run_shard,
) -> None:
    """Run exactly one collection dataset straight into its final output.

    Failure is always an exception; there is no unsuccessful return.
    """

    validate_progress_options(progress, progress_interval)
    cfg, output_parent = resolve_entry_config(
        entry, config=config, output=output, workers=workers
    )
    run(
        cfg,
        output_root=output_parent,
        force=force,
        progress_mode=progress,
        progress_interval=progress_interval,
        progress_context={"dataset_index": entry["index"]},
    )


def _process_spec(spec: SupervisorSpec) -> None:
    """Run one supervisor spec in-process; the scheduler's spawn work target."""

    process_entry(
        spec.entry,
        config=Path(spec.config),
        output=Path(spec.output),
        workers=spec.workers,
        progress=spec.progress,
        progress_interval=spec.progress_interval,
        force=spec.force,
    )


def process_worklist(
    *,
    worklist: Path,
    config: Path,
    output: Path,
    index: int | None,
    start_index: int | None,
    dataset_workers: int,
    workers: int,
    progress: str,
    progress_interval: float,
    force: bool = False,
) -> int:
    """Load, preflight, and process the selected datasets from a worklist.

    Every dataset runs in its own supervisor process, including at
    ``dataset_workers == 1``: a hard crash while processing one dataset then
    fails that index alone instead of taking the whole batch with it.
    """

    require_strict_int_at_least(dataset_workers, "dataset_workers", 1)
    payload = load_worklist(worklist)
    entries = select_entries(payload["datasets"], index=index, start_index=start_index)
    validate_progress_options(progress, progress_interval)
    # Preflight only: a bad config, output root, or shard count must fail before
    # any supervisor is spawned. The resolved values are rebuilt per dataset.
    resolve_entry_config(entries[0], config=config, output=output, workers=workers)

    # Concurrent supervisors share one stderr, so an interactive bar would be
    # overwritten; a run that can only ever have one supervisor keeps it.
    if min(dataset_workers, len(entries)) > 1:
        if progress == "bar":
            raise ValueError(
                "progress mode 'bar' is not supported with parallel datasets"
            )
        scheduled_progress = "log" if progress == "auto" else progress
    else:
        scheduled_progress = progress

    return process_entries_parallel(
        entries,
        work=_process_spec,
        config=config,
        output=output,
        dataset_workers=dataset_workers,
        workers=workers,
        progress=scheduled_progress,
        progress_interval=progress_interval,
        force=force,
    )
