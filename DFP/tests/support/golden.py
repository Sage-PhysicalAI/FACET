"""Shared fixtures for golden, determinism, and concurrency tests."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tests.support.confighelper import write_configs
from tests.support.v3fixture import build_v3_dataset, simple_episode


def _normalize_single_group_nonfinite_fields(fields: list[str]) -> list[str]:
    slice_metrics = ".slices[0].metrics"
    preprocessing = f"{slice_metrics}.preprocessing"
    normalized: list[str] = []
    for path in fields:
        if path.startswith("stages.") and preprocessing in path:
            suffix = path.split(preprocessing, 1)[1]
            if not suffix or suffix.startswith((".", "[")):
                continue
        if path.startswith("stages.") and slice_metrics in path:
            path = path.replace(slice_metrics, ".metrics", 1)
        normalized.append(path)
    return sorted(normalized)


def normalize_single_group_v3_episode(row: dict) -> dict:
    normalized = deepcopy(row)
    normalized.pop("groups")
    normalized.pop("video_segments", None)
    normalized.pop("video_error", None)
    stages: dict[str, dict] = {}
    for stage_name, stage in normalized["stages"].items():
        slices = stage.get("slices", [])
        if len(slices) != 1:
            raise AssertionError(
                f"single-group stage {stage_name!r} has {len(slices)} slices"
            )
        slice_row = slices[0]
        metrics = deepcopy(slice_row.get("metrics", {}))
        metrics.pop("preprocessing", None)
        stage_row = {"status": stage["status"], "metrics": metrics}
        if "error" in stage:
            stage_row["error"] = stage["error"]
        stages[stage_name] = stage_row
    normalized["stages"] = stages
    if "nonfinite_fields" in normalized:
        fields = _normalize_single_group_nonfinite_fields(
            normalized["nonfinite_fields"]
        )
        if fields:
            normalized["nonfinite_fields"] = fields
        else:
            normalized.pop("nonfinite_fields")
    return normalized


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_frozen_dataset(root: Path) -> None:
    """Build a deterministic dataset covering representative edge cases."""
    episodes = [simple_episode(0, T=80, seed=100)]
    spike = simple_episode(1, T=80, seed=101)
    spike["state"][40, 0] += 5.0  # Isolated spike.
    episodes.append(spike)
    still = simple_episode(2, T=100, seed=102)
    for key in ("state", "action"):
        still[key][:20] = still[key][20]
        still[key][80:] = still[key][79]  # Static head and tail.
    episodes.append(still)
    lagged = simple_episode(3, T=80, seed=103)
    lagged["action"] = np.roll(lagged["action"], 5, axis=0)
    episodes.append(lagged)
    episodes.append(
        {"index": 4, "state": np.zeros((60, 7)), "action": np.zeros((60, 7))}
    )  # Fully static.
    nan_ep = simple_episode(5, T=80, seed=105)
    nan_ep["state"][:, 3] = np.nan  # Entirely non-finite dimension.
    episodes.append(nan_ep)
    episodes.append(simple_episode(6, T=6, seed=106))  # Short episode.
    episodes.append(simple_episode(7, T=80, seed=107))
    partial = simple_episode(8, T=80, seed=108)
    partial["state"][20:25, 1] = np.nan
    partial["state"][55, 2] = np.inf
    partial["action"][:4, 0] = np.nan
    partial["action"][-3:, 4] = -np.inf
    episodes.append(partial)
    build_v3_dataset(
        root,
        episodes,
        files=[[0, 1, 2, 3], [4, 5, 6, 7, 8]],
    )


def build_dataset(root: Path) -> Path:
    """Build a physical dataset and return its root path.

    Reusing this path keeps the dataset fingerprint stable across executor and
    output-root comparisons because local fingerprints include modification
    times.
    """
    root = Path(root)
    make_frozen_dataset(root)
    return root


@dataclass
class GoldenEnv:
    run_yaml: Path
    out_root: Path
    ds_root: Path


def prepare_env(
    root: Path,
    mutate_dataset=None,
    dataset_root: Path | None = None,
    group_mode: str = "single",
) -> GoldenEnv:
    if dataset_root is not None:
        ds_root = Path(dataset_root)
    else:
        ds_root = root / "dataset"
        make_frozen_dataset(ds_root)
    if mutate_dataset:
        mutate_dataset(ds_root)
    run_yaml = Path(write_configs(root / "cfg", group_mode=group_mode))
    ds = root / "cfg" / "datasets" / "ds.yaml"
    ds.write_text(ds.read_text().replace("/nonexistent/synth_ds", str(ds_root)))
    run_yaml.write_text(run_yaml.read_text().replace("/tmp/out", str(root / "out")))
    return GoldenEnv(
        run_yaml=run_yaml, out_root=root / "out" / "synth_ds", ds_root=ds_root
    )


def run_direct(
    env: GoldenEnv,
    *,
    dotlist=(),
    executor="serial",
    progress_mode="off",
    force=False,
) -> Path:
    """Run a single-shard pipeline straight into the final output directory."""
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    full = list(dotlist) + ["partition.num_shards=1", f"executor.kind={executor}"]
    cfg = load_run_config(str(env.run_yaml), dotlist=full)
    return run_shard(
        cfg,
        output_root=env.out_root.parent,
        force=force,
        progress_mode=progress_mode,
    )


def run_sharded(
    env: GoldenEnv,
    work: Path,
    *,
    num_shards: int,
    shard_indices=(0,),
    dotlist=(),
    executor="serial",
    progress_mode="off",
) -> Path:
    """Run the selected shards into a work root and return that root."""
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    full = list(dotlist) + [
        f"partition.num_shards={num_shards}",
        f"executor.kind={executor}",
    ]
    for shard in shard_indices:
        cfg = load_run_config(str(env.run_yaml), dotlist=full, shard_index=shard)
        run_shard(cfg, work_root=work, shard_index=shard, progress_mode=progress_mode)
    return work


def run_full_pipeline(
    root: Path,
    *,
    dotlist=(),
    num_shards=1,
    shard_indices=(0,),
    executor="serial",
    mutate_dataset=None,
    dataset_root: Path | None = None,
    group_mode: str = "single",
    progress_mode: str = "off",
) -> Path:
    env = prepare_env(
        root, mutate_dataset, dataset_root=dataset_root, group_mode=group_mode
    )
    if num_shards == 1:
        return run_direct(
            env, dotlist=dotlist, executor=executor, progress_mode=progress_mode
        )
    from dfp.runner.aggregate import run_aggregate

    work = run_sharded(
        env,
        root / "work",
        num_shards=num_shards,
        shard_indices=shard_indices,
        dotlist=dotlist,
        executor=executor,
        progress_mode=progress_mode,
    )
    return run_aggregate(work, env.out_root.parent)
