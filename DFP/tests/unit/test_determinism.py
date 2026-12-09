import json
from pathlib import Path

import pytest

from tests.support.golden import build_dataset, run_full_pipeline

ACCEPT = ("episodes.jsonl", "events.jsonl")


def _bytes(agg_dir):
    return {n: (agg_dir / n).read_bytes() for n in ACCEPT}


def _config_of(out_dir):
    return json.loads((out_dir / "manifest.json").read_text())["config"]


def test_serial_pool_identical(tmp_path):
    # Reuse one physical dataset because the local fingerprint includes mtime.
    ds_root = build_dataset(tmp_path / "ds")
    a = run_full_pipeline(tmp_path / "a", executor="serial", dataset_root=ds_root)
    b = run_full_pipeline(tmp_path / "b", executor="pool", dataset_root=ds_root)
    assert _bytes(a) == _bytes(b)
    # Execution strategy and output location do not affect the resolved config.
    assert _config_of(a) == _config_of(b)


def test_progress_mode_does_not_change_results(tmp_path, capsys):
    dataset_root = build_dataset(tmp_path / "ds")
    progress_off = run_full_pipeline(
        tmp_path / "off",
        dataset_root=dataset_root,
        progress_mode="off",
    )
    assert "dfp progress" not in capsys.readouterr().err

    progress_log = run_full_pipeline(
        tmp_path / "log",
        dataset_root=dataset_root,
        progress_mode="log",
    )
    log_output = capsys.readouterr().err
    assert "dfp progress state=start" in log_output
    assert "dfp progress state=complete" in log_output
    assert _bytes(progress_off) == _bytes(progress_log)
    assert _config_of(progress_off) == _config_of(progress_log)


def test_sharded_equals_single(tmp_path):
    # Reuse one physical dataset: config legitimately still records
    # partition.num_shards (1 vs 2), so byte equality -- not config equality --
    # is what proves partitioning no longer forks output identity.
    ds_root = build_dataset(tmp_path / "ds")
    a = run_full_pipeline(tmp_path / "a", num_shards=1, dataset_root=ds_root)
    b = run_full_pipeline(
        tmp_path / "b", num_shards=2, shard_indices=(0, 1), dataset_root=ds_root
    )
    assert _bytes(a) == _bytes(b)


def test_identity_null_vs_explicit_same_config(tmp_path):
    # Reuse the dataset so both runs have the same source fingerprint.
    ds_root = build_dataset(tmp_path / "ds")
    a = run_full_pipeline(tmp_path / "a", dataset_root=ds_root)
    b = run_full_pipeline(
        tmp_path / "b",
        dotlist=["pipeline.trend_alignment.threshold=0.65"],
        dataset_root=ds_root,
    )
    assert _config_of(a) == _config_of(b)


def test_fps_change_is_not_detected_by_dataset_counts(tmp_path):
    # Records the deliberate downgrade in the design spec §10.1: readable
    # counts catch re-uploads and added/removed episodes, not an in-place
    # metadata edit that leaves every count unchanged.
    def bump_fps(ds_root):
        p = ds_root / "meta" / "info.json"
        info = json.loads(p.read_text())
        info["fps"] = 25.0
        p.write_text(json.dumps(info, indent=4))

    a = run_full_pipeline(tmp_path / "a")
    b = run_full_pipeline(tmp_path / "b", mutate_dataset=bump_fps)
    counts_a = json.loads((a / "manifest.json").read_text())["dataset"]
    counts_b = json.loads((b / "manifest.json").read_text())["dataset"]
    assert counts_a["episodes"] == counts_b["episodes"]
    assert counts_a["frames"] == counts_b["frames"]


def test_multi_group_serial_pool_identical(tmp_path):
    dataset_root = build_dataset(tmp_path / "dataset")
    serial = run_full_pipeline(
        tmp_path / "serial",
        executor="serial",
        dataset_root=dataset_root,
        group_mode="multi",
    )
    pool = run_full_pipeline(
        tmp_path / "pool",
        executor="pool",
        dataset_root=dataset_root,
        group_mode="multi",
    )
    assert _bytes(serial) == _bytes(pool)
    assert _config_of(serial) == _config_of(pool)


def test_multi_group_sharded_equals_single(tmp_path):
    single = run_full_pipeline(
        tmp_path / "single",
        num_shards=1,
        group_mode="multi",
    )
    sharded = run_full_pipeline(
        tmp_path / "sharded",
        num_shards=2,
        shard_indices=(0, 1),
        group_mode="multi",
    )
    assert _bytes(single) == _bytes(sharded)


def test_direct_and_aggregate_produce_identical_result_directories(tmp_path):
    # run_shard's direct-output branch and run_aggregate are two independent
    # code paths that both publish a "result directory"; this is the
    # executable statement of the output contract -- every file must match
    # once the fields that legitimately differ are removed (created_at, and
    # partition / config.partition, which encode shard count). Routing the
    # shared dataset through a root containing a query string also makes this
    # catch the two producers disagreeing on root_uri redaction.
    ds_root = build_dataset(tmp_path / "ds?token=SECRET456")
    direct = run_full_pipeline(tmp_path / "direct", num_shards=1, dataset_root=ds_root)
    aggregated = run_full_pipeline(
        tmp_path / "aggregated",
        num_shards=2,
        shard_indices=(0, 1),
        dataset_root=ds_root,
    )

    assert (direct / "episodes.jsonl").read_bytes() == (
        aggregated / "episodes.jsonl"
    ).read_bytes()
    assert (direct / "events.jsonl").read_bytes() == (
        aggregated / "events.jsonl"
    ).read_bytes()

    direct_manifest = json.loads((direct / "manifest.json").read_text())
    aggregated_manifest = json.loads((aggregated / "manifest.json").read_text())
    for manifest in (direct_manifest, aggregated_manifest):
        manifest.pop("created_at")
        manifest.pop("partition")
        manifest["config"].pop("partition")
    assert direct_manifest == aggregated_manifest
    assert "SECRET456" not in json.dumps(direct_manifest)

    direct_summary = json.loads((direct / "summary.json").read_text())
    aggregated_summary = json.loads((aggregated / "summary.json").read_text())
    direct_summary.pop("partition")
    aggregated_summary.pop("partition")
    assert direct_summary == aggregated_summary


def test_group_order_and_min_slice_frames_change_config(tmp_path):
    dataset_root = build_dataset(tmp_path / "dataset")
    normal = run_full_pipeline(
        tmp_path / "normal",
        dataset_root=dataset_root,
        group_mode="multi",
    )
    reversed_groups = run_full_pipeline(
        tmp_path / "reversed",
        dataset_root=dataset_root,
        group_mode="multi_reversed",
    )
    threshold = run_full_pipeline(
        tmp_path / "threshold",
        dotlist=["min_slice_frames=8"],
        dataset_root=dataset_root,
        group_mode="multi",
    )
    assert _config_of(normal) != _config_of(reversed_groups)
    assert _config_of(normal) != _config_of(threshold)
    assert _config_of(reversed_groups) != _config_of(threshold)
