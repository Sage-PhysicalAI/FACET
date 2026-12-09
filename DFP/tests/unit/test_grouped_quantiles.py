"""End-to-end quantile grouping, immutable artifacts and filter routing."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from botocore.exceptions import ClientError
from omegaconf.errors import ConfigKeyError

from dfp.cli import main
from dfp.collection.discovery import discover_to_worklist
from dfp.config import load_run_config
from dfp.config.source import strict_merge
from dfp.filters.base import StageStatus
from dfp.filters.extreme_value import (
    ExtremeValueSchema,
    ExtremeValueFilter,
    _resolve,
    _bind,
    _validate,
    _runtime,
)
from dfp.lerobot.reader import _build_episode
from dfp.lerobot.signal_config import build_signal_specs
from dfp.lerobot.signals import derive_layout
from dfp.config.models import DatasetSchema
from dfp.runner.pipeline import run_shard
from dfp.statistics.grouping import select_group
from dfp.statistics.runner import compute_quantiles
from dfp.storage.artifacts import write_artifact
from dfp.storage import StorageAuthError
from tests.support.v3fixture import build_v3_dataset
from tests.unit.test_compute_quantiles import setup_quantiles
from tests.unit.test_sudden_change import _episode


@pytest.mark.parametrize("all_constant", [True, False])
def test_equal_quantiles_use_standard_interval(all_constant):
    cfg = strict_merge(ExtremeValueSchema, {})
    cfg.update(
        statistics={
            "state": {
                "dims": [0, 1],
                "quantiles": {
                    "0": {"q1": 5.0, "q99": 5.0},
                    "1": {"q1": 0.0, "q99": 0.0 if all_constant else 10.0},
                },
            }
        },
        statistics_group="default",
        statistics_dataset="test",
    )
    # Equal bounds retain exactly the bound; other values and NaN/Inf fail.
    ep = _episode([[5, 0], [999, 0], [np.nan, 0], [np.inf, 0], [5, 5], [5, 0]])
    result = ExtremeValueFilter("extreme", cfg).evaluate(ep)
    assert cfg["not_applicable_policy"] == "filter"
    assert result.status is StageStatus.PASS
    assert result.metrics["signals"]["state"]["0"] == {
        "lower": 5.0,
        "upper": 5.0,
        "flagged": 3,
    }
    if all_constant:
        assert result.keep_segments == [[0, 1], [5, 6]]
        assert result.metrics["flagged_frames"] == 4
    else:
        assert result.keep_segments == [[0, 1], [4, 6]]
        assert result.metrics["flagged_frames"] == 3
    expected_events = [(0, 1, 3)] + ([(1, 4, 1)] if all_constant else [])
    assert [
        (e["dim"], e["frame_index"], e["length"]) for e in result.events
    ] == expected_events


def test_extreme_schema_rejects_removed_zero_range_tolerance():
    with pytest.raises(ConfigKeyError, match="zero_range_tolerance"):
        strict_merge(ExtremeValueSchema, {"zero_range_tolerance": 0.1})


def write_yaml(path, obj):
    path.write_text(yaml.safe_dump(obj))
    return path


def make_root(root, offset=0, width=2):
    values = np.column_stack([np.arange(101) + offset + d for d in range(width)])
    # Two episodes share one physical file. Task boundaries must not reset stats.
    build_v3_dataset(
        root,
        [
            {"index": 0, "state": values[:50], "action": values[:50] + 10},
            {"index": 1, "state": values[50:], "action": values[50:] + 10},
        ],
        state_dim=width,
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=2, total_frames=101)
    info_path.write_text(json.dumps(info))
    return {
        "name": "test",
        "root_uri": str(root),
        "signals": {
            "state": {"source_key": "observation.state"},
            "action": {"source_key": "action"},
        },
    }


def test_single_group_exact_quantiles_and_alpha_boundary(tmp_path):
    """Typical case 1: 101 rows -> [1,99], alpha=.1 -> [-8.8,108.8]."""
    dataset = make_root(tmp_path / "ABC/train/task")
    write_yaml(tmp_path / "dataset.yaml", dataset)
    cfg_path = write_yaml(
        tmp_path / "stats.yaml",
        {
            "dataset_name": "ABC-130K",
            "dataset": "dataset.yaml",
            "output_uri": "out/q1_q99.json",
            "expected_rows": 101,
            "batch_size": 17,
            "cache_dir": str(tmp_path / "cache"),
            "columns": {"state": [0], "action": [0]},
        },
    )
    artifact_path = Path(compute_quantiles(cfg_path))
    raw = artifact_path.read_bytes()
    artifact = json.loads(raw)
    assert artifact["capacity_per_tail"] == 5
    signals = artifact["groups"]["default"]["signals"]
    assert signals["state"]["quantiles"]["0"] == {"q1": 1.0, "q99": 99.0, "count": 101}
    assert signals["action"]["quantiles"]["0"] == {
        "q1": 11.0,
        "q99": 109.0,
        "count": 101,
    }
    cfg = _bind(
        _resolve(
            strict_merge(
                ExtremeValueSchema,
                {
                    "statistics_uri": str(artifact_path),
                    "statistics_sha256": hashlib.sha256(raw).hexdigest(),
                },
            ),
            tmp_path / "filter.yaml",
        ),
        dataset,
    )
    specs = build_signal_specs(strict_merge(DatasetSchema, dataset)["signals"])
    layouts = {
        n: derive_layout(s, ["joint_0.pos", "gripper.pos"]) for n, s in specs.items()
    }
    _validate("extreme", cfg, specs)
    _runtime("extreme", cfg, layouts)
    margin = 0.1 * (99 - 1)
    lo, hi = 1 - margin, 99 + margin
    state = np.column_stack(([lo, hi, lo - 0.01, hi + 0.01, np.nan, 50], np.zeros(6)))
    action = np.column_stack(([50, 50, 50, 50, 50, 200], np.zeros(6)))
    ep = _build_episode(
        index=0,
        raw_by_signal={"state": state, "action": action},
        specs=specs,
        layouts=layouts,
        fps=30,
    )
    result = ExtremeValueFilter("extreme", cfg).evaluate(ep)
    assert cfg["alpha"] == 0.1
    assert result.keep_segments == [[0, 2]]
    assert result.metrics["flagged_frames"] == 4
    assert result.metrics["statistics_group"] == "default"
    assert [(e["signal"], e["frame_index"], e["length"]) for e in result.events] == [
        ("action", 5, 1),
        ("state", 2, 3),
    ]


def setup_grouped(tmp_path):
    base = tmp_path / "demo-dataset"
    roots = {
        "basic_tasks/franka/task_a": (0, 2),
        "long_horizon_tasks/franka/task_b": (100, 2),
        "basic_tasks/lift2/task_c": (1000, 3),
    }
    datasets = {}
    for relative, (offset, width) in roots.items():
        dataset = make_root(base / relative, offset, width)
        device = relative.split("/")[1]
        datasets[device] = dataset
        write_yaml(tmp_path / f"{device}.yaml", dataset)
    worklist = tmp_path / "worklist.json"
    discover_to_worklist(str(base), worklist)
    cfg = {
        "dataset_name": "demo-dataset",
        "worklist": "worklist.json",
        "output_uri": "out/q1_q99.json",
        "expected_rows": 303,
        "batch_size": 19,
        "cache_dir": str(tmp_path / "cache"),
        "grouping": {"mode": "path_component", "devices": ["franka", "lift2"]},
        "device_configs": {
            "franka": {
                "dataset": "franka.yaml",
                "columns": {"state": [0], "action": [0]},
            },
            "lift2": {
                "dataset": "lift2.yaml",
                "columns": {"state": [0, 1], "action": [0, 1]},
            },
        },
    }
    return write_yaml(tmp_path / "stats.yaml", cfg), datasets


def test_grouped_tasks_merge_and_filter_selects_root_after_override(tmp_path):
    """Typical case 2: same device across tasks merges; other device is isolated."""
    path, datasets = setup_grouped(tmp_path)
    out = Path(compute_quantiles(path))
    raw = out.read_bytes()
    artifact = json.loads(raw)
    assert artifact["capacity_per_tail"] == 9
    assert artifact["total_frames"] == 303
    franka = artifact["groups"]["franka"]
    lift = artifact["groups"]["lift2"]
    assert franka["total_frames"] == 202 and lift["total_frames"] == 101
    q = franka["signals"]["state"]["quantiles"]["0"]
    np.testing.assert_allclose([q["q1"], q["q99"]], [2.01, 197.99])
    assert lift["signals"]["state"]["quantiles"]["0"] == {
        "q1": 1001.0,
        "q99": 1099.0,
        "count": 101,
    }
    write_yaml(
        tmp_path / "filter.yaml",
        {
            "type": "ExtremeValueFilter",
            "statistics_uri": str(out),
            "statistics_sha256": hashlib.sha256(raw).hexdigest(),
        },
    )
    write_yaml(
        tmp_path / "run.yaml",
        {
            "dataset": "franka.yaml",
            "output_root": str(tmp_path / "unused"),
            "executor": {"kind": "serial", "workers": 1},
            "partition": {"num_shards": 1},
            "pipeline": [
                {
                    "group": "quality",
                    "stages": {
                        "extreme": {
                            "type": "ExtremeValueFilter",
                            "config": "filter.yaml",
                        }
                    },
                }
            ],
        },
    )
    # This is the same dataset.root_uri override used by collection process.
    target = str(tmp_path / "demo-dataset/basic_tasks/franka/task_a")
    run_cfg = load_run_config(
        str(tmp_path / "run.yaml"),
        dotlist=[f"dataset.root_uri={json.dumps(target)}"],
        executor_kind="serial",
    )
    result_dir = run_shard(run_cfg, output_root=tmp_path / "results")
    rows = [
        json.loads(line)
        for line in (result_dir / "episodes.jsonl").read_text().splitlines()
    ]
    assert all(r["status"] == "kept" for r in rows)
    # Same file and filter YAML, different device and mapping.
    content = yaml.safe_load((tmp_path / "run.yaml").read_text())
    content["dataset"] = "lift2.yaml"
    write_yaml(tmp_path / "lift_run.yaml", content)
    cfg = load_run_config(str(tmp_path / "lift_run.yaml"), executor_kind="serial")
    assert cfg.groups[0].stages["extreme"].config["statistics_group"] == "lift2"
    run_shard(cfg, output_root=tmp_path / "lift_results")
    # A changed column mapping must fail before execution, not become PASS.
    wrong_dataset = yaml.safe_load((tmp_path / "lift2.yaml").read_text())
    wrong_dataset["signals"]["state"]["source_key"] = "action"
    write_yaml(tmp_path / "lift2.yaml", wrong_dataset)
    with pytest.raises(ValueError, match="specification mismatch"):
        load_run_config(str(tmp_path / "lift_run.yaml"))


@pytest.mark.parametrize(
    "root",
    [
        "s3://bucket/basic/franka_backup/task",
        "s3://bucket/franka/lift2/task",
        "s3://franka/basic/task",
    ],
)
def test_device_matching_is_exact_and_unambiguous(root):
    with pytest.raises(ValueError, match="exactly one"):
        select_group(root, {"mode": "path_component", "devices": ["franka", "lift2"]})


def test_missing_device_and_failed_group_never_publish_partial_stats(tmp_path):
    path, _ = setup_grouped(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["grouping"]["devices"].append("genie1")
    cfg["device_configs"]["genie1"] = cfg["device_configs"]["franka"]
    write_yaml(path, cfg)
    with pytest.raises(ValueError, match="no input roots"):
        compute_quantiles(path)
    assert not (tmp_path / "out/q1_q99.json").exists()
    cfg["grouping"]["devices"].remove("genie1")
    del cfg["device_configs"]["genie1"]
    write_yaml(path, cfg)
    data = (
        tmp_path
        / "demo-dataset/basic_tasks/lift2/task_c/data/chunk-000/file-000.parquet"
    )
    data.write_bytes(b"broken parquet")
    with pytest.raises(Exception):
        compute_quantiles(path)
    assert not (tmp_path / "out/q1_q99.json").exists()


class ArtifactS3:
    def __init__(self):
        self.objects = {}
        self.puts = 0
        self.meta = SimpleNamespace(endpoint_url="https://test.invalid")

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            )
        return {"ContentLength": len(self.objects[Key]), "ETag": '"test"'}

    def get_object(self, Bucket, Key, **kwargs):
        return {
            "Body": io.BytesIO(self.objects[Key]),
            "ContentLength": len(self.objects[Key]),
            "ETag": '"test"',
        }

    def put_object(self, Bucket, Key, Body, IfNoneMatch, **kwargs):
        assert IfNoneMatch == "*"
        assert kwargs["Metadata"]["sha256"] == hashlib.sha256(Body).hexdigest()
        if Key in self.objects:
            raise ClientError(
                {
                    "Error": {"Code": "PreconditionFailed"},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                },
                "PutObject",
            )
        self.objects[Key] = Body
        self.puts += 1
        return {}


def test_compute_to_s3_then_filter_reads_same_pinned_object(tmp_path, monkeypatch):
    path, dataset = setup_quantiles(tmp_path)
    fake = ArtifactS3()
    monkeypatch.setattr("dfp.storage.s3._make_client", lambda section: fake)
    cfg = yaml.safe_load(path.read_text())
    cfg["output_uri"] = "mys3:s3://bucket/stats/q1_q99.json"
    write_yaml(path, cfg)
    assert main(["compute-quantiles", "--config", str(path)]) == 0
    raw = fake.objects["stats/q1_q99.json"]
    resolved = _bind(
        _resolve(
            strict_merge(
                ExtremeValueSchema,
                {
                    "statistics_uri": cfg["output_uri"],
                    "statistics_sha256": hashlib.sha256(raw).hexdigest(),
                },
            ),
            tmp_path / "filter.yaml",
        ),
        dataset,
    )
    assert resolved["statistics_group"] == "default"
    compute_quantiles(path)
    assert fake.puts == 1
    with pytest.raises(ValueError, match="differs"):
        write_artifact(cfg["output_uri"], b"{}")


def test_s3_conditional_conflict_and_auth_failures(monkeypatch):
    fake = ArtifactS3()
    monkeypatch.setattr("dfp.storage.s3._make_client", lambda section: fake)
    original = fake.put_object

    def racing_put(**kwargs):
        fake.objects[kwargs["Key"]] = kwargs["Body"]
        return original(**kwargs)

    monkeypatch.setattr(fake, "put_object", racing_put)
    write_artifact("s3://bucket/same.json", b"{}")  # Same writer result is idempotent.

    def denied(**kwargs):
        raise ClientError(
            {
                "Error": {"Code": "AccessDenied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "PutObject",
        )

    monkeypatch.setattr(fake, "put_object", denied)
    with pytest.raises(StorageAuthError):
        write_artifact("s3://bucket/new.json", b"{}")
    assert "new.json" not in fake.objects


def test_device_worklists_remain_valid_for_collection_processor(tmp_path):
    from scripts.split_worklist_by_device import split_worklist
    from dfp.collection.worklist import load_worklist

    setup_grouped(tmp_path)
    paths = split_worklist(
        tmp_path / "worklist.json", ["franka", "lift2"], tmp_path / "split"
    )
    assert [len(load_worklist(p)["datasets"]) for p in paths] == [2, 1]
    for p in paths:
        payload = load_worklist(p)
        assert all(
            select_group(
                e["root_uri"],
                {"mode": "path_component", "devices": ["franka", "lift2"]},
            )
            == p.stem
            for e in payload["datasets"]
        )
    with pytest.raises(FileExistsError):
        split_worklist(
            tmp_path / "worklist.json", ["franka", "lift2"], tmp_path / "split"
        )


@pytest.mark.parametrize("values", [np.full(101, np.nan), np.arange(1000)])
def test_invalid_column_or_insufficient_capacity_writes_no_output(tmp_path, values):
    dataset = make_root(tmp_path / "dataset")
    # Replace fixture with the requested size/value range.
    arr = np.column_stack((values, np.zeros(len(values))))
    build_v3_dataset(
        tmp_path / "dataset", [{"index": 0, "state": arr, "action": arr}], state_dim=2
    )
    write_yaml(tmp_path / "dataset.yaml", dataset)
    path = write_yaml(
        tmp_path / "stats.yaml",
        {
            "dataset_name": "test",
            "dataset": "dataset.yaml",
            "output_uri": "out/q1_q99.json",
            "expected_rows": 1,
            "batch_size": 11,
            "columns": {"state": [0]},
            "cache_dir": str(tmp_path / "cache"),
        },
    )
    with pytest.raises(ValueError, match="no finite|capacity insufficient"):
        compute_quantiles(path)
    assert not (tmp_path / "out/q1_q99.json").exists()


def test_complete_statistics_reuse_skips_scan_and_detects_tampering(
    tmp_path, monkeypatch
):
    path, _ = setup_quantiles(tmp_path)
    out = Path(compute_quantiles(path))
    monkeypatch.setattr(
        "dfp.statistics.runner.episode_batches",
        lambda *a: pytest.fail("completed statistics must not rescan numeric data"),
    )
    assert compute_quantiles(path) == str(out)
    artifact = json.loads(out.read_bytes())
    artifact["groups"]["default"]["signals"]["state"]["quantiles"]["0"]["q1"] = -999
    out.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="checksum mismatch"):
        compute_quantiles(path)


def test_shipped_statistics_and_filter_examples_use_matching_definitions():
    from dfp.statistics.runner import checked_yaml, QuantileSchema
    from dfp.config.validation import validate_dataset_config

    repo = Path(__file__).resolve().parents[2]
    path = repo / "configs/statistics/abc_130k_flowers.yaml"
    cfg = checked_yaml(path, QuantileSchema)
    dataset_path = (path.parent / cfg["dataset"]).resolve()
    dataset = checked_yaml(dataset_path, DatasetSchema)
    validate_dataset_config(dataset)
    assert set(cfg["columns"]) <= set(dataset["signals"])
    run_path = repo / "configs/runs/abc_130k_flowers.yaml"
    run = yaml.safe_load(run_path.read_text())
    assert (run_path.parent / run["dataset"]).resolve() == dataset_path
    declaration = run["pipeline"][0]["stages"]["extreme_value"]
    filt = checked_yaml(run_path.parent / declaration["config"], ExtremeValueSchema)
    filt.update(declaration["overrides"])
    assert filt["statistics_uri"] == cfg["output_uri"]
    assert filt["statistics_sha256"] == ""  # supplied after computing this dataset
    assert filt["alpha"] == 0.1
