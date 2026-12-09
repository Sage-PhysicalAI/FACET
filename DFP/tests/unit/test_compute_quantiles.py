import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from dfp.statistics.quantiles import TailQuantiles
from dfp.statistics.runner import compute_quantiles
from dfp.config.source import strict_merge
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
from tests.support.v3fixture import build_v3_dataset


@pytest.mark.parametrize("size", [1, 2, 99, 100, 1001, 10000])
@pytest.mark.parametrize("batch", [7, 251])
def test_exact_tails_match_numpy(size, batch):
    values = np.random.default_rng(5).integers(-200, 200, size).astype(float)
    values[::31] = np.nan
    if not np.isfinite(values).any():
        values[0] = 1
    tails = TailQuantiles(max(2, int(np.ceil(size * 0.02)) + 2))
    for i in range(0, size, batch):
        tails.update(values[i : i + batch])
    result = tails.finalize()
    expected = np.quantile(values[np.isfinite(values)], [0.01, 0.99], method="linear")
    np.testing.assert_allclose(
        [result["q1"], result["q99"]], expected, rtol=0, atol=1e-12
    )
    assert len(tails.low) <= tails.capacity
    assert len(tails.high) <= tails.capacity
    assert result["count"] == int(np.isfinite(values).sum())


def test_capacity_and_empty_fail_explicitly():
    tails = TailQuantiles(2)
    with pytest.raises(ValueError, match="no finite"):
        tails.finalize()
    tails.update(np.arange(1000))
    with pytest.raises(ValueError, match="capacity insufficient"):
        tails.finalize()


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value))


def setup_quantiles(tmp_path, *, bad_dim=False):
    root = tmp_path / "data"
    a = np.arange(90, dtype=float).reshape(30, 3)
    build_v3_dataset(
        root,
        [
            {"index": 0, "state": a, "action": a},
            {"index": 1, "state": a + 100, "action": a + 100},
        ],
        state_dim=3,
    )
    dataset = {
        "name": "tiny",
        "root_uri": str(root),
        "signals": {"state": {"source_key": "observation.state"}},
    }
    write_yaml(tmp_path / "dataset.yaml", dataset)
    path = tmp_path / "quantiles.yaml"
    write_yaml(
        path,
        {
            "dataset": "dataset.yaml",
            "dataset_name": "tiny",
            "output_uri": "statistics/q1_q99.json",
            "columns": {"state": [2 if bad_dim else 0, 1]},
            "expected_rows": 60,
            "batch_size": 7,
        },
    )
    return path, dataset


def test_quantiles_roundtrip_filter_and_reuse(tmp_path):
    path, dataset = setup_quantiles(tmp_path)
    out = Path(compute_quantiles(path))
    raw = out.read_bytes()
    artifact = json.loads(raw)
    assert artifact["total_frames"] == 60
    expected = np.r_[np.arange(0, 90, 3), np.arange(100, 190, 3)]
    q = artifact["groups"]["default"]["signals"]["state"]["quantiles"]["0"]
    np.testing.assert_allclose([q["q1"], q["q99"]], np.quantile(expected, [0.01, 0.99]))
    assert compute_quantiles(path) == str(out)
    assert out.read_bytes() == raw
    cfg = strict_merge(
        ExtremeValueSchema,
        {
            "statistics_uri": str(out),
            "statistics_sha256": hashlib.sha256(raw).hexdigest(),
            "alpha": 0.0,
        },
    )
    cfg = _bind(_resolve(cfg, tmp_path / "filter.yaml"), dataset)
    from dfp.config.models import DatasetSchema

    specs = build_signal_specs(strict_merge(DatasetSchema, dataset)["signals"])
    layouts = {
        "state": derive_layout(
            specs["state"], ["joint_0.pos", "joint_1.pos", "gripper.pos"]
        )
    }
    _validate("extreme", cfg, specs)
    _runtime("extreme", cfg, layouts)
    episode = _build_episode(
        index=0,
        raw_by_signal={
            "state": np.array(
                [[50, 50, 0], [10000, 50, 0], [50, 50, 0], [np.nan, 50, 0]]
            )
        },
        specs=specs,
        layouts=layouts,
        fps=30,
    )
    result = ExtremeValueFilter("extreme", cfg).evaluate(episode)
    assert result.keep_segments == [[0, 1], [2, 3]]
    assert result.metrics["flagged_frames"] == 2
    assert [e["frame_index"] for e in result.events] == [1, 3]
    cfg["statistics"]["state"]["names"][0] = "wrong"
    with pytest.raises(ValueError, match="layout mismatch"):
        _runtime("extreme", cfg, layouts)


def test_quantiles_excludes_gripper_and_rejects_unknown_keys(tmp_path):
    path, _ = setup_quantiles(tmp_path, bad_dim=True)
    with pytest.raises(ValueError, match="gripper"):
        compute_quantiles(path)
    content = yaml.safe_load(path.read_text())
    content["typo"] = 1
    write_yaml(path, content)
    with pytest.raises(ValueError, match="unknown keys"):
        compute_quantiles(path)


def test_changed_input_does_not_reuse_statistics(tmp_path):
    path, _ = setup_quantiles(tmp_path)
    compute_quantiles(path)
    info = tmp_path / "data/meta/info.json"
    content = json.loads(info.read_text())
    content["note"] = "new version"
    info.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="output differs"):
        compute_quantiles(path)


def test_quantiles_cli_then_serial_pool_filter_outputs_match(tmp_path):
    from dfp.cli import main
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    path, _ = setup_quantiles(tmp_path)
    assert main(["compute-quantiles", "--config", str(path)]) == 0
    artifact = tmp_path / "statistics/q1_q99.json"
    write_yaml(
        tmp_path / "filter.yaml",
        {
            "type": "ExtremeValueFilter",
            "statistics_uri": str(artifact),
            "statistics_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "alpha": 0.0,
        },
    )
    write_yaml(
        tmp_path / "run.yaml",
        {
            "dataset": "dataset.yaml",
            "output_root": str(tmp_path / "unused"),
            "partition": {"num_shards": 1},
            "executor": {"kind": "serial", "workers": 1},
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
    serial = run_shard(
        load_run_config(str(tmp_path / "run.yaml")), output_root=tmp_path / "serial"
    )
    pool = run_shard(
        load_run_config(str(tmp_path / "run.yaml"), executor_kind="pool", workers=2),
        output_root=tmp_path / "pool",
    )
    for name in ("episodes.jsonl", "events.jsonl", "summary.json"):
        assert (serial / name).read_bytes() == (pool / name).read_bytes()
    rows = [
        json.loads(line)
        for line in (serial / "episodes.jsonl").read_text().splitlines()
    ]
    assert all(row["status"] != "failed" for row in rows)


@pytest.mark.parametrize("order", ["ascending", "descending", "constant"])
def test_tail_boundaries_preserve_duplicate_counts(order):
    values = np.repeat(np.arange(100), 10).astype(float)
    if order == "descending":
        values = values[::-1]
    elif order == "constant":
        values[:] = 7
    tails = TailQuantiles(22)
    for batch in np.array_split(values, 100):
        tails.update(batch)
    result = tails.finalize()
    np.testing.assert_allclose(
        [result["q1"], result["q99"]], np.quantile(values, [0.01, 0.99])
    )
    assert result["count"] == len(values)


@pytest.mark.parametrize(
    "legacy",
    [
        {"pipeline": []},
        {"publish_uri": "s3://bucket/out"},
        {"type": "QuantileStatistics"},
    ],
)
def test_statistics_config_rejects_removed_pipeline_and_publication(tmp_path, legacy):
    path, _ = setup_quantiles(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg.update(legacy)
    write_yaml(path, cfg)
    with pytest.raises(ValueError, match="unknown keys"):
        compute_quantiles(path)
    assert not (tmp_path / "statistics/q1_q99.json").exists()


@pytest.mark.parametrize("command", ["prepare", "publish"])
def test_removed_cli_commands_are_rejected(command):
    from dfp.cli import build_parser

    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([command])
    assert error.value.code == 2
