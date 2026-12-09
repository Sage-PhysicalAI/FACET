from tests.support.vlm_config import configure_vlm

"""Exercise the shipped pilot YAMLs against a synthetic 50D/26D LeRobot root."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from dfp.config import load_run_config
from dfp.diagnostics.video import FrameWriter
from dfp.runner.pipeline import run_shard
from dfp.statistics.runner import compute_quantiles
from dfp.utils.vlm import VLMResponse
from tests.support.v3fixture import build_v3_dataset

REPO = Path(__file__).resolve().parents[2]


def test_pilot_quantiles_and_filters(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    configs = tmp_path / "configs"
    for path in (REPO / "configs").glob("*/*.yaml"):
        dest = configs / path.relative_to(REPO / "configs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    shutil.copytree(REPO / "assets/robots/yam", tmp_path / "assets/robots/yam")

    def edit(relative, **changes):
        path = configs / relative
        cfg = yaml.safe_load(path.read_text())
        cfg.update(changes)
        path.write_text(yaml.safe_dump(cfg))
        return cfg

    root = tmp_path / "dataset"
    state = np.arange(101)[:, None] * 0.01 + np.arange(50)[None, :]
    action = state[:, :26].copy() + 100
    state[10, 0] = np.nan
    build_v3_dataset(
        root,
        [
            {"index": 0, "state": state[:50], "action": action[:50]},
            {"index": 1, "state": state[50:], "action": action[50:]},
        ],
        state_dim=50,
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"]["shape"] = [26]
    info["features"]["action"]["names"] = [f"action_{i}" for i in range(26)]
    info["chunks_size"] = 1000
    info_path.write_text(json.dumps(info))
    camera = "observation.images.top_left_camera"
    ep_path = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(ep_path).to_pydict()
    for suffix, values in {
        "chunk_index": [0, 0],
        "file_index": [0, 0],
        "from_timestamp": [0.0, 50 / 30],
        "to_timestamp": [50 / 30, 101 / 30],
    }.items():
        rows[f"videos/{camera}/{suffix}"] = values
    pq.write_table(pa.table(rows), ep_path)
    data_path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(data_path).to_pydict()
    rows["timestamp"] = list(np.arange(50) / 30) + list(np.arange(51) / 30)
    rows["task_index"] = [0] * 101
    pq.write_table(pa.table(rows), data_path)
    video_path = root / f"videos/{camera}/chunk-000/file-000.mp4"
    video_path.parent.mkdir(parents=True)
    with FrameWriter(video_path, 32, 32, 30, 18) as writer:
        for i in range(101):
            writer.write(np.full((32, 32, 3), 0 if i == 20 else 100, np.uint8))

    dataset = edit("datasets/abc_130k_flowers.yaml", root_uri=str(root))
    stats_path = tmp_path / "statistics/q1_q99.json"
    stats = edit(
        "statistics/abc_130k_flowers.yaml",
        output_uri=str(stats_path),
        expected_rows=101,
        batch_size=17,
        cache_dir=str(tmp_path / "stats-cache"),
    )
    assert sum(map(len, stats["columns"].values())) == 36
    assert not any("gripper" in n for n in stats["columns"])
    compute_quantiles(configs / "statistics/abc_130k_flowers.yaml")
    artifact = json.loads(stats_path.read_text())
    for name, dims in stats["columns"].items():
        spec = dataset["signals"][name]
        source = state if spec["source_key"] == "observation.state" else action
        for dim in dims:
            values = source[:, spec["include_dims"][dim]]
            values = values[np.isfinite(values)]
            actual = artifact["groups"]["default"]["signals"][name]["quantiles"][
                str(dim)
            ]
            np.testing.assert_allclose(
                [actual["q1"], actual["q99"]], np.quantile(values, [0.01, 0.99])
            )

    run_path = configs / "runs/abc_130k_flowers.yaml"
    run = yaml.safe_load(run_path.read_text())
    stages = run["pipeline"][0]["stages"]
    stages["extreme_value"]["overrides"].update(
        statistics_uri=str(stats_path),
        statistics_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
    )
    for name in ("instruction_consistency", "video_quality"):
        stages[name]["overrides"]["cache_dir"] = str(tmp_path / "media-cache")
    run_path.write_text(yaml.safe_dump(run))
    configure_vlm(tmp_path, monkeypatch)
    calls = []

    def judge(self, prompt, *, model, image_urls):
        calls.append(model)
        assert len(image_urls) == 1
        assert "pick and place" in prompt
        return VLMResponse(
            model, '{"verdict":"aligned","reason":"no obvious conflict"}', "stop", None
        )

    monkeypatch.setattr("dfp.utils.vlm.VLMClient.chat", judge)
    cfg = load_run_config(str(run_path))
    result = run_shard(cfg, output_root=tmp_path / "results")
    episodes = [
        json.loads(line)
        for line in (result / "episodes.jsonl").read_text().splitlines()
    ]
    assert [episode["episode_index"] for episode in episodes] == [0, 1]
    expected = {
        "motionless",
        "sudden_change",
        "trend_alignment",
        "fk_consistency",
        "extreme_value",
        "instruction_consistency",
        "video_quality",
    }
    for episode in episodes:
        assert set(episode["stages"]) == expected
        assert episode["status"] != "failed"
        assert all(
            stage["status"] not in {"failed", "skipped"}
            for stage in episode["stages"].values()
        )
        assert episode["video_segments"]
    # The stage asks exactly the models its shipped config names.
    stage = {item.name: item for item in cfg.iter_stages()}["instruction_consistency"]
    assert calls and set(calls) == set(stage.config["models"])
    events = [
        json.loads(line) for line in (result / "events.jsonl").read_text().splitlines()
    ]
    assert any(e["event_type"] == "black" and e["frame_index"] == 20 for e in events)
    assert set(p.name for p in result.iterdir()) == {
        "episodes.jsonl",
        "events.jsonl",
        "summary.json",
        "manifest.json",
    }
