import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from dfp.statistics.episode_similarity import (
    describe,
    normalize,
    select_representatives,
)
from dfp.statistics.similarity_runner import compute_similarity
from dfp.filters.episode_similarity import _resolve, _bind, EpisodeSimilarityFilter
from dfp.filters.base import StageStatus
from tests.support.v3fixture import build_v3_dataset


def trajectory(n=80):
    x = np.zeros((n, 20))
    for start in (0, 10):
        x[:, start] = np.linspace(0, 0.3, n)
        x[:, start + 1] = np.sin(np.linspace(0, np.pi, n)) * 0.1
        x[:, start + 3] = x[:, start + 7] = 1
        x[:, start + 9] = np.linspace(0, 0.5, n)
    x[:, 10] += 0.4
    return x


def test_features_shape_translation_and_direction():
    x = trajectory()
    a, q, ok = describe(x, np.ones(len(x)), 25)
    assert ok and q == 1 and a.shape == (256,) and a.dtype == np.float32
    b, _, _ = describe(x[::-1], np.ones(len(x)), 25)
    assert np.linalg.norm(a - b) > 0.1
    shifted = x.copy()
    shifted[:, [0, 10]] += 10
    c, _, _ = describe(shifted, np.ones(len(x)), 25)
    assert np.linalg.norm(a - c) > 1
    a, _, _ = describe(x, np.ones(len(x)), 25, alignment="translation")
    c, _, _ = describe(shifted, np.ones(len(x)), 25, alignment="translation")
    np.testing.assert_allclose(a, c, atol=1e-6)


def test_invalid_and_degenerate_state_never_deduplicated():
    x = trajectory()
    valid = np.ones(len(x))
    valid[10:30] = 0
    assert not describe(x, valid, 25)[2]
    valid[:] = 1
    valid[10] = 0
    x[10] = 1e10
    a, q, ok = describe(x, valid, 25)
    assert ok and np.isfinite(a).all() and q < 1
    assert not describe(np.zeros((80, 20)), np.ones(80), 25)[2]


def test_direct_representatives_no_chaining():
    # A~B, B~C, A!~C; B must not act as a deleted representative.
    x = np.zeros((4, 256), dtype=np.float32)
    x[:, 0] = [0, 1, 2, 0]
    reps, d = select_representatives(
        x, np.ones(4), np.array([1, 1, 1, 0], bool), 0.07, backend="exact"
    )
    assert reps.tolist() == [0, 0, 2, 3]
    assert d[1] == pytest.approx(1 / 16)
    assert all(reps[r] == r for r in reps)


def setup(tmp_path):
    root = tmp_path / "data"
    x = trajectory()
    build_v3_dataset(
        root,
        [
            {"index": 0, "state": x, "action": x},
            {"index": 1, "state": x, "action": x},
            {"index": 2, "state": x[::-1], "action": x[::-1]},
        ],
        state_dim=20,
    )
    dataset = {
        "name": "tiny",
        "root_uri": str(root),
        "duplicate_episode_policy": "error",
        "signals": {"state": {"source_key": "observation.state"}},
    }
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    config = {
        "dataset": "dataset.yaml",
        "output_uri": "stats/similarity.json",
        "valid_key": "",
        "backend": "exact",
        "distance_threshold": 0.001,
        "cache_dir": str(tmp_path / "cache"),
        "batch_size": 17,
    }
    path = tmp_path / "similarity.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, dataset


def test_two_pass_pinned_decisions_reuse_and_mutation(tmp_path, monkeypatch):
    path, dataset = setup(tmp_path)
    output = compute_similarity(path)
    raw = open(output, "rb").read()
    manifest = json.loads(raw)
    assert manifest["total_episodes"] == 3 and manifest["dropped_episodes"] == 1
    from dfp.statistics import similarity_runner

    monkeypatch.setattr(
        similarity_runner,
        "episode_batches",
        lambda *a: pytest.fail("rescanned numeric data"),
    )
    assert compute_similarity(path) == output
    assert open(output, "rb").read() == raw
    config = _bind(
        _resolve(
            {
                "statistics_uri": output,
                "statistics_sha256": hashlib.sha256(raw).hexdigest(),
            },
            path,
        ),
        dataset,
    )
    f = EpisodeSimilarityFilter("similarity", config)
    assert (
        f.evaluate(SimpleNamespace(index=0, length=80, frame_offset=0)).status
        == StageStatus.PASS
    )
    result = f.evaluate(SimpleNamespace(index=1, length=80, frame_offset=0))
    assert result.status == StageStatus.FILTER
    assert result.metrics["representative_episode_index"] == 0
    with pytest.raises(ValueError, match="complete"):
        f.evaluate(SimpleNamespace(index=1, length=20, frame_offset=1))
    with pytest.raises(ValueError, match="SHA-256"):
        _resolve({"statistics_uri": output, "statistics_sha256": "0" * 64}, path)
    info = tmp_path / "data/meta/info.json"
    info.write_text(info.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        _bind(
            _resolve(
                {
                    "statistics_uri": output,
                    "statistics_sha256": hashlib.sha256(raw).hexdigest(),
                },
                path,
            ),
            dataset,
        )


def test_normalization_quality_excluded():
    x = np.stack([describe(trajectory(), np.ones(80), 25)[0]] * 2)
    x[1, -1] = 0.96
    y, _, scale = normalize(x, np.ones(2, dtype=bool))
    assert np.isfinite(y).all() and (scale > 0).all()
    np.testing.assert_array_equal(y[0], y[1])


def test_per_dimension_validity():
    x = trajectory()
    valid = np.ones_like(x, dtype=bool)
    valid[10, 9] = False
    x[10, 9] = 999
    a, q, ok = describe(x, valid, 25)
    assert ok and q == 79 / 80
    assert a[192:240].max() < 1


def test_cli_and_existing_serial_pool_runner(tmp_path):
    from dfp.cli import main
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    path, _ = setup(tmp_path)
    assert main(["compute-similarity", "--config", str(path)]) == 0
    artifact = tmp_path / "stats/similarity.json"
    (tmp_path / "filter.yaml").write_text(
        yaml.safe_dump(
            {
                "type": "EpisodeSimilarityFilter",
                "statistics_uri": str(artifact),
                "statistics_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        )
    )
    run = {
        "dataset": "dataset.yaml",
        "output_root": str(tmp_path / "unused"),
        "partition": {"num_shards": 1},
        "executor": {"kind": "serial", "workers": 1},
        "pipeline": [
            {
                "group": "deduplicate",
                "stages": {
                    "similarity": {
                        "type": "EpisodeSimilarityFilter",
                        "config": "filter.yaml",
                    }
                },
            }
        ],
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(run))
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
    assert all(r["status"] != "failed" for r in rows)
    assert sum(r["status"] == "filtered" for r in rows) == 1
    events = [
        json.loads(line) for line in (serial / "events.jsonl").read_text().splitlines()
    ]
    assert len(events) == 1
    event = events[0]
    assert event["episode_index"] == 1
    assert event["event_type"] == "episode_similarity_duplicate"
    assert event["frame_index"] == 0 and event["length"] == 80
    assert event["stage"] == "similarity"
    assert event["representative_episode_index"] == 0
    assert event["distance"] <= event["distance_threshold"]
    assert "整条 episode" in event["error_reason"]


def test_faiss_matches_exact_on_small_fixture():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(23)
    base = rng.normal(size=(100, 256)).astype(np.float32)
    x = np.concatenate([base, base[:20] + 1e-4])
    quality = np.ones(len(x))
    eligible = np.ones(len(x), dtype=bool)
    exact = select_representatives(x, quality, eligible, 0.001, backend="exact")
    actual = select_representatives(
        x, quality, eligible, 0.001, backend="faiss", threads=2
    )
    np.testing.assert_array_equal(actual[0], exact[0])
    np.testing.assert_allclose(actual[1], exact[1])


def test_faiss_statistics_roundtrip(tmp_path):
    pytest.importorskip("faiss")
    path, dataset = setup(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["backend"] = "faiss"
    path.write_text(yaml.safe_dump(config))
    output = compute_similarity(path)
    raw = open(output, "rb").read()
    manifest = json.loads(raw)
    assert manifest["analysis"]["backend"] == "faiss"
    assert manifest["dropped_episodes"] == 1
    cfg = _bind(
        _resolve(
            {
                "statistics_uri": output,
                "statistics_sha256": hashlib.sha256(raw).hexdigest(),
            },
            path,
        ),
        dataset,
    )
    result = EpisodeSimilarityFilter("similarity", cfg).evaluate(
        SimpleNamespace(index=1, length=80, frame_offset=0)
    )
    assert result.status == StageStatus.FILTER
