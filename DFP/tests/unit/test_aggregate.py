import json

import pytest

from dfp.runner import layout
from dfp.runner.aggregate import _discover_dataset_name
from tests.support.golden import prepare_env, run_sharded


def _aggregate(work, out, **kwargs):
    from dfp.runner.aggregate import run_aggregate

    return run_aggregate(work, out, **kwargs)


def test_aggregate_merges_all_shards(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, env.out_root.parent)
    assert out == env.out_root
    rows = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines()]
    assert [row["episode_index"] for row in rows] == list(range(9))


def test_aggregate_manifest_is_complete(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, env.out_root.parent)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    assert manifest["partition"] == {
        "num_shards": 2,
        "completed_shards": 2,
        "complete": True,
    }


def test_missing_shard_errors(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0,))
    with pytest.raises(RuntimeError, match="shard_0001"):
        _aggregate(work, env.out_root.parent)


def test_allow_incomplete_marks_manifest_and_summary(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0,))
    out = _aggregate(work, env.out_root.parent, allow_incomplete=True)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    assert manifest["partition"] == {
        "num_shards": 2,
        "completed_shards": 1,
        "complete": False,
    }
    summary = json.loads((out / "summary.json").read_text())
    assert summary["partition"]["complete"] is False


def test_allow_incomplete_names_the_omitted_shards(tmp_path, capsys):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0,))
    _aggregate(work, env.out_root.parent, allow_incomplete=True)
    assert "shard_0001" in capsys.readouterr().out


def test_allow_incomplete_names_a_shard_whose_marker_is_unreadable(tmp_path, capsys):
    """The recoverable case: payloads are intact, only the marker is corrupt."""
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    marker = layout.shard_dir(work, "synth_ds", 1) / layout.COMPLETE_NAME
    marker.write_text(marker.read_text()[:20])
    _aggregate(work, env.out_root.parent, allow_incomplete=True)
    assert "shard_0001" in capsys.readouterr().out


def test_aggregate_refuses_an_output_root_inside_the_dataset(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    with pytest.raises(ValueError, match="disjoint"):
        _aggregate(work, env.ds_root)


def test_aggregate_refuses_an_output_root_equal_to_the_work_root(tmp_path):
    """--output W would publish the four result files beside W/<ds>/shards."""
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    with pytest.raises(ValueError, match="work and output paths must be disjoint"):
        _aggregate(work, work)


def test_aggregate_allows_an_output_root_beside_the_shards(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, work / "final")
    assert sorted(entry.name for entry in out.iterdir()) == [
        "episodes.jsonl",
        "events.jsonl",
        layout.MANIFEST_NAME,
        "summary.json",
    ]


def test_marker_without_dataset_counts_names_the_shard(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=1, shard_indices=(0,))
    marker = layout.shard_dir(work, "synth_ds", 0) / layout.COMPLETE_NAME
    payload = json.loads(marker.read_text())
    del payload["dataset"]
    marker.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match=r"shard_0000: .*no 'dataset' counts"):
        _aggregate(work, env.out_root.parent)


def test_read_jsonl_keeps_a_line_separator_inside_a_value(tmp_path):
    """canonical_json writes U+2028 literally, and splitlines() would split it."""
    from dfp.io.results import read_jsonl, write_jsonl_atomic

    rows = [
        {"episode_index": 0, "message": "RuntimeError:" + "\u2028" + " decode failed"}
    ]
    path = tmp_path / "events.jsonl"
    write_jsonl_atomic(path, rows)
    assert path.read_text(encoding="utf-8").count("\u2028") == 1
    assert read_jsonl(path) == rows


def test_discover_dataset_name_rejects_an_empty_work_root(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(RuntimeError, match=r"found \[\]"):
        _discover_dataset_name(work)


def test_discover_dataset_name_rejects_two_dataset_directories(tmp_path):
    work = tmp_path / "work"
    (work / "ds_a" / "shards").mkdir(parents=True)
    (work / "ds_b" / "shards").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="ds_a.*ds_b"):
        _discover_dataset_name(work)


def test_mismatched_shard_config_errors_with_field_diff(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    run_sharded(env, work, num_shards=2, shard_indices=(0,))
    run_sharded(
        env,
        work,
        num_shards=2,
        shard_indices=(1,),
        dotlist=["pipeline.trend_alignment.threshold=0.9"],
    )
    with pytest.raises(RuntimeError) as err:
        _aggregate(work, env.out_root.parent)
    text = str(err.value)
    assert "shard_0001" in text and "threshold" in text


def test_mismatched_dataset_counts_error(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    marker_path = layout.shard_dir(work, "synth_ds", 1) / layout.COMPLETE_NAME
    marker = json.loads(marker_path.read_text())
    marker["dataset"]["episodes"] = 999
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match="dataset changed"):
        _aggregate(work, env.out_root.parent)


def test_mismatched_schema_version_across_shards_names_both_versions(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    marker_path = layout.shard_dir(work, "synth_ds", 1) / layout.COMPLETE_NAME
    marker = json.loads(marker_path.read_text())
    marker["output_schema_version"] = marker["output_schema_version"] - 1
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match="output_schema_version") as err:
        _aggregate(work, env.out_root.parent)
    text = str(err.value)
    assert "shard_0001" in text
    assert "two different dfp versions" in text


def test_stale_schema_version_is_rejected_even_with_force(tmp_path):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    stale_version = layout.OUTPUT_SCHEMA_VERSION - 1
    for shard_index in (0, 1):
        marker_path = (
            layout.shard_dir(work, "synth_ds", shard_index) / layout.COMPLETE_NAME
        )
        marker = json.loads(marker_path.read_text())
        marker["output_schema_version"] = stale_version
        marker_path.write_text(json.dumps(marker))

    with pytest.raises(RuntimeError, match="output_schema_version") as err:
        _aggregate(work, env.out_root.parent, force=True)
    text = str(err.value)
    assert "shard_0000" in text
    assert str(stale_version) in text
    assert str(layout.OUTPUT_SCHEMA_VERSION) in text


def test_target_with_stale_schema_version_is_not_skipped_and_names_both_versions(
    tmp_path,
):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, env.out_root.parent)
    manifest_path = out / layout.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = manifest["schema_version"] - 1
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="--force") as err:
        _aggregate(work, env.out_root.parent)
    text = str(err.value)
    assert "schema_version" in text
    assert str(layout.OUTPUT_SCHEMA_VERSION) in text
    assert "field-level difference" not in text


def test_rerun_skips_when_unchanged(tmp_path, capsys):
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, env.out_root.parent)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    _aggregate(work, env.out_root.parent)
    assert (out / "episodes.jsonl").stat().st_mtime_ns == first
    assert "skipping" in capsys.readouterr().out


def test_aggregate_force_recomputes_even_when_unchanged(tmp_path):
    # The other half of --force's documented meaning: it is unconditional
    # overwrite, including the "config unchanged" case that would otherwise
    # take the idempotent-skip branch.
    env = prepare_env(tmp_path)
    work = run_sharded(env, tmp_path / "work", num_shards=2, shard_indices=(0, 1))
    out = _aggregate(work, env.out_root.parent)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    out2 = _aggregate(work, env.out_root.parent, force=True)
    assert out2 == out
    assert (out / "episodes.jsonl").stat().st_mtime_ns != first


def test_target_exists_and_differs_errors_without_force(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    run_sharded(env, work, num_shards=2, shard_indices=(0, 1))
    _aggregate(work, env.out_root.parent)

    # A fresh work root, same dataset, but a different config: the previously
    # published OUT/<dataset>/ must not be silently overwritten.
    work2 = tmp_path / "work2"
    run_sharded(
        env,
        work2,
        num_shards=2,
        shard_indices=(0, 1),
        dotlist=["pipeline.trend_alignment.threshold=0.9"],
    )
    with pytest.raises(ValueError, match="--force") as err:
        _aggregate(work2, env.out_root.parent)
    text = str(err.value)
    assert "exists and differs" in text
    assert "threshold" in text


def test_target_exists_and_differs_force_overwrites(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    run_sharded(env, work, num_shards=2, shard_indices=(0, 1))
    _aggregate(work, env.out_root.parent)

    work2 = tmp_path / "work2"
    run_sharded(
        env,
        work2,
        num_shards=2,
        shard_indices=(0, 1),
        dotlist=["pipeline.trend_alignment.threshold=0.9"],
    )
    out = _aggregate(work2, env.out_root.parent, force=True)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    threshold = manifest["config"]["groups"][0]["stages"]["trend_alignment"][
        "threshold"
    ]
    assert threshold == 0.9
