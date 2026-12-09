import json

import pytest

from dfp.runner import layout
from tests.support.golden import prepare_env


def _run_shard(env, work, index, *, num_shards=2, dotlist=(), force=False):
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    full = list(dotlist) + [f"partition.num_shards={num_shards}"]
    cfg = load_run_config(str(env.run_yaml), dotlist=full, shard_index=index)
    return run_shard(cfg, work_root=work, shard_index=index, force=force)


def test_shard_writes_four_files(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    assert out == layout.shard_dir(work, "synth_ds", 0)
    # Subset, not equality: the publish lock also lives in this directory.
    names = {p.name for p in out.iterdir()}
    assert {
        "_COMPLETE.json",
        "config.json",
        "episodes.jsonl",
        "events.jsonl",
    } <= names


def test_complete_marker_records_counts(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    marker = json.loads((out / layout.COMPLETE_NAME).read_text())
    assert marker["shard_index"] == 0
    assert marker["num_shards"] == 2
    assert marker["dataset"]["episodes"] == 9
    assert "result_files" not in marker


def test_completed_shard_is_skipped_on_rerun(tmp_path, capsys):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    _run_shard(env, work, 0)
    assert (out / "episodes.jsonl").stat().st_mtime_ns == first
    assert "skipping" in capsys.readouterr().out


def test_force_with_unchanged_config_recomputes_rather_than_skipping(tmp_path):
    # The other half of --force's documented meaning (spec Sec5.2): it is
    # unconditional overwrite, including the "config unchanged" case that
    # would otherwise take the idempotent-skip branch.
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    out2 = _run_shard(env, work, 0, force=True)
    assert out2 == out
    assert (out / "episodes.jsonl").stat().st_mtime_ns != first


def test_shard_with_changed_config_errors(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    _run_shard(env, work, 0)
    with pytest.raises(ValueError, match="--force"):
        _run_shard(env, work, 0, dotlist=["pipeline.trend_alignment.threshold=0.9"])


def test_shard_with_stale_schema_version_is_not_skipped_and_names_both_versions(
    tmp_path,
):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    marker_path = out / layout.COMPLETE_NAME
    marker = json.loads(marker_path.read_text())
    marker["output_schema_version"] = marker["output_schema_version"] - 1
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError, match="--force") as err:
        _run_shard(env, work, 0)
    text = str(err.value)
    assert "schema_version" in text
    assert str(layout.OUTPUT_SCHEMA_VERSION) in text
    assert "field-level difference" not in text


def test_incomplete_shard_is_rerun(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    out = _run_shard(env, work, 0)
    (out / layout.COMPLETE_NAME).unlink()
    (out / "episodes.jsonl").write_text("")
    _run_shard(env, work, 0)
    assert (out / "episodes.jsonl").read_text() != ""


def test_shard_with_unreadable_config_json_names_the_file(tmp_path):
    """A blank field path in a config diff tells the operator nothing."""
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    shard = _run_shard(env, work, 0)
    (shard / "config.json").write_text("{ truncated")

    with pytest.raises(ValueError) as err:
        _run_shard(env, work, 0)
    text = str(err.value)
    assert "config.json is missing or not valid JSON" in text
    assert "existing: None" not in text
    assert "\n  :\n" not in text


def test_work_mode_refuses_a_published_result_directory(tmp_path):
    """--work OUT would plant shards/ inside a directory meant to ship as-is."""
    from tests.support.golden import run_direct

    env = prepare_env(tmp_path)
    run_direct(env)
    with pytest.raises(ValueError, match="published result directory"):
        _run_shard(env, env.out_root.parent, 0)


def test_work_mode_requires_shard_index(tmp_path):
    from dfp.config import resolve_config
    from dfp.runner.pipeline import run_shard

    env = prepare_env(tmp_path)
    cfg = resolve_config(str(env.run_yaml), dotlist=["partition.num_shards=2"])
    with pytest.raises(ValueError, match="shard_index"):
        run_shard(cfg, work_root=tmp_path / "work", shard_index=None)
