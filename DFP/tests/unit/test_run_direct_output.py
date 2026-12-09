import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dfp.runner import layout
from tests.support.golden import prepare_env, run_direct


def _run(env, *, force=False, dotlist=()):
    return run_direct(env, dotlist=dotlist, force=force)


def _prepare_wide_dim_map_env(tmp_path):
    """A run/dataset pair whose trend_alignment dim_map spans two-digit keys.

    Regression fixture for the config_matches bug: a resolved config's
    dim_map has int keys (tests/unit/test_config.py::
    test_explicit_int_keyed_dim_map_survives_config_resolution guarantees
    that), while its own manifest.json round-trip has string keys.
    canonical_json's sort_keys sorts the original keys before stringifying,
    so int order (..., 9, 10, 11) and string order ("10", "11", ..., "9")
    disagree once a two-digit key is present, and the two sides of an
    otherwise-identical config compare unequal.
    """
    from tests.support.confighelper import write_configs
    from tests.support.golden import GoldenEnv
    from tests.support.v3fixture import build_v3_dataset, simple_episode

    dims = list(range(12))
    ds_root = tmp_path / "dataset"
    build_v3_dataset(
        ds_root, [simple_episode(0, T=40, state_dim=12, seed=900)], state_dim=12
    )

    run_yaml = Path(write_configs(tmp_path / "cfg"))
    ds_yaml = tmp_path / "cfg" / "datasets" / "ds.yaml"
    dim_map = {index: index for index in dims}
    ds_yaml.write_text(
        "name: synth_ds\n"
        f"root_uri: {ds_root}\n"
        "duplicate_episode_policy: error\n"
        "signals:\n"
        "  state: {source_key: observation.state}\n"
        "  action: {source_key: action}\n"
        "filter_overrides:\n"
        "  sudden_change: {inputs: [state, action]}\n"
        "  motionless: {inputs: {score: [state]}}\n"
        "  trend_alignment:\n"
        "    comparisons:\n"
        "      - name: joint_abs\n"
        "        state_signal: state\n"
        "        action_signal: action\n"
        f"        dims: {dims}\n"
        f"        dim_map: {dim_map}\n"
        "        action_semantics: absolute\n"
        f"        mandatory_dims: {dims[:-1]}\n"
        f"        optional_dims: [{dims[-1]}]\n"
        "        skip_dims: []\n"
        f"        gripper_dims: [{dims[-1]}]\n"
        "        threshold: null\n"
        "        gripper_threshold: null\n"
        "        not_applicable_policy: null\n"
    )
    run_yaml.write_text(run_yaml.read_text().replace("/tmp/out", str(tmp_path / "out")))
    return GoldenEnv(
        run_yaml=run_yaml, out_root=tmp_path / "out" / "synth_ds", ds_root=ds_root
    )


def test_rerun_with_two_digit_dim_map_keys_skips(tmp_path, capsys):
    # A same-config, same-dataset rerun must skip (spec Sec5.1 row 3). Before
    # the layout._as_persisted fix this raised "exists with a different
    # config or dataset state" instead, because the live config's dim_map has
    # int keys and the manifest.json round-trip has string keys that sort
    # differently once a two-digit key (10, 11) is present.
    env = _prepare_wide_dim_map_env(tmp_path)
    out = _run(env)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    _run(env)
    assert (out / "episodes.jsonl").stat().st_mtime_ns == first
    assert "skipping" in capsys.readouterr().out


def _bump_last_episode_frame_count(ds_root: Path) -> None:
    """Append one frame to the dataset's last episode, in place.

    Leaves the episode count unchanged but increases the total frame count,
    so a rerun must detect the state change even though episodes matches.
    """
    meta_path = ds_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_table = pq.read_table(meta_path).to_pydict()
    last = len(meta_table["episode_index"]) - 1
    episode_index = meta_table["episode_index"][last]
    chunk_index = meta_table["data/chunk_index"][last]
    file_index = meta_table["data/file_index"][last]
    meta_table["length"][last] += 1
    meta_table["dataset_to_index"][last] += 1
    pq.write_table(pa.table(meta_table), meta_path)

    data_path = (
        ds_root / "data" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.parquet"
    )
    data_table = pq.read_table(data_path)
    last_row = data_table.slice(data_table.num_rows - 1, 1).to_pydict()
    new_row = {
        "index": [last_row["index"][0] + 1],
        "episode_index": [episode_index],
        "frame_index": [last_row["frame_index"][0] + 1],
        "observation.state": last_row["observation.state"],
        "action": last_row["action"],
    }
    appended = pa.concat_tables(
        [data_table, pa.table(new_row, schema=data_table.schema)]
    )
    pq.write_table(appended, data_path)


def test_direct_output_writes_four_files(tmp_path):
    env = prepare_env(tmp_path)
    out = _run(env)
    assert out == env.out_root
    assert sorted(p.name for p in out.iterdir()) == [
        "episodes.jsonl",
        "events.jsonl",
        "manifest.json",
        "summary.json",
    ]


def test_manifest_records_readable_dataset_counts(tmp_path):
    env = prepare_env(tmp_path)
    out = _run(env)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    assert manifest["schema_version"] == 9
    assert manifest["dataset"]["episodes"] == 9
    assert manifest["partition"]["complete"] is True
    assert "identity" not in manifest
    assert "identity_hash" not in manifest


def test_direct_output_redacts_root_uri_query_string(tmp_path):
    # cfg.dataset["root_uri"] (used to open storage) must stay raw, but the
    # manifest must publish the redacted copy from resolved_snapshot -- a
    # directory whose stated purpose is being shipped to colleagues must not
    # carry an unredacted query string, and it must agree with what
    # run_aggregate already publishes (base_config["dataset"]["root_uri"]).
    from tests.support.golden import build_dataset

    # "?" is a legal filesystem character on POSIX; this is a real, openable
    # directory whose literal name looks like a URI query string.
    ds_root = build_dataset(tmp_path / "dataset?token=SECRET123")
    env = prepare_env(tmp_path / "case", dataset_root=ds_root)
    out = _run(env)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    assert "SECRET123" not in manifest["dataset"]["root_uri"]
    assert manifest["dataset"]["root_uri"].endswith("?<redacted>")
    # config.dataset.root_uri (the resolved_snapshot copy) must match too.
    assert manifest["config"]["dataset"]["root_uri"] == manifest["dataset"]["root_uri"]


def test_rerun_with_same_config_skips(tmp_path, capsys):
    env = prepare_env(tmp_path)
    out = _run(env)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    _run(env)
    assert (out / "episodes.jsonl").stat().st_mtime_ns == first
    assert "skipping" in capsys.readouterr().out


def test_force_with_unchanged_config_recomputes_rather_than_skipping(tmp_path):
    # The other half of --force's documented meaning (spec Sec5.1): it is
    # unconditional overwrite, including the "config unchanged" case that
    # would otherwise take the idempotent-skip branch.
    env = prepare_env(tmp_path)
    out = _run(env)
    first = (out / "episodes.jsonl").stat().st_mtime_ns
    out2 = _run(env, force=True)
    assert out2 == out
    assert (out / "episodes.jsonl").stat().st_mtime_ns != first


def test_rerun_with_changed_config_errors(tmp_path):
    env = prepare_env(tmp_path)
    _run(env)
    with pytest.raises(ValueError, match="--force"):
        _run(env, dotlist=["pipeline.trend_alignment.threshold=0.9"])


def test_rerun_with_stale_schema_version_is_not_skipped_and_names_both_versions(
    tmp_path,
):
    # A schema_version mismatch is not a config difference: it must render
    # the two version numbers rather than falling through to config_diff's
    # "(no field-level difference; list order may still differ)".
    env = prepare_env(tmp_path)
    out = _run(env)
    manifest_path = out / layout.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = manifest["schema_version"] - 1
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="--force") as err:
        _run(env)
    text = str(err.value)
    assert "schema_version" in text
    assert str(layout.OUTPUT_SCHEMA_VERSION) in text
    assert "field-level difference" not in text


def test_rerun_with_changed_frame_count_is_not_skipped(tmp_path):
    env = prepare_env(tmp_path)
    out = _run(env)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    original_frames = manifest["dataset"]["frames"]

    _bump_last_episode_frame_count(env.ds_root)

    # Same config, same episode count, but frames changed: this must not be
    # silently treated as "already up to date" just because episodes still
    # matches -- it must be detected the same way a config change is.
    with pytest.raises(ValueError, match="--force"):
        _run(env)

    out2 = _run(env, force=True)
    manifest2 = json.loads((out2 / layout.MANIFEST_NAME).read_text())
    assert manifest2["dataset"]["frames"] == original_frames + 1
    assert manifest2["dataset"]["episodes"] == manifest["dataset"]["episodes"]


def test_force_overwrites_changed_config(tmp_path):
    env = prepare_env(tmp_path)
    _run(env)
    out = _run(env, dotlist=["pipeline.trend_alignment.threshold=0.9"], force=True)
    manifest = json.loads((out / layout.MANIFEST_NAME).read_text())
    threshold = manifest["config"]["groups"][0]["stages"]["trend_alignment"][
        "threshold"
    ]
    assert threshold == 0.9


def test_missing_manifest_is_treated_as_incomplete(tmp_path):
    env = prepare_env(tmp_path)
    out = _run(env)
    (out / layout.MANIFEST_NAME).unlink()
    (out / "episodes.jsonl").write_text("")
    _run(env)
    assert (out / "episodes.jsonl").read_text() != ""


def test_direct_output_rejects_multi_shard_config(tmp_path):
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    env = prepare_env(tmp_path)
    # shard_index=0 is a valid invocation for num_shards=4 (bypasses the
    # unrelated pre-existing shard_index-required-when-sharded check in
    # load_run_config), so the ValueError below is run_shard's own
    # output_root-requires-num_shards==1 guard, which is what this test
    # is meant to exercise.
    cfg = load_run_config(
        str(env.run_yaml), dotlist=["partition.num_shards=4"], shard_index=0
    )
    with pytest.raises(ValueError, match="num_shards"):
        run_shard(cfg, output_root=env.out_root.parent)
