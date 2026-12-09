import json

import pytest

from dfp.config import (
    load_run_config,
    redact_error,
    reject_credential_keys,
    resolve_config,
    validate_runtime_config,
)
from tests.support.confighelper import stage_lookup as _stage_lookup
from tests.support.confighelper import write_configs


def _canonical_resolved(cfg):
    return json.dumps(cfg.resolved_snapshot, sort_keys=True, separators=(",", ":"))


def test_load_and_cascade(tmp_path):
    cfg = load_run_config(write_configs(tmp_path))
    trend = _stage_lookup(cfg)["trend_alignment"]
    comp = trend.config["comparisons"][0]
    # Null comparison values inherit the effective stage threshold.
    assert comp["threshold"] == 0.65
    assert comp["gripper_threshold"] == 0.65
    assert comp["not_applicable_policy"] == "filter"


def test_trend_low_motion_policy_defaults_to_not_applicable_policy(tmp_path):
    cfg = load_run_config(write_configs(tmp_path))
    comp = _stage_lookup(cfg)["trend_alignment"].config["comparisons"][0]
    assert comp["low_motion_policy"] == "filter"


def test_trend_low_motion_policy_rejects_unknown_value(tmp_path):
    path = write_configs(
        tmp_path, trend_overrides="overrides: {low_motion_policy: bogus}"
    )
    with pytest.raises(Exception, match="low_motion_policy"):
        load_run_config(path)


def test_window_is_rejected_as_removed_training_configuration(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(Exception, match="window"):
        resolve_config(path, dotlist=["window.action_size=32"])


def test_resolved_snapshot_is_horizon_independent(tmp_path):
    cfg = resolve_config(write_configs(tmp_path))
    assert not hasattr(cfg, "window")
    assert "window" not in cfg.resolved_snapshot


def test_resolved_snapshot_excludes_execution(tmp_path):
    cfg1 = load_run_config(write_configs(tmp_path))
    cfg2 = load_run_config(
        write_configs(
            tmp_path / "b",
            run_extra="",
        )
    )
    # Execution-only changes do not affect the resolved (behavior) snapshot.
    cfg2.execution["output_root"] = "/elsewhere"
    assert json.dumps(cfg1.resolved_snapshot, sort_keys=True) == json.dumps(
        cfg2.resolved_snapshot, sort_keys=True
    )
    assert "output_root" not in json.dumps(cfg1.resolved_snapshot)


def test_resolved_snapshot_contains_ordered_groups_and_min_slice_frames(tmp_path):
    cfg = resolve_config(write_configs(tmp_path))
    assert cfg.resolved_snapshot["groups"][0]["group"] == "default"
    assert list(cfg.resolved_snapshot["groups"][0]["stages"]) == [
        "motionless",
        "sudden_change",
        "trend_alignment",
    ]
    assert cfg.resolved_snapshot["min_slice_frames"] == 1
    assert "stages" not in cfg.resolved_snapshot


def test_resolved_snapshot_changes_for_group_order_boundary_name_and_min_slice(
    tmp_path,
):
    one = resolve_config(write_configs(tmp_path / "one"))
    two_groups = """\
pipeline:
  - group: trim
    stages:
      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}
  - group: quality
    stages:
      sudden_change: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}
      trend_alignment: {type: TrendAlignmentFilter, config: ../filters/trend_alignment.yaml}
"""
    split = resolve_config(write_configs(tmp_path / "split", pipeline_yaml=two_groups))
    renamed = resolve_config(
        write_configs(
            tmp_path / "renamed",
            pipeline_yaml=two_groups.replace("group: trim", "group: trim_v2"),
        )
    )
    reordered = resolve_config(
        write_configs(
            tmp_path / "reordered",
            pipeline_yaml=two_groups.replace(
                "  - group: trim\n    stages:\n      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
                "",
            )
            + "  - group: trim\n    stages:\n      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
        )
    )
    threshold = resolve_config(
        write_configs(tmp_path / "threshold"),
        dotlist=["min_slice_frames=8"],
    )
    values = {
        _canonical_resolved(cfg) for cfg in (one, split, renamed, reordered, threshold)
    }
    assert len(values) == 5


def test_yaml_and_dotlist_min_slice_produce_same_resolved_snapshot(tmp_path):
    from_yaml = resolve_config(write_configs(tmp_path / "yaml", min_slice_frames=8))
    from_dotlist = resolve_config(
        write_configs(tmp_path / "dotlist"),
        dotlist=["min_slice_frames=8"],
    )
    assert _canonical_resolved(from_yaml) == _canonical_resolved(from_dotlist)


def test_cli_dotlist_override(tmp_path):
    path = write_configs(tmp_path)
    cfg = load_run_config(path, dotlist=["pipeline.trend_alignment.threshold=0.7"])
    stages = _stage_lookup(cfg)
    assert stages["trend_alignment"].config["threshold"] == 0.7
    assert stages["trend_alignment"].config["comparisons"][0]["threshold"] == 0.7


def test_pipeline_groups_preserve_group_order_and_sort_stages(tmp_path):
    pipeline = """\
pipeline:
  - group: trim
    stages:
      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}
  - group: quality
    stages:
      trend_alignment: {type: TrendAlignmentFilter, config: ../filters/trend_alignment.yaml}
      sudden_change: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}
"""
    cfg = resolve_config(write_configs(tmp_path, pipeline_yaml=pipeline))
    assert [group.name for group in cfg.groups] == ["trim", "quality"]
    assert list(cfg.groups[1].stages) == ["sudden_change", "trend_alignment"]


def test_stage_dotlist_and_top_level_min_slice_frames(tmp_path):
    cfg = resolve_config(
        write_configs(tmp_path),
        dotlist=[
            "pipeline.trend_alignment.threshold=0.7",
            "min_slice_frames=8",
        ],
    )
    stages = _stage_lookup(cfg)
    assert stages["trend_alignment"].config["threshold"] == 0.7
    assert cfg.min_slice_frames == 8


@pytest.mark.parametrize("value", [0, -1, 1.5, "'8'", True])
def test_min_slice_frames_is_strict_positive_int(tmp_path, value):
    path = write_configs(tmp_path)
    rendered = str(value).lower() if type(value) is bool else str(value)
    with pytest.raises((TypeError, ValueError), match="min_slice_frames"):
        resolve_config(path, dotlist=[f"min_slice_frames={rendered}"])


@pytest.mark.parametrize(
    "pipeline",
    [
        "pipeline: {}\n",
        "pipeline: []\n",
        "pipeline:\n  - 7\n",
        "pipeline:\n  - stages:\n      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
        "pipeline:\n  - group: trim\n",
        "pipeline:\n  - group: ''\n    stages:\n      a: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
        "pipeline:\n  - group: bad.name\n    stages:\n      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
        "pipeline:\n  - group: g\n    stages: {}\n",
        "pipeline:\n  - group: g\n    stages:\n      bad.name: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
        "pipeline:\n  - group: g\n    stages:\n      a: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n  - group: g\n    stages:\n      b: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}\n",
        "pipeline:\n  - group: g1\n    stages:\n      a: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n  - group: g2\n    stages:\n      a: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}\n",
    ],
)
def test_invalid_group_structures_fail_during_resolution(tmp_path, pipeline):
    with pytest.raises((TypeError, ValueError), match="pipeline|group|stage"):
        resolve_config(write_configs(tmp_path, pipeline_yaml=pipeline))


def test_dotlist_cannot_rewrite_group_structure(tmp_path):
    path = write_configs(tmp_path)
    for item in (
        "pipeline.0.group=renamed",
        "pipeline.default.stages={}",
        "pipeline.default={}",
    ):
        with pytest.raises(ValueError, match="pipeline stage|filter parameter"):
            resolve_config(path, dotlist=[item])


def test_unknown_key_rejected(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(Exception):
        load_run_config(path, dotlist=["pipeline.trend_alignment.no_such_param=1"])


def test_filter_overrides_key_must_match_stage(tmp_path):
    path = write_configs(tmp_path, dataset_extra="")
    # Dataset overrides must reference a declared stage name.
    run = tmp_path / "runs" / "run.yaml"
    run.write_text(
        run.read_text().replace("  sudden_change:", "  sudden_change_v2:", 1)
    )
    with pytest.raises(ValueError, match="filter_overrides"):
        load_run_config(str(run))


def test_dim_classification_rejects(tmp_path):
    bad = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(ds.read_text().replace("optional_dims: [6]", "optional_dims: [5, 6]"))
    with pytest.raises(ValueError, match="disjoint|union|overlap"):
        load_run_config(bad)


def test_shard_truth_table_run_only(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="shard"):
        load_run_config(path, dotlist=["partition.num_shards=4"])
    cfg = load_run_config(path, dotlist=["partition.num_shards=4"], shard_index=2)
    assert cfg.partition["num_shards"] == 4 and cfg.execution["shard_index"] == 2
    with pytest.raises(ValueError, match="shard"):
        load_run_config(path, dotlist=["partition.num_shards=4"], shard_index=4)
    # Resolving config for inspect or aggregate does not require a shard index.
    cfg2 = resolve_config(path, dotlist=["partition.num_shards=4"])
    assert cfg2.partition["num_shards"] == 4


def test_official_example_configs_load(tmp_path):
    # Structured schemas merge filter inputs and comparisons correctly.
    cfg = resolve_config(write_configs(tmp_path))
    stages = _stage_lookup(cfg)
    assert stages["sudden_change"].config["inputs"] == ["state", "action"]
    assert stages["motionless"].config["inputs"]["score"] == ["state"]
    assert len(stages["trend_alignment"].config["comparisons"]) == 1


def test_explicit_int_keyed_dim_map_survives_config_resolution(tmp_path):
    # OmegaConf/JSON both tend to stringify dict keys; TrendAlignmentFilter
    # indexes dim_map with integer dims at runtime (comp["dim_map"][d]), so a
    # merge-layer regression that stringified them would raise KeyError on
    # real data. Nothing else in the suite resolves a config with an explicit
    # dim_map through YAML, so this is the only guard against that.
    path = write_configs(tmp_path)
    dataset = tmp_path / "datasets" / "ds.yaml"
    dataset.write_text(
        dataset.read_text().replace(
            "dims: [0, 1, 2, 3, 4, 5, 6]",
            "dims: [0, 1, 2, 3, 4, 5, 6]\n"
            "        dim_map: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}",
            1,
        )
    )
    cfg = resolve_config(path)
    comparison = _stage_lookup(cfg)["trend_alignment"].config["comparisons"][0]
    assert comparison["dim_map"] == {index: index for index in range(7)}
    assert all(type(key) is int for key in comparison["dim_map"])


def test_range_validation_rejects(tmp_path):
    # Range and type validation is centralized.
    path = write_configs(tmp_path)
    for bad in (
        "pipeline.trend_alignment.max_lag=-1",
        "pipeline.trend_alignment.threshold=1.5",
        "pipeline.motionless.frac=2.0",
        "executor.workers=0",
    ):
        with pytest.raises(ValueError):
            resolve_config(path, dotlist=[bad])


def test_snapshots_redacted_and_serializable(tmp_path):
    # All config snapshots are serializable immediately after resolution.
    cfg = resolve_config(write_configs(tmp_path))
    snaps = cfg.snapshots()
    assert set(snaps) == {"source", "resolved", "execution"}
    json.dumps(snaps, sort_keys=True, allow_nan=False)


def test_nested_comparison_unknown_key_rejected(tmp_path):
    # Nested typed schemas reject unknown comparison fields during merge.
    ds_extra = tmp_path / "datasets" / "ds.yaml"
    path = write_configs(tmp_path)
    ds_extra.write_text(
        ds_extra.read_text().replace(
            "gripper_dims: [6]", "gripper_dims: [6]\n                no_such_field: 1"
        )
    )
    with pytest.raises(Exception):
        resolve_config(path)


def test_nested_wrong_element_type_rejected(tmp_path):
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(
        ds.read_text().replace("dims: [0, 1, 2, 3, 4, 5, 6]", "dims: [0, oops, 2]")
    )
    with pytest.raises(Exception):
        resolve_config(path)


def test_stage_type_mismatch_rejected(tmp_path):
    # Stage declarations and filter YAML must name the same filter type.
    path = write_configs(tmp_path)
    fy = tmp_path / "filters" / "sudden_change.yaml"
    fy.write_text(
        fy.read_text().replace("type: SuddenChangeFilter", "type: MotionlessTrimFilter")
    )
    with pytest.raises(ValueError, match="type"):
        resolve_config(path)


def test_dataset_dotlist_root_uri_override(tmp_path):
    cfg2 = resolve_config(
        write_configs(tmp_path / "b"), dotlist=["dataset.root_uri=/elsewhere"]
    )
    assert cfg2.dataset["root_uri"] == "/elsewhere"


def test_credential_keys_rejected():
    with pytest.raises(ValueError, match="credential"):
        reject_credential_keys({"dataset": {"s3_Access_Key": "x"}})
    with pytest.raises(ValueError, match="credential"):
        reject_credential_keys({"a": [{"PASSWORD": "y"}]})


@pytest.mark.parametrize(
    "message",
    [
        "aws_secret_access_key=TOPSECRET secret_key=SECOND",
        "{'token': 'TOPSECRET'}",
        '{"password":"TOPSECRET"}',
        "{'token': ['TOPSECRET', 'SECOND']}",
        "Authorization: Bearer TOPSECRET SECOND",
        "request failed using Bearer TOPSECRET",
        "Authorization header Bearer 'TOPSECRET'",
        "X-Api-Key: TOPSECRET",
    ],
)
def test_error_redaction_handles_composite_and_quoted_credential_keys(message):
    redacted = redact_error(message)
    assert "TOPSECRET" not in redacted
    assert "SECOND" not in redacted
    assert "<redacted>" in redacted


def test_dataset_name_path_safety(tmp_path):
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(ds.read_text().replace("name: synth_ds", "name: schema=name"))
    assert load_run_config(path).dataset["name"] == "schema=name"

    for unsafe_name in ("a/b", "..", "two words"):
        ds.write_text(
            ds.read_text().replace("name: schema=name", f"name: {unsafe_name}")
        )
        with pytest.raises(ValueError, match="name"):
            load_run_config(path)
        ds.write_text(
            ds.read_text().replace(f"name: {unsafe_name}", "name: schema=name")
        )


def test_dotlist_injected_credential_key_rejected_dataset_scope(tmp_path):
    # Credential-like keys injected through dataset overrides are rejected.
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="credential"):
        resolve_config(path, dotlist=["dataset.injected_secret_token=abc123"])


def test_dotlist_injected_credential_key_rejected_run_top_level(tmp_path):
    # Credential-like keys injected at run scope are also rejected.
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="credential"):
        resolve_config(path, dotlist=["my_password=x"])


def test_gripper_dims_duplicate_rejected(tmp_path):
    # Dimension classification lists may not contain duplicates.
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(ds.read_text().replace("gripper_dims: [6]", "gripper_dims: [6, 6]"))
    with pytest.raises(ValueError, match="duplicate"):
        resolve_config(path)


def test_delta_compare_mode_rejected(tmp_path):
    # delta_compare_mode is validated even when delta semantics are inactive.
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(
        ds.read_text().replace(
            "action_semantics: absolute",
            "action_semantics: absolute\n        delta_compare_mode: integrat",
        )
    )
    with pytest.raises(ValueError, match="delta_compare_mode"):
        load_run_config(path)


def test_not_applicable_policy_rejected(tmp_path):
    # not_applicable_policy is case-sensitive; null continues to inherit.
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(
        ds.read_text().replace(
            "not_applicable_policy: null", "not_applicable_policy: Keep"
        )
    )
    with pytest.raises(ValueError, match="not_applicable_policy"):
        load_run_config(path)


def test_action_timing_rejected(tmp_path):
    # Only leads_state timing is supported.
    path = write_configs(tmp_path)
    ds = tmp_path / "datasets" / "ds.yaml"
    ds.write_text(
        ds.read_text().replace(
            "action_semantics: absolute",
            "action_semantics: absolute\n        action_timing: lags_state",
        )
    )
    with pytest.raises(ValueError, match="action_timing"):
        load_run_config(path)


def test_dotlist_unknown_stage_rejected(tmp_path):
    # Overrides for an unknown stage report the stage name directly.
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="unknown pipeline stage"):
        resolve_config(path, dotlist=["pipeline.no_such_stage.threshold=0.5"])


def test_stage_name_cannot_conflict_with_dotlist_separator(tmp_path):
    path = write_configs(tmp_path)
    run = tmp_path / "runs" / "run.yaml"
    run.write_text(run.read_text().replace("  sudden_change:", "  sudden.change:", 1))
    with pytest.raises(ValueError, match="stage names"):
        resolve_config(path)


@pytest.mark.parametrize(
    "scope,mutate",
    [
        (
            "run YAML",
            lambda root: (
                root / "runs" / "run.yaml",
                "num_shards: 1",
                'num_shards: "1"',
            ),
        ),
        (
            "dataset YAML",
            lambda root: (
                root / "datasets" / "ds.yaml",
                "source_key: action",
                "source_key: 123",
            ),
        ),
        (
            "filter YAML",
            lambda root: (
                root / "filters" / "sudden_change.yaml",
                "multiplier: 1.0",
                'multiplier: "1.0"',
            ),
        ),
    ],
)
def test_raw_layers_reject_type_coercion(tmp_path, scope, mutate):
    path = write_configs(tmp_path)
    target, old, new = mutate(tmp_path)
    target.write_text(target.read_text().replace(old, new, 1))
    with pytest.raises(TypeError, match="must be"):
        resolve_config(path)


def test_dotlist_rejects_string_numeric_and_bool_as_int(tmp_path):
    path = write_configs(tmp_path)
    for item in ("partition.num_shards='2'", "executor.workers=true"):
        with pytest.raises(TypeError, match="must be int"):
            resolve_config(path, dotlist=[item])


def test_integer_literal_is_valid_for_float_field(tmp_path):
    path = write_configs(tmp_path)
    cfg = resolve_config(path, dotlist=["pipeline.trend_alignment.threshold=1"])
    assert _stage_lookup(cfg)["trend_alignment"].config["threshold"] == 1.0


def test_yaml_and_dotlist_interpolation_forbidden_before_resolution(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DFP_TEST_SECRET", "do-not-persist")
    path = write_configs(tmp_path)
    run = tmp_path / "runs" / "run.yaml"
    run.write_text(
        run.read_text().replace(
            "output_root: /tmp/out", "output_root: ${oc.env:DFP_TEST_SECRET}"
        )
    )
    with pytest.raises(ValueError, match="interpolation") as error:
        resolve_config(path)
    assert "do-not-persist" not in str(error.value)

    path2 = write_configs(tmp_path / "dotlist")
    with pytest.raises(ValueError, match="interpolation") as error2:
        resolve_config(
            path2,
            dotlist=[
                "dataset.root_uri=${oc.env:DFP_TEST_SECRET}",
            ],
        )
    assert "do-not-persist" not in str(error2.value)


def test_unknown_run_and_dataset_keys_rejected(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        resolve_config(path, dotlist=["widnow.stride=2"])
    with pytest.raises(ValueError, match="unknown"):
        resolve_config(path, dotlist=["dataset.typo_field=2"])


def test_invalid_executor_and_duplicate_policy_rejected(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="executor.kind"):
        resolve_config(path, dotlist=["executor.kind=ray"])
    with pytest.raises(ValueError, match="duplicate_episode_policy"):
        resolve_config(path, dotlist=["dataset.duplicate_episode_policy=merge"])


def test_filter_inputs_and_motionless_boundaries_rejected(tmp_path):
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match="non-empty"):
        resolve_config(path, dotlist=["pipeline.sudden_change.inputs=[]"])
    with pytest.raises(ValueError, match="duplicate"):
        resolve_config(path, dotlist=["pipeline.sudden_change.inputs=[state,state]"])
    with pytest.raises(ValueError, match="min_trim_frames"):
        resolve_config(path, dotlist=["pipeline.motionless.min_trim_frames=-1"])
    with pytest.raises(ValueError, match="min_kept_frames"):
        resolve_config(path, dotlist=["pipeline.motionless.min_kept_frames=0"])


def test_motionless_physical_window_settings_load(tmp_path):
    path = write_configs(tmp_path)
    # A filter YAML written before the physical tolerances existed still
    # resolves, with the schema defaults filled in.
    template = tmp_path / "filters" / "motionless.yaml"
    template.write_text(
        "".join(
            line
            for line in template.read_text().splitlines(keepends=True)
            if not line.startswith(("score_mode", "physical_"))
        )
    )
    config = _stage_lookup(resolve_config(path))["motionless"].config
    assert config["score_mode"] == "relative_quantile"
    assert config["physical_window_seconds"] == 0.4
    assert config["physical_position_m"] == 0.002
    assert config["physical_rotation_rad"] == 0.008726646259971648
    assert config["physical_gripper"] == 0.01
    with pytest.raises(ValueError, match="score_mode"):
        resolve_config(path, dotlist=["pipeline.motionless.score_mode=bogus"])
    with pytest.raises(ValueError, match="physical_position_m"):
        resolve_config(path, dotlist=["pipeline.motionless.physical_position_m=0"])


def test_motionless_template_defaults_to_removing_static_spans(tmp_path):
    path = write_configs(tmp_path)
    config = _stage_lookup(resolve_config(path))["motionless"].config
    # The repository template trims the head and tail, then removes the
    # static spans inside what it kept.
    assert config["scope"] == "full_episode"
    assert (config["min_static_seconds"], config["boundary_keep_seconds"]) == (2.0, 0.1)
    assert config["physical_joint_rad"] == config["physical_rotation_rad"]
    # A filter YAML written before the scope existed resolves the same way;
    # the previous behaviour stays one override away.
    legacy = _stage_lookup(
        resolve_config(path, dotlist=["pipeline.motionless.scope=head_tail"])
    )["motionless"].config
    assert legacy["scope"] == "head_tail"
    for item, message in (
        ("pipeline.motionless.scope=bogus", "scope must be"),
        ("pipeline.motionless.min_static_seconds=0", "min_static_seconds"),
        ("pipeline.motionless.boundary_keep_seconds=-1", "boundary_keep_seconds"),
        ("pipeline.motionless.physical_joint_rad=0", "physical_joint_rad"),
    ):
        with pytest.raises(ValueError, match=message):
            resolve_config(path, dotlist=[item])


def test_motionless_runtime_validation_accepts_mixed_state_layouts(tmp_path):
    from types import SimpleNamespace

    from dfp.lerobot.signals import OrientationGroupSpec, SignalSpec, derive_layout

    cfg = resolve_config(write_configs(tmp_path))
    names = [f"joint_{i}.pos" for i in range(6)] + ["gripper.pos"]
    action = derive_layout(SignalSpec(source_key="action"), names)
    meta = SimpleNamespace(
        features={
            "observation.state": {"shape": [7], "names": names},
            "action": {"shape": [7], "names": names},
        }
    )
    # Six joints and a gripper in one signal: scored dimension by dimension.
    layout = derive_layout(SignalSpec(source_key="observation.state"), names)
    assert layout.final_roles == ["joint"] * 6 + ["gripper"]
    validate_runtime_config(cfg, meta, layouts={"state": layout, "action": action})
    # A position, a quaternion and a gripper, as many arms report their
    # end-effector: the orientation group turns the quaternion into a rotvec.
    pose_names = [f"p{i}" for i in range(8)]
    layout = derive_layout(
        SignalSpec(
            source_key="observation.state",
            roles=["ee_pos"] * 3 + ["ee_rot"] * 4 + ["gripper"],
            orientation=[
                OrientationGroupSpec(dims=[3, 4, 5, 6], representation="quaternion")
            ],
        ),
        pose_names,
    )
    assert layout.final_roles == ["ee_pos"] * 3 + ["ee_rot"] * 3 + ["gripper"]
    validate_runtime_config(cfg, meta, layouts={"state": layout, "action": action})
    # A quaternion that was not declared as an orientation group cannot be
    # scored, and the run stops before any episode is read.
    layout = derive_layout(
        SignalSpec(
            source_key="observation.state", roles=["ee_pos"] * 3 + ["ee_rot"] * 4
        ),
        pose_names[:7],
    )
    with pytest.raises(ValueError, match="motionless: 'state' cannot be scored"):
        validate_runtime_config(cfg, meta, layouts={"state": layout, "action": action})


@pytest.mark.parametrize("key", ["min_length", "min_overlap", "min_da_points"])
def test_trend_analysis_minima_must_be_positive(tmp_path, key):
    path = write_configs(tmp_path)
    with pytest.raises(ValueError, match=key):
        resolve_config(path, dotlist=[f"pipeline.trend_alignment.{key}=0"])


def test_trend_comparison_dims_must_be_non_empty(tmp_path):
    path = write_configs(tmp_path)
    dataset = tmp_path / "datasets" / "ds.yaml"
    text = dataset.read_text()
    text = text.replace("dims: [0, 1, 2, 3, 4, 5, 6]", "dims: []", 1)
    text = text.replace("mandatory_dims: [0, 1, 2, 3, 4, 5]", "mandatory_dims: []", 1)
    text = text.replace("optional_dims: [6]", "optional_dims: []", 1)
    text = text.replace("gripper_dims: [6]", "gripper_dims: []", 1)
    dataset.write_text(text)
    with pytest.raises(ValueError, match="dims must be non-empty"):
        resolve_config(path)


def test_duplicate_source_keys_are_allowed(tmp_path):
    path = write_configs(tmp_path)
    dataset = tmp_path / "datasets" / "ds.yaml"
    dataset.write_text(
        dataset.read_text().replace(
            "source_key: action", "source_key: observation.state"
        )
    )
    cfg = resolve_config(path)
    assert (
        cfg.dataset["signals"]["state"].source_key
        == cfg.dataset["signals"]["action"].source_key
    )


def test_s3_root_uri_rejects_credentials_and_noncanonical_paths(tmp_path):
    path = write_configs(tmp_path)
    for uri in (
        "s3://user:pass@bucket/path",
        "s3://bucket/path?token=value",
        "s3://bucket/path#fragment",
        "s3://bucket/a/../b",
        "s3://bucket/a//b",
    ):
        with pytest.raises(ValueError, match="root_uri|canonical"):
            resolve_config(path, dotlist=[f"dataset.root_uri={uri}"])


def test_s3_root_uri_uses_backend_canonical_parser(tmp_path):
    path = write_configs(tmp_path)
    uri = "s3://bucket/path@revision/"
    cfg = resolve_config(path, dotlist=[f"dataset.root_uri={uri}"])
    assert cfg.dataset["root_uri"] == uri


def test_source_snapshot_preserves_raw_inputs_and_paths(tmp_path):
    path = write_configs(tmp_path)
    cfg = resolve_config(path, dotlist=["pipeline.trend_alignment.threshold=0.7"])
    source = cfg.source_snapshot
    assert set(source) == {"paths", "run", "dataset", "filters", "dotlist"}
    assert set(source["filters"]) == set(_stage_lookup(cfg))
    assert source["dotlist"] == ["pipeline.trend_alignment.threshold=0.7"]
    declaration = source["run"]["pipeline"][0]["stages"]["trend_alignment"]
    assert declaration.get("overrides") is None


def test_runtime_validation_flattens_nested_feature_names(tmp_path):
    from types import SimpleNamespace

    cfg = resolve_config(write_configs(tmp_path))
    meta = SimpleNamespace(
        features={
            "observation.state": {
                "shape": [7],
                "names": {"arm": ["j0", "j1"], "hand": ["grip"]},
            },
            "action": {"shape": [7], "names": [f"a{i}" for i in range(7)]},
        }
    )
    with pytest.raises(ValueError, match="names length"):
        validate_runtime_config(cfg, meta, layouts={})


@pytest.mark.parametrize("shape", [None, [], [0], [True], ["7"], [3, 224, 224]])
def test_runtime_validation_requires_positive_integer_shape(tmp_path, shape):
    from types import SimpleNamespace

    cfg = resolve_config(write_configs(tmp_path))
    meta = SimpleNamespace(
        features={
            "observation.state": {"shape": shape},
            "action": {"shape": [7]},
        }
    )
    with pytest.raises(ValueError, match="shape"):
        validate_runtime_config(cfg, meta, layouts={})
