"""Generate a loadable run, dataset, and filter YAML tree for tests."""

import textwrap


def stage_lookup(cfg):
    return {stage.name: stage for stage in cfg.iter_stages()}


def write_configs(
    tmp_path,
    *,
    run_extra="",
    dataset_extra="",
    trend_overrides="",
    pipeline_yaml=None,
    min_slice_frames=1,
    group_mode="single",
):
    if pipeline_yaml is None:
        pipelines = {
            "single": textwrap.dedent(f"""\
                pipeline:
                  - group: default
                    stages:
                      sudden_change: {{type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}}
                      motionless: {{type: MotionlessTrimFilter, config: ../filters/motionless.yaml}}
                      trend_alignment:
                        type: TrendAlignmentFilter
                        config: ../filters/trend_alignment.yaml
                        {trend_overrides}
                """).rstrip(),
            "multi": textwrap.dedent("""\
                pipeline:
                  - group: trim
                    stages:
                      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}
                  - group: quality
                    stages:
                      sudden_change: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}
                      trend_alignment: {type: TrendAlignmentFilter, config: ../filters/trend_alignment.yaml}
                """).rstrip(),
            "multi_reversed": textwrap.dedent("""\
                pipeline:
                  - group: quality
                    stages:
                      sudden_change: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}
                      trend_alignment: {type: TrendAlignmentFilter, config: ../filters/trend_alignment.yaml}
                  - group: trim
                    stages:
                      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}
                """).rstrip(),
        }
        try:
            pipeline_yaml = pipelines[group_mode]
        except KeyError as error:
            raise ValueError(f"unknown group_mode {group_mode!r}") from error
    (tmp_path / "filters").mkdir(parents=True)
    (tmp_path / "datasets").mkdir()
    (tmp_path / "runs").mkdir()
    import shutil, pathlib

    repo = pathlib.Path(__file__).parent.parent.parent
    for f in ("sudden_change", "motionless", "trend_alignment"):
        shutil.copy(repo / "configs" / "filters" / f"{f}.yaml", tmp_path / "filters")
    (tmp_path / "datasets" / "ds.yaml").write_text(textwrap.dedent(f"""\
        name: synth_ds
        root_uri: /nonexistent/synth_ds
        duplicate_episode_policy: error
        signals:
          state: {{source_key: observation.state}}
          action: {{source_key: action}}
        filter_overrides:
          sudden_change: {{inputs: [state, action]}}
          motionless: {{inputs: {{score: [state]}}}}
          trend_alignment:
            comparisons:
              - name: joint_abs
                state_signal: state
                action_signal: action
                dims: [0, 1, 2, 3, 4, 5, 6]
                action_semantics: absolute
                mandatory_dims: [0, 1, 2, 3, 4, 5]
                optional_dims: [6]
                skip_dims: []
                gripper_dims: [6]
                threshold: null
                gripper_threshold: null
                not_applicable_policy: null
        {dataset_extra}"""))
    run_header = textwrap.dedent("""\
        dataset: ../datasets/ds.yaml
        output_root: /tmp/out
        partition: {num_shards: 1}
        executor: {kind: serial, workers: 1}
        """).rstrip()
    run_parts = [
        run_header,
        pipeline_yaml.rstrip(),
        f"min_slice_frames: {min_slice_frames}",
    ]
    extra = textwrap.dedent(run_extra).strip()
    if extra:
        run_parts.append(extra)
    (tmp_path / "runs" / "run.yaml").write_text("\n".join(run_parts) + "\n")
    return str(tmp_path / "runs" / "run.yaml")
