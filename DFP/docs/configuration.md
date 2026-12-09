[English](configuration.md) | [简体中文](configuration.zh.md)

# Configure a dataset

DFP splits the configuration into three layers, so that common filter parameters, dataset semantics and the execution settings of a single run can be reused independently.

```text
configs/
├── filters/       # Algorithm defaults
├── datasets/      # Dataset location, signal semantics, dataset-specific overrides
└── runs/          # The pipeline, shards and executor of this run
```

The repository ships a runnable example in `configs/runs/20260721_so101.yaml` (together with `configs/datasets/svla_so101_pickplace.yaml`); the sections below use placeholders to explain how each field is written.

## Merge order

The same filter parameter is merged with the following priorities, from lowest to highest:

1. `configs/filters/<filter>.yaml`;
2. `filter_overrides.<stage>` in the dataset YAML (the keys must be stage names declared in the pipeline; an unknown key is an immediate error);
3. `pipeline.<stage>.overrides` in the run YAML;
4. the CLI dotlist: `pipeline.<stage>.<parameter>=...`. A dotlist consists of `a.b=value` arguments at the end of the command line.

Every layer goes through strict schema validation. Unknown fields, wrong types, OmegaConf interpolation and fields that look like credentials are immediate errors.

A filter YAML may carry a `type` field; it must be identical to the `type` declared by the stage, otherwise an error is raised.

## Run YAML

```yaml title="configs/runs/my_run.yaml"
dataset: ../datasets/my_robot.yaml
output_root: /path/to/outputs/my_robot

partition: {num_shards: 1}
executor: {kind: serial, workers: 1}

pipeline:
  - group: trim
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
  - group: quality
    stages:
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
min_slice_frames: 1
```

> Groups run in declaration order. The stages within one group independently evaluate the same input slices (a slice is a contiguous frame range handed to a filter for evaluation), and the frame-level keep regions are intersected at the end of the group. Group and stage names must match `[A-Za-z0-9_-]+`; both are unique within one run, and stage names are additionally unique across all groups. Dotlists are routed by prefix: the `dataset.` prefix goes to the dataset layer (for example `dataset.name=`, `dataset.root_uri=`), `pipeline.<stage>.<parameter>` goes to the filter layer of the corresponding stage, and every other key goes to the run layer and is validated against RunSchema — so besides `min_slice_frames`, `output_root=`, `partition.num_shards=`, `executor.kind=`, `executor.workers=` and even `dataset=` (pointing at a different dataset YAML) can all be overridden. `pipeline.<stage>.<parameter>` is the supported filter override form; rewriting the order or the membership of groups through a dotlist is not supported.

After each group finishes, DFP rebuilds the downstream slices from the raw matrix that corresponds to the keep regions of that group. The order of the groups therefore determines behavior; within one group, the order in which the stages are written does not affect the result.

> `pipeline` must be a list; the dict-style form is rejected. The output schema version is `OUTPUT_SCHEMA_VERSION` in `dfp/io/results.py`; the group order, boundaries, names and `min_slice_frames` are all written into the resolved config and take part in the rerun comparison.

### Training sampling boundaries

DFP publishes only half-open `keep_segments`. It takes no prediction horizon, observation history or sampling stride, and it computes no training sample start points. The training repository must compute the start points on its own, inside each kept segment, with its own model configuration. A field named `window` is not accepted in the run YAML; the strict schema rejects it.

## Dataset YAML

```yaml title="configs/datasets/my_robot.yaml"
name: my_robot
root_uri: /path/to/datasets/my_robot
duplicate_episode_policy: error
review_video_key: null

signals:
  state:
    source_key: observation.state
    include_dims: null
    scale: null
    dim_names: null
    roles: null
    orientation: []
  action:
    source_key: action

filter_overrides:
  sudden_change:
    inputs: [state, action]
  motionless:
    inputs:
      score: [state]
      diagnostic: [action]
  trend_alignment:
    comparisons:
      - name: joint_abs
        state_signal: state
        action_signal: action
        dims: [0, 1, 2, 3, 4, 5]
        dim_map: null
        action_semantics: absolute
        action_timing: leads_state
        delta_compare_mode: integrate
        mandatory_dims: [0, 1, 2, 3, 4]
        optional_dims: [5]
        skip_dims: []
        gripper_dims: [5]
        threshold: null
        gripper_threshold: null
        not_applicable_policy: null
        low_motion_policy: null
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | required | Dataset name, used as the output directory name; the allowed characters are `^[A-Za-z0-9_.=-]+$`, and the name must not be `.` or `..` |
| `root_uri` | string | required | Local directory or S3 path; see [Dataset paths](#dataset-paths) |
| `duplicate_episode_policy` | `error\|first\|last` | `error` | Resolution policy for duplicate episodes |
| `signals` | mapping | required | Mapping from named canonical signals to their specs; at least one. For the syntax, see [Signal preprocessing](signals.md) |
| `review_video_key` | string / null | `null` | Video feature key used to locate video segments for review, for example `observation.images.cam`; see below |
| `filter_overrides` | mapping | `{}` | Filter parameter overrides keyed by stage name; a stage name that does not appear in the pipeline is an error |

`review_video_key` selects the video view used for human review. When it is set, DFP locates the video of that view for each episode: every line of `episodes.jsonl` carries `video_segments` (video URI, frame range and time range), and events carry `video_key`, `video_uri` and `video_time_range`. When it is `null`, DFP falls back in order: if the `video_keys` of all filter configurations combined contain exactly one key, that key is used; otherwise, if the dataset has exactly one video feature, that feature is used; if neither is the case, no video segments are located for review and `video_segments` is an empty list. A failed lookup is recorded only in `video_error` or in the `error_reason` of the event, and does not change the filter decision.

`low_motion_policy` can be written at the stage level or on a single comparison. It applies to one specific `not_applicable` case only: every mandatory dim of the comparison is skipped for `low_motion`. The motion range is taken as the maximum of the state and the action, so this case means that both sides agree that the arm is stationary (for example, the arm that does not move in a single-arm task); this is evidence of agreement, not missing evidence. Setting it to `keep` lets such episodes pass. The other `not_applicable` cases (invalid dims, trajectories that are too short, no valid correlation, and so on) are decided by `not_applicable_policy`.

When the `low_motion_policy` of a comparison is `null`, it first inherits the stage-level `low_motion_policy`; if the stage level is `null` as well, it inherits the `not_applicable_policy` of that comparison. When the `not_applicable_policy` of a comparison is `null`, it inherits the stage-level `not_applicable_policy`.

### Dataset paths

A local directory can be written as an absolute path (for example `/path/to/datasets/my_robot`) or a relative one. `~` and environment variables (`$VAR`) are not expanded. Relative paths have two bases: `root_uri` resolves against the current directory of the command (for example `datasets/my_robot`); fields that refer to other files resolve against the directory of the YAML they are written in, namely `dataset` and `config` in a run YAML, `statistics_uri` and `arm_bases_uri` in a filter YAML, and `dataset`, `worklist`, `output_uri` and `cache_dir` in a statistics YAML. For S3, use:

```yaml
root_uri: mys3:s3://your-bucket/prefix
```

`mys3` is the name of a section (configuration block) in the S3 credentials file. The section prefix can be omitted (write `s3://your-bucket/prefix` directly), in which case the `DEFAULT` section of the file is used.

The S3 credentials file is in INI format; its path is given by the environment variable `PETRELOSS_CONF` and defaults to `~/.petreloss.conf`. DFP reads credentials only from this file and does not use the AWS credential chain. The keys available in each section:

| Key | Required | Description |
| --- | --- | --- |
| `access_key`, `secret_key` | yes | If either one is missing, an error is raised before a connection is made |
| `host_base` or `endpoint` | no | S3 endpoint. When both are given, `host_base` takes precedence; when neither is given, the endpoint is resolved by botocore with its default rules (the default endpoint of AWS S3) |
| `verify_ssl` | no | Defaults to `true`, which verifies the server certificate; for what setting it to `false` means, see below |

Credentials cannot be written into YAML: field names that look like credentials are rejected in every configuration layer. An S3 URI cannot contain a query, fragment, whitespace or userinfo.

If the `host_base` (or `endpoint`) in a section is written without a scheme, the connection is made over `https://`. A plaintext gateway must be written explicitly as `http://host:port`, so that credentials and data are not silently downgraded to plaintext transfer.

TLS certificate verification is on by default. Set `verify_ssl = false` in the corresponding section only when the certificate chain of the HTTPS endpoint cannot be verified by the runtime environment and the connection target has already been confirmed to be trustworthy by other means:

```ini
[mys3]
verify_ssl = false
```

This setting affects only the section that contains it and does not downgrade HTTPS to plaintext; it does skip verification of the server certificate's identity, so it should not be used as a global setting or for endpoints on the public internet.

Which CA bundle is used when verification is on is decided by the runtime environment: `AWS_CA_BUNDLE`, `REQUESTS_CA_BUNDLE` or the `ca_bundle` of `~/.aws/config`, any one of them; only when none is configured does it fall back to the default certifi bundle. For an endpoint whose certificate is issued by an internal CA, configure one of these instead of switching to `verify_ssl = false`.

### Duplicate episodes

`duplicate_episode_policy` takes one of the following values:

| Value | Behavior |
| --- | --- |
| `error` | Aborts when a duplicate `episode_index` is found; the recommended default |
| `first` | Uses the first occurrence in the metadata |
| `last` | Uses the last occurrence |

## Rerun comparison

DFP computes no configuration ID. Whether a `run`/`aggregate` call counts as "the same result" is decided by comparing the resolved config written to `manifest.json`/`config.json` (after all layers are merged and the dotlist overrides are applied) with the dataset counts:

- the resolved config includes the dataset (`name`, `root_uri`, `review_video_key`, `duplicate_episode_policy`, `signals`), `partition.num_shards`, the group order and the final configuration of each stage, and `min_slice_frames`;
- of the dataset counts, only the two numbers `episodes` and `frames` are compared; `meta_files` is recorded only and takes no part in the comparison;
- `executor.kind`, the number of workers, `output_root` and `shard_index` are outside the comparison; they affect only how the run is executed.

A different schema version also counts as a different result. For the complete field list and the three outcomes skip/error/`--force`, see [Understanding the outputs](outputs.md#manifestjson).
