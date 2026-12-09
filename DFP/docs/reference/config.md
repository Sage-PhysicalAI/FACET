[English](config.md) | [简体中文](config.zh.md)

# Configuration field reference

This page is a quick reference to the top-level fields. For the detailed parameters and boundary behavior of a filter, see its own page.

## RunSchema

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `dataset` | string | yes | Path of the dataset YAML; relative paths are resolved against the directory of the run YAML, and absolute paths work as well |
| `output_root` | string | yes | Must be a non-blank string. It is only validated and copied into the `execution` snapshot of the resolved config (that snapshot is not written to disk): it is not used to decide the location of the result directory; the result directory and the check that "a local dataset and the output directory must not contain each other" apply only to the CLI `--output`/`--work`; it is not written to `manifest.json`, takes no part in the rerun comparison and does not appear in the output of `dfp inspect` |
| `partition.num_shards` | int ≥ 1 | yes | Number of deterministic work-item shards; `dfp run --output` requires it to be 1 |
| `executor.kind` | `serial\|pool` | yes | Default executor; can be overridden with `dfp run --executor` |
| `executor.workers` | int ≥ 1 | yes | Default number of workers; can be overridden with `dfp run --workers` |
| `pipeline` | list[group] | yes | List of groups executed in declaration order. Omitting `pipeline` or writing it as a dict raises `TypeError: pipeline must be list`; an empty list raises `ValueError: pipeline must contain at least one group`. It is required through semantic validation, not through the MISSING mechanism of the schema |
| `min_slice_frames` | int ≥ 1 | no | Slices shorter than this length are not passed to a filter and are audited as `skipped_short_slice`; frame-level filters keep the region as it is, and episode-level filters simply skip it without producing any evidence; default 1 |

Group declaration:

| Field | Type | Description |
| --- | --- | --- |
| `group` | string | Group name; must match `^[A-Za-z0-9_-]+$` and be unique within one run |
| `stages` | mapping | Non-empty mapping of stage name → declaration; stage names must match `^[A-Za-z0-9_-]+$` and be unique across all groups |

Stage declaration:

| Field | Type | Description |
| --- | --- | --- |
| `type` | string | Name of the registered filter class. A filter YAML may carry a `type` field, which must be identical to this value, otherwise an error is raised |
| `config` | string | Path of the filter YAML; relative paths are resolved against the directory of the run YAML, and absolute paths work as well |
| `overrides` | mapping | Filter overrides specific to this run; default `{}` |

```yaml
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

> Groups run in declaration order. The stages within one group independently evaluate the same input slices, and the frame-level keep regions are intersected at the end of the group. Group and stage names must match `[A-Za-z0-9_-]+`; both are unique within one run, and stage names are additionally unique across all groups. Dotlists (the `a.b=value` arguments at the end of the command line) are routed by prefix: the `dataset.` prefix goes to the dataset layer (for example `dataset.name=`, `dataset.root_uri=`), `pipeline.<stage>.<parameter>` goes to the filter layer of the corresponding stage, and every other key goes to the run layer and is validated against RunSchema — so besides `min_slice_frames`, `output_root=`, `partition.num_shards=`, `executor.kind=`, `executor.workers=` and even `dataset=` (pointing at a different dataset YAML) can all be overridden. `pipeline.<stage>.<parameter>` is the supported filter override form; rewriting the order or the membership of groups through a dotlist is not supported.

> `pipeline` must be a list; the dict-style form is rejected. The output schema version is `OUTPUT_SCHEMA_VERSION` in `dfp/io/results.py`; the group order, boundaries, names and `min_slice_frames` are all written into the resolved config and take part in the rerun comparison.

Training horizon, history and stride are not part of RunSchema. DFP only outputs `keep_segments`; the training repository derives sample start points from these regions. A field named `window` is not accepted in the run YAML; the strict schema rejects it.

## DatasetSchema

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | portable string | yes | Dataset name, used as a component of the output path; also written into the resolved config, where it takes part in the rerun comparison |
| `root_uri` | string | yes | Local directory or `[section:]s3://bucket/prefix`; for the syntax, see [Configure a dataset](../configuration.md#dataset-paths) |
| `duplicate_episode_policy` | `error\|first\|last` | no (default `error`) | Resolution policy for duplicate episodes |
| `signals` | mapping | yes | Named canonical signals. The schema layer allows it to be omitted (default `{}`), but configuration validation enforces that it is non-empty, so it is required in practice |
| `review_video_key` | string / null | no (default `null`) | Video feature key used to locate video segments for review, for example `observation.images.cam`; must be null or a non-blank string. When it is `null`, the single `video_keys` shared by all filter configurations is used first, then the single video feature of the dataset; when neither is unique, no video segments are located for review. Written into the resolved config; takes part in the rerun comparison |
| `filter_overrides` | mapping | no (default `{}`) | Stage parameter overrides specific to the dataset; the keys must be a subset of the stage names declared in the pipeline, and an unknown key is an immediate error |

## SignalSpecSchema

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `source_key` | string | required | LeRobot feature / Parquet column name; must not be empty |
| `include_dims` | list[int] / null | null | Selects and reorders the raw dims; duplicates are not allowed, and elements must be non-negative ints (bool is not accepted) |
| `scale` | list[float] / null | null | Per-dim multiplication; elements may be written as ints (bool is not accepted) and must be finite |
| `dim_names` | list[string] / null | null | Overrides the names after selection |
| `roles` | list[string] / null | null | Overrides role inference; only the length and the type are checked, not the values |
| `orientation` | list[object] | `[]` | List of orientation groups |

Orientation group:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `dims` | contiguous list[int] | `[]` | Contiguous ascending range in the coordinate frame after selection; its length must equal the input width of `representation` (3 for rpy/rotvec, 4 for quaternion). The default is an empty list, but an empty list is rejected when the signal layout is loaded, so the field is required in practice |
| `representation` | `rpy\|rotvec\|quaternion` | required | |
| `unit` | `rad\|deg` | `rad` | |
| `quat_order` | `xyzw\|wxyz` | `xyzw` | |
| `output_name` | string / null | null | When null, the output name falls back in this order: the longest common dotted prefix of the dim names in the group → `orient{k}` (k is the index of the group in ascending order of `dims[0]`) |

## Filter schema

- [Sudden Change parameters](../filters/sudden-change.md#sudden-change-config)
- [Motionless Trim parameters](../filters/motionless.md#motionless-config)
- [Trend Alignment stage and comparison parameters](../filters/trend-alignment.md#trend-stage-config)
- [FK Consistency parameters](../filters/fk-consistency.md)
- [Extreme Value](../filters/extreme-value.md)
- [Human Motion Trim](../filters/human-motion.md)
- [Instruction Consistency](../filters/instruction-consistency.md)
- [Video Quality](../filters/video-quality.md)
- [Video-State Consistency](../filters/video-state-consistency.md)
- [Episode Similarity](../filters/episode-similarity.md)

Camera YAML (`configs/cameras/`) is a separate configuration type used only by `dfp diagnose-fk`; it is not part of the run/dataset configuration. For the field descriptions, see [FK diagnostic videos](../diagnostics/fk-video.md).

## Global safety constraints

- `${...}` interpolation is forbidden in all YAML and dotlist layers;
- A field whose name contains `access_key`, `api_key`, `secret`, `token`, `password`, `authorization` or `credential` is rejected at any depth. The match is case-insensitive and is a substring match, so names such as `max_tokens` are rejected as well;
- The allowed characters in names follow three sets of rules: group and stage names must match `^[A-Za-z0-9_-]+$`; the dataset `name` must match `^[A-Za-z0-9_.=-]+$`; signal, dimension and comparison names must match `^[A-Za-z0-9_.-]+$`. Dataset and signal names must also not be `.` or `..`. The dimension-name check applies to the final dim names after the orientation groups have been replaced, and runs when the signal layout is loaded;
- bool is not accepted as int; numeric thresholds must lie within the finite range of each filter;
- The local output and input directories must be independent of each other.
