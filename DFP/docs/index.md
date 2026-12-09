---
hide:
  - navigation
  - toc
---
[English](index.md) | [简体中文](index.zh.md)

<div class="hero" markdown>
<div class="hero__copy" markdown>

<span class="hero__eyebrow">Deterministic data quality pipeline</span>

# Trust the data before training on it.

DFP is a filtering pipeline for **LeRobot V3** datasets. It ships with ten built-in filters covering trajectories, kinematics, extreme values, instructions and video quality, and it outputs auditable episode decisions, kept frame regions and evidence for human review. Numerical filtering is reproducible, and external VLM responses are reused through a cache.

<div class="hero__actions" markdown>
[Get started in 5 minutes :material-arrow-right:](getting-started.md){ .md-button .md-button--primary }
[Understand the filters](filters/index.md){ .md-button }
[End-to-end example](tutorial.md){ .md-button }
</div>

</div>
<div class="hero__image" markdown="span">

![DFP pipeline overview](assets/images/pipeline.svg)

</div>
</div>

## What DFP does

<div class="grid cards" markdown>

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } **Identify trajectory anomalies**

    ---

    Detect isolated sudden changes with robust statistics and keep the valid frame segments before and after the anomaly, instead of only being able to delete the whole episode.

-   :material-content-cut:{ .lg .middle } **Trim invalid motionless intervals**

    ---

    Estimate motion intensity from actual finite-value transitions and safely trim the waiting frames at the head and tail of each episode, then remove the long static pauses inside.

-   :material-swap-horizontal:{ .lg .middle } **Verify state/action alignment**

    ---

    Check correlation, the best lag and the motion-direction agreement rate together to catch lagging action recordings or semantic mismatches.

-   :material-fingerprint:{ .lg .middle } **Publish reproducible results**

    ---

    The resolved configuration and dataset counts are written to the result directory
    (`manifest.json` in direct-output mode, `config.json` + `_COMPLETE.json` in sharded mode).
    When the same command is run again, the configuration, dataset counts and schema version are
    compared first: if they match, the run is skipped; if they differ, an error is raised. Add
    `--force` to skip the comparison and overwrite unconditionally.

</div>

## Pipeline groups

The run YAML describes a run with `pipeline`: it is a list of groups, each group holds a number of stages, and each stage corresponds to one filter (one kind of check rule) and its configuration.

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

> Groups run in declaration order. Within a group, the stages independently evaluate the same input slices (a slice is a contiguous frame interval handed to a filter for evaluation), and the frame-level keep regions are intersected at the end of the group. Group and stage names must match `[A-Za-z0-9_-]+`; both are unique within a run, and stage names are also globally unique across groups. Filter parameter overrides are still written as `pipeline.<stage>.<parameter>`. Dotlists (`a.b=value` arguments at the end of the command line) can set the top-level `min_slice_frames`; rewriting the order or membership of groups through a dotlist is not supported. A slice shorter than `min_slice_frames` is not handed to a filter for evaluation; it is recorded as `skipped_short_slice` and treated as passing (frame-level filters keep the region as it is).

## What one run produces

DFP does not modify the original Parquet files. For each episode it outputs:

- a `kept`, `filtered` or `failed` status;
- `keep_segments` that have passed all the groups in turn;
- the metrics, thresholds, skip reasons and diagnostic events of each filter;
- the raw data file and the global row interval, for tracing back.

The final result directory is clean enough to be packaged and distributed as is, and it suits direct
consumption by training jobs, data-audit tools or downstream indexes.

`keep_segments` are half-open frame intervals independent of the training horizon. The training
repository computes sample start points from its own prediction horizon, observation history and
stride, and makes sure that every frame a sample needs lies inside the same kept segment.

## Choose a reading path

=== "First-time use"

    Start with [Installation and first run](getting-started.md), then use `dfp inspect` to check the signal layout of a real dataset; see [End-to-end example](tutorial.md) for the complete workflow.

=== "Tuning filters"

    First understand [how filters combine](filters/index.md), then look at the decision logic and parameter advice of the filter you are interested in.

=== "Adding a new rule"

    [Implementing a new filter](extending/new-filter.md) gives a minimal implementation, the configuration schema, and the registration and testing checklists.

=== "Deploying the docs"

    [Self-hosting](self-hosting.md) covers local preview, static builds, Docker/Nginx and reverse-proxy subpaths.

## Documentation map

The site contains the following pages. On your first use of DFP, finishing "Get started" along the reading path above is enough; consult the other pages as needed.

### Overview

| Page | Content | Audience |
| --- | --- | --- |
| [Home](index.md) | What DFP does, the pipeline grouping rules, what a run produces, and the documentation map on this page | All readers |

### Get started

| Page | Content | Audience |
| --- | --- | --- |
| [Installation and first run](getting-started.md) | Installation and the optional dependencies of each filter, downloading the sample dataset, checking the configuration with `dfp inspect`, producing results with `dfp run`, exit codes | Readers using DFP for the first time |
| [Configure a dataset](configuration.md) | Merge order of the three configuration layers, fields of the run YAML and the dataset YAML, local and S3 paths, the rerun comparison | Readers writing configuration for their own datasets |
| [Signal preprocessing](signals.md) | Dimension selection, scaling, orientation normalization (RPY / rotvec / quaternion), role inference and validity checks | Readers whose datasets have unusual feature names or orientation representations |
| [End-to-end example](tutorial.md) | The complete workflow from installation and preparing the dataset to running and inspecting the results | Readers who want to follow a complete example step by step |

### User guide

| Page | Content | Audience |
| --- | --- | --- |
| [Running, sharding and aggregation](running.md) | Running on a single machine, progress display, multiple shards and `dfp aggregate`, the k8s Indexed Job, completion markers and reruns | Readers running large datasets on several machines |
| [File queue and resume](file-queue.md) | `dfp run-files`: several devices sharing one dynamic file queue, and resumable intermediate results | Readers running several GPUs in parallel or resuming interrupted runs |
| [Understanding the outputs](outputs.md) | Fields and semantics of `episodes.jsonl`, `events.jsonl`, `summary.json` and `manifest.json` | Readers consuming the filtering results |
| [Worked examples](examples.md) | Per-episode decisions on a synthetic dataset, showing what each filter does | Readers who want an intuitive look at the output of each filter |
| [Global quantile statistics](statistics/quantile-statistics.md) | `dfp compute-quantiles`, and the q1/q99 statistics the Extreme Value Filter depends on | Readers using the Extreme Value Filter |
| [Episode features and similarity statistics](statistics/episode-similarity.md) | `dfp compute-similarity`: 256-dimensional episode features and global deduplication decisions | Readers using Episode Similarity |

### Filters

| Page | Content | Audience |
| --- | --- | --- |
| [How filters combine](filters/index.md) | Overview of the built-in filters, serial execution of groups, status priority, not applicable, and the order for tuning parameters | All readers |
| [Sudden Change](filters/sudden-change.md) | Detect isolated sudden changes in trajectories with robust statistics and keep the valid frame segments before and after each anomaly | Readers trimming sudden changes out of trajectories |
| [Motionless Trim](filters/motionless.md) | Estimate motion intensity from actual finite-value transitions, trim the motionless waiting at the head and tail of episodes and remove the long static spans inside | Readers trimming waiting frames from the head, the tail and the pauses in between |
| [Human Motion Trim](filters/human-motion.md) | Identify and trim the human-motion prefix at the start of an episode from the state of both hands alone | Readers whose episodes start with human-motion interference |
| [Trend Alignment](filters/trend-alignment.md) | Check the correlation, best lag and motion-direction agreement rate between state and action | Readers troubleshooting mismatches between action and state |
| [FK Consistency](filters/fk-consistency.md) | Run forward kinematics with a URDF or MJCF model and compare joint and end-effector poses | Readers with a robot model who want to verify kinematic consistency |
| [Extreme Value](filters/extreme-value.md) | Check each frame against the dataset-wide q1/q99 for out-of-range values | Readers screening out abnormal extreme values |
| [Instruction Consistency](filters/instruction-consistency.md) | Use a VLM to decide whether the first-frame image conflicts with the instruction | Readers with instruction annotations and access to a VLM service |
| [Video Quality](filters/video-quality.md) | Decode the video and detect black frames, missing frames and motionless candidates | Readers whose dataset includes video |
| [Video-State Consistency](filters/video-state-consistency.md) | Compare the overlap between the projected robot outline and the SAM3 mask | Readers whose dataset includes video and who have a robot model |
| [Episode Similarity](filters/episode-similarity.md) | Remove similar episodes according to the global deduplication decisions of `dfp compute-similarity` | Readers deduplicating data |

### Diagnostics

| Page | Content | Audience |
| --- | --- | --- |
| [FK diagnostic videos](diagnostics/fk-video.md) | `dfp diagnose-fk`: render diagnostic videos with FK overlaid on completed results, and the fields of the camera YAML | Readers troubleshooting FK Consistency decisions |

### Extending

| Page | Content | Audience |
| --- | --- | --- |
| [Implementing a new filter](extending/new-filter.md) | The schema of a new filter, validation, the `evaluate()` contract, and the registration and testing checklists | Developers adding a filter to DFP |
| [Development and tests](extending/development.md) | Development environment, test layout, output schema version constraints and documentation site maintenance | Readers contributing code to the repository |

### Reference

| Page | Content | Audience |
| --- | --- | --- |
| [CLI](reference/cli.md) | All `dfp` subcommands, their parameters and output conventions | All readers |
| [Configuration fields](reference/config.md) | Field reference for RunSchema, DatasetSchema and SignalSpecSchema, and the global safety constraints | Readers looking up field types, defaults and constraints |
| [Self-hosting](self-hosting.md) | Local preview, static builds, Docker + Nginx and reverse proxies | Readers hosting the documentation site themselves |

!!! info "Design boundaries"

    DFP only reads LeRobot V3 datasets and does not modify the original Parquet files. The three filters Video Quality, Instruction Consistency and Video-State Consistency need the dataset's video files and the optional `diagnostics` dependency (Video-State also needs `video-state`); the other filters only read `meta/` and `data/`.
