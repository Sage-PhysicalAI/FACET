[English](index.md) | [简体中文](index.zh.md)

# How filters combine

The ten built-in filters address problems at different levels. The "unit" is the granularity at
which a filter makes its decision: a frame-level filter outputs the frame regions to keep
(`keep_segments`), and an episode-level filter returns `pass` or `filter` for the whole episode.

| Filter | Unit | What it checks | Main output |
| --- | --- | --- | --- |
| [Sudden Change](sudden-change.md) | frame | Spikes, discontinuities and non-finite samples | Several keep segments + events |
| [Motionless Trim](motionless.md) | frame | Static waiting at the head and tail of an episode, then every long static span inside what is left | One keep segment per motion interval + events |
| [Human Motion Trim](human-motion.md) | frame | Suspected human-walking prefix identified from the states of the two hands alone | One conservatively trimmed keep segment + events |
| [Trend Alignment](trend-alignment.md) | episode | state/action direction and lag | Whole-episode pass/filter |
| [FK Consistency](fk-consistency.md) | episode | joint FK against the logged EE pose | Optional whole-episode pass/filter |
| [Extreme Value](extreme-value.md) | frame | Extreme values outside the global q1/q99 | Keep segments + out-of-range evidence |
| [Instruction Consistency](instruction-consistency.md) | episode | Obvious conflicts between the first-frame scene and the instruction | VLM verdict and reason, report-only by default |
| [Video Quality](video-quality.md) | frame | Black frames, missing frames and static candidates | Anomalous regions, report-only by default |
| [Video-State Consistency](video-state-consistency.md) | episode | Overlap between the URDF robot projection and the SAM3 mask | Multi-view IoU and bad-frame evidence, report-only by default |
| [Episode similarity filtering](episode-similarity.md) | episode | Match against the global deduplication decision | Whole-episode pass/filter; duplicate episodes are dropped |

--8<-- "docs/assets/images/filter-effects.svg"

## Serial groups, independent evaluation within a group

The `pipeline` of the run YAML is a list of groups; each group contains a number of stages, and each
stage declares one filter (`type` plus a filter YAML). Groups run in declaration order. On entering a
group, each current keep region is cut into one slice (a read-only fragment of the episode); all
stages in the same group receive the same slices and are evaluated independently of each other, and
the `keep_segments` of the frame-level stages are intersected with the input regions at the end of
the group, with the intersection serving as the input of the next group:

```text
raw episode → Group 1 (same slices, results intersected)
            → rebuild slices from the raw matrix of the keep regions
            → Group 2 (same rebuilt slices, results intersected)
```

The group order therefore changes behavior, while the written order of the stage mapping within one
group does not — the framework always executes the stages in sorted name order. Segments produced by
downstream stages and the frame indices of events are both mapped back to the original episode
coordinates.

## Naming and parameter overrides

- Group names and stage names may only use `A-Za-z0-9_-` and cannot be empty;
- Group names are unique within a pipeline; stage names are unique across the whole pipeline (no
  duplicates across groups either, because the stage records in the result and the `stage` field of
  events are both indexed by stage name);
- `pipeline` contains at least one group, and each group contains at least one stage.

Filter parameters can be set in four places, each later one overriding the earlier ones: the filter
YAML, `filter_overrides.<stage>` in the dataset YAML, the stage's `overrides` in the run YAML, and
the command-line dotlist `pipeline.<stage>.<parameter>`. The override form the dotlist supports is
rewriting filter parameters by stage name; rewriting the order or membership of groups through a
dotlist is not supported. For details, see [Configure a dataset](../configuration.md).

## Status priority

A group runs all of its stages and then merges them with the following priority:

1. Any stage is `failed` → the group and the episode are `failed`;
2. Otherwise, any episode stage is `filter` → the group and the episode are `filtered`;
3. Otherwise, intersect the current input regions with the `keep_segments` of all frame stages;
4. Empty intersection → `filtered`; non-empty → passed on to the next group.

Once a group is failed or filtered, no later group or stage is called, and `upstream_failed` or
`upstream_filtered` is recorded respectively.

`min_slice_frames` is a top-level parameter of the run YAML (default `1`, must be an integer
`>= 1`). Slices shorter than it do not invoke a filter and are recorded in the slice audit with
`status: "skipped_short_slice"` and `effective_status: "pass"`: for a frame-level filter the region
is kept in full; for an episode-level filter it is simply skipped and contributes no evidence.

A frame filter's `PASS` must carry at least one valid half-open interval; an episode filter's
`keep_segments` must be `null`. The framework validates the return value of third-party filters
strictly. When a filter raises an exception in `evaluate`, or its return value fails validation, the
stage is recorded as `failed` (which in turn makes the group and the episode `failed`): the exception
is written as `type: message` and goes into the `error` field of the slice and the stage and the
`error` / `errors` fields of the episode row, and events already produced for that slice are not
written to the result.

## What a filter must implement

Built-in filters and third-party filters follow the same contract; for the complete steps, see
[Implementing a new filter](../extending/new-filter.md):

- The class attribute `unit` declares the unit: `"frame"` or `"episode"`;
- `evaluate(episode)` returns a `StageResult(status, keep_segments, metrics, error, events)`; when
  evidence is insufficient, return `NOT_APPLICABLE` with `StageResult.na(reason, length)`;
- The module-level variable `FILTER_DEFINITION = FilterDefinition(...)` registers the filter class,
  the configuration schema and the optional hooks (`resolve_config`, `validate_config`,
  `validate_runtime`, `bind_dataset`) in `dfp/filters/registry.py`.

## Not applicable

A filter returns `NOT_APPLICABLE` (NA below) when it lacks evidence, for example because the episode
is too short, entirely static, has no valid dimension, or a correlation cannot be computed. For an NA
slice that does not carry its own event, the framework first appends an `evaluation_unavailable`
review event (covering the whole slice, with the `na_reason` written in `error_reason`), and then
converts it according to the stage's `not_applicable_policy`:

| policy | effective result |
| --- | --- |
| `keep` | `PASS`; the full region the filter originally covered is kept |
| `filter` | `FILTER` |

Under both policies the slice metrics gain an extra `na_resolved` entry that records the policy in
effect at the time (`keep` or `filter`).

Choose by risk: anomaly detection in data cleaning usually uses `keep` to avoid false removals;
temporal validation used as a quality gate usually uses `filter`, requiring positive evidence to
pass.

Exceptions: [Trend Alignment](trend-alignment.md) resolves NA by policy **inside** each
comparison, and its `evaluate` never returns a stage-level `NOT_APPLICABLE` to the framework, so the
slice `status` of that stage is never `not_applicable`;
[Episode similarity filtering](episode-similarity.md) and [Video Quality](video-quality.md)
likewise do not return stage-level `NOT_APPLICABLE` (the former raises an error outright when it
meets a slice it cannot evaluate, see that page); other filters go through the framework conversion
described above.

## Parameter tuning order

Iterate in the following order:

1. Verify the final signal dimensions, roles and validity with `dfp inspect --episode N`;
2. Run with loose thresholds first and inspect `events.jsonl` and the stage metrics;
3. Adjust the role/scale configuration of Sudden Change;
4. Adjust the activity contrast and trim buffers of Motionless;
5. Calibrate Trend Alignment against the robot's control frequency and control semantics;
6. Enable FK for datasets whose URDF/frame/TCP mapping has been verified;
7. After every change, compare `summary.json` and spot-check the raw trajectories of filtered
   episodes.

Do not optimize only the overall kept ratio. The goal of the filters is to make each specific reason
explainable and to make the same input always produce the same output.

For the complete configuration and execution steps, see [End-to-end example](../tutorial.md).
The VLM is an external service, and the first response to the same input is not necessarily
deterministic; the response cache avoids repeated calls for identical requests but does not
guarantee numerical reproducibility across model deployment versions.
