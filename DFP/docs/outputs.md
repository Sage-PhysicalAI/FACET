[English](outputs.md) | [简体中文](outputs.zh.md)

# Understanding the outputs

`OUT/<dataset>/` is the final artifact of a run: one directory per dataset, four files, no hierarchy
of hash directories, and the whole `OUT` can be packaged and handed to downstream consumers as is.
`dfp run --output`, `dfp run-files --output` and `dfp aggregate --output` all write this same kind of
directory. `WORK/` is the work directory. It holds intermediate artifacts and is not distributed:
`dfp run --work` holds the shard results, and `dfp run-files --work` holds the checkpoints of the
file queue; the two have different layouts:

```text
OUT/                                       ← the whole directory = one version, ready to distribute as is
└── <dataset relative path>/
    ├── episodes.jsonl
    ├── events.jsonl
    ├── summary.json
    └── manifest.json

WORK/                                      ← dfp run --work: exists only with multi-machine sharding; not distributed
└── <dataset relative path>/
    └── shards/shard_0000/
        ├── episodes.jsonl
        ├── events.jsonl
        ├── config.json
        ├── _COMPLETE.json
        └── .publish.lock                  ← publish lock, kept after publishing finishes

WORK/                                      ← dfp run-files --work: checkpoints of the file queue; not distributed
└── <dataset>/
    ├── job.json                           ← job identity and config snapshot
    ├── .coordinator.lock                  ← coordinator lock, ensures a single coordinator process per job
    └── files/
        ├── <task_id>.json                 ← one checkpoint per data file
        └── <task_id>.lock
```

`<task_id>` is a digest of the data file path and its episode metadata. The file queue processes one
dataset at a time, so directly under its `WORK/` is the dataset name.

`<dataset relative path>` is the dataset name itself when you run directly on a single machine; when
the dataset is processed through `dfp collection`, it is the relative path of the dataset within the
source collection (following the mirror mapping used in the discovery stage).

The four files are written to a temporary file first and then replaced atomically. File permissions
are `0600` (readable and writable only by the creator); adjust them yourself when other users need to
read the files. The two JSONL files hold one object per line, with keys in lexicographic order and no
spaces; `summary.json` and `manifest.json` are indented with 4 spaces, with keys sorted the same way.
The JSON examples on this page omit some fields for readability and write the keys in a different
order than the files do, so they cannot be compared byte for byte.

`dfp diagnose-fk` is an out-of-band diagnostic tool for use after a run. It writes to its own
`--output` directory, is fully decoupled from `OUT/` and `WORK/`, and writes to neither of them. For
field descriptions, see [FK diagnostic videos](diagnostics/fk-video.md#manifestjson). Also
independent of `OUT/` and `WORK/` is the worklist JSON written by `dfp collection discover`:
`discover` takes its path from `--output` (if the file already exists, add `--force` to overwrite it),
and the subsequent `dfp collection process` reads it with `--worklist`. For the fields and validation
rules of the worklist, see [Running, sharding and aggregation](running.md).

## Episode row

`episodes.jsonl` holds one episode per line:

```json
{
  "episode_index": 1,
  "status": "kept",
  "keep_segments": [[0, 40], [41, 80]],
  "source": {
    "data_path": "data/chunk-000/file-000.parquet",
    "dataset_from_index": 80,
    "dataset_to_index": 160,
    "frame_count": 80
  },
  "video_segments": [
    {
      "uri": "s3://your-bucket/prefix/videos/observation.images.top/chunk-000/file-000.mp4",
      "frame_range": [0, 80],
      "time_range": [2.666666667, 5.333333333]
    }
  ],
  "preprocess": {"signals": {}},
  "groups": [
    {"group": "quality", "status": "completed", "segments_after": [[0, 40], [41, 80]]}
  ],
  "stages": {
    "sudden_change": {
      "status": "pass",
      "slices": [
        {
          "segment": [0, 80],
          "status": "pass",
          "effective_status": "pass",
          "metrics": {}
        }
      ]
    }
  }
}
```

The frame ranges `keep_segments`, slices and `video_segments.frame_range` are all half-open intervals
`[start, end)`; the inclusive-end semantics of event video time ranges are described below.

| Field | Meaning |
| --- | --- |
| `episode_index` | the episode's index within the dataset, unique within the same artifact |
| `status` | `kept`, `filtered` or `failed` |
| `keep_segments` | the final frame ranges after passing through all groups in order |
| `source` | the source Parquet file and the global row boundaries |
| `video_segments` | locations in the source videos; each element has `uri`, `frame_range` and `time_range`, see "Episode video mapping". An empty list `[]` when no review camera is available or the video metadata is insufficient to locate the frames |
| `video_error` | a string that exists only when resolving `video_segments` failed, explaining why (for example no review camera configured, or `to_timestamp` missing). It does not change the Filter decision |
| `preprocess` | signal diagnostics such as orientation continuity and role conflicts; an empty object `{}` in failed rows that failed at the reader level |
| `groups` | the status of each declared group and a snapshot of the segments after it completes |
| `stages` | the aggregated top-level status of each Filter (`pass`/`filter`/`failed`/`skipped`) and the per-slice audit; `effective_status` appears only inside each slice |
| `error` / `errors` | redacted error information that exists only in failed rows. Elements of the `errors` array have two shapes: a stage failure is `{"group", "stage", "segment", "error"}`, a reader-level or episode-level failure is `{"scope", "error"}` |
| `nonfinite_fields` | exists only when NaN/Inf occurred in the row. These values are set to `null` before writing to disk, and the paths of the fields that were nulled (for example `stages.quality.slices[0].metrics.score`) are recorded here in lexicographic order |

`keep_segments` is DFP's final contract for frame ranges. DFP does not store training sample start
points, nor does it take a prediction horizon, observation history or sampling stride. For each
half-open interval `[start, end)`, the training repository must compute the valid sample start points
from its own model hyperparameters and make sure that every frame a sample needs falls within the same
kept segment.

### Group and slice audit

```json
{
  "groups": [
    {"group": "trim", "status": "completed", "segments_after": [[10, 50]]},
    {"group": "quality", "status": "filtered", "segments_after": []}
  ],
  "stages": {
    "motionless": {
      "status": "pass",
      "slices": [
        {
          "segment": [0, 80],
          "status": "pass",
          "effective_status": "pass",
          "metrics": {"preprocessing": {"interpolation": "none"}}
        }
      ]
    },
    "late_stage": {"status": "skipped", "reason": "upstream_filtered"}
  }
}
```

- `segment`, the event `frame_index` and the final `keep_segments` all use the coordinates of the
  original episode.
- A slice's `status` is the Filter's raw decision, with five possible values: `pass`, `filter`,
  `not_applicable`, `failed` and `skipped_short_slice`; `effective_status` is the result after the
  not-applicable policy is applied and is only ever `pass`/`filter`/`failed`. A slice resolved by the
  policy additionally gets `na_resolved` in `metrics`, which records the policy that was in effect
  (`keep` or `filter`).
- `skipped_short_slice` means the slice is shorter than `min_slice_frames` and the Filter was not
  called; it resolves to pass: frame-level Filters keep the interval as is; episode-level Filters
  simply skip it and contribute no evidence. Such a slice row has no `metrics` key.
- A failed group has `segments_after` set to `null`; a group that successfully reached a filter
  decision has `segments_after` set to `[]`; a skipped group is also `null`, with a `reason`.
- A skipped stage record has only the two keys `status` and `reason`, with no `slices`. Downstream
  groups and stages are skipped for only two reasons: `upstream_failed` and `upstream_filtered`.
- When a Filter raises an exception, the corresponding slice row carries a redacted `error` string,
  and the stage row's `error` is the slice errors joined with `; `.

The top-level `preprocess` always describes the canonical construction of the parent episode (except
in failed rows that failed at the reader level, where it is `{}`); a Filter's local interpolation
audit is in the `metrics.preprocessing` of the corresponding slice and never overwrites the former.

## Event row

`events.jsonl` stores high-granularity diagnostics. Filters use events to record the basis of their
decisions: the frames that hit, the intervals that were trimmed, or "insufficient evidence to
decide". Events from all stages go into the same file, distinguished by `stage`. Here are the prefix
fields of one event:

```json
{
  "episode_index": 1,
  "frame_index": 40,
  "stage": "sudden_change",
  "signal": "state",
  "dim": 0,
  "event_type": "sudden_change_flag",
  "seq": 0
}
```

Events are in the total order of `(episode_index, frame_index, stage, signal, dim, event_type, seq)`.
When several events share the same prefix content, `seq` is assigned after sorting by the canonical
body. The example above shows only the sort prefix: events written by built-in Filters also carry
`length` and a set of review fields (`error_reason`, `video_key`, `video_time_range`), and some
stages add their own fields; see "Human review events and evidence" below.

Event rows are cleaned of non-finite values the same way as episode rows: NaN/Inf in the payload are
set to `null` before writing to disk, and the paths of the nulled fields are recorded in that row's
`nonfinite_fields` (present only when NaN/Inf occurred).

## Summary

```json
{
  "total": 9,
  "kept": 6,
  "filtered": 3,
  "failed": 0,
  "kept_frames": 450,
  "per_stage": {
    "trend_alignment": {"pass": 6, "filter": 3}
  },
  "partition": {"num_shards": 4, "completed_shards": 4, "complete": true}
}
```

`kept_frames` is the sum of the lengths of all `keep_segments`, not the number of trainable samples.
`per_stage` counts the occurrences of each stage's **top-level** status; besides `pass`/`filter`, the
bucket keys can also be `failed` and `skipped`. The example above simply happens to have no failed or
skipped stages. When `partition.complete` is `false`, the result is a partial result of an
`--allow-incomplete` aggregation; see the next section.

## manifest.json

`manifest.json` is the completion marker of `OUT/<dataset>/`: its presence means that the run or
aggregation ended successfully, and it is also the basis for deciding how a rerun is handled.

```json
{
  "schema_version": 8,
  "dataset": {
    "name": "my_dataset",
    "root_uri": "/path/to/datasets/my_dataset",
    "episodes": 128,
    "frames": 45210,
    "meta_files": 6
  },
  "config": {"dataset": "...", "partition": "...", "groups": "...", "min_slice_frames": 1},
  "partition": {"num_shards": 1, "completed_shards": 1, "complete": true},
  "created_at": "2026-08-11T14:30:52Z"
}
```

| Field | Meaning |
| --- | --- |
| `schema_version` | the row schema version of `episodes.jsonl`/`events.jsonl`; on a rerun or aggregation it is compared with the `OUTPUT_SCHEMA_VERSION` of the current dfp version, and a mismatch counts as stale |
| `dataset.name` | the dataset name. When processed through `dfp collection`, it is the leaf directory name of the dataset, which is **not** the relative path under `OUT/` |
| `dataset.root_uri` | the **redacted copy** of the dataset root URI (credential-shaped content is replaced with `<redacted>`), byte-identical to `config.dataset.root_uri` |
| `dataset.episodes` / `dataset.frames` | a human-readable fingerprint of the dataset state, used on a rerun to decide whether the dataset has changed |
| `dataset.meta_files` | the number of files under `meta/`, kept for the audit record only; it is **not** part of the rerun comparison (see below) |
| `config` | the complete resolved config (a redacted snapshot); the rerun decisions of `run` / `aggregate` are both based on a field-by-field plaintext comparison against it. The config written by `dfp run-files` additionally contains four keys: `partition.strategy` (always `"file_queue"`), `implementation_sha256` (digest of the installed `dfp` source code), `resources_sha256` (content digests of the local models, camera calibrations and mesh files referenced by Filters) and `input_snapshot_sha256` (digest of the input object snapshot) |
| `partition.complete` | whether all shards are covered; `false` appears only in the results of an `--allow-incomplete` aggregation |
| `partition.completed_shards` | the rerun decision of `dfp aggregate` also compares it (see the next section); in the direct-output mode of `dfp run` the value written always equals `num_shards`, and the rerun decision in direct-output mode does not compare this field |
| `execution` | written only by `dfp run-files`: `{"strategy": "file_queue", "files": <number of data files>, "devices": [...], "identity": "<job identity digest>"}`. The manifest of `run` / `aggregate` does not have this key |
| `created_at` | the write time (UTC, `YYYY-MM-DDTHH:MM:SSZ`), for reference only; it takes part in no comparison |

`dataset.meta_files` is deliberately excluded from the comparison: one extra unrelated file under
`meta/` should not force a rerun.

## _COMPLETE.json

`WORK/<dataset>/shards/shard_NNNN/_COMPLETE.json` is the completion marker of a shard. It plays the
role of the shard-side `manifest.json`:

| Field | Meaning |
| --- | --- |
| `shard_index` / `num_shards` | the index of this shard and the total number of shards. `aggregate` checks that each index matches its directory name `shard_NNNN` and is not duplicated, and uses `num_shards` to find missing shards |
| `episode_count` | the number of lines in this shard's `episodes.jsonl`. While merging, `aggregate` checks shard by shard that the actual line count matches it and fails immediately on a mismatch |
| `dataset` | the dataset counts (`episodes`/`frames`/`meta_files`). `aggregate` only requires `episodes` and `frames` to agree across shards and does not compare `meta_files`; the `dataset` in the final `manifest.json` is taken from the completed shard with the smallest index |
| `output_schema_version` | the row schema version, **the same value as `schema_version` in `manifest.json` under a different key name**; it must equal the `OUTPUT_SCHEMA_VERSION` of the current dfp and be identical across shards |
| `created_at` | the write time, for reference only |

The shard directory also contains a `.publish.lock`: it only serializes concurrent publishing, is
**not deleted** after publishing finishes, takes no part in aggregation and does not count as a
result file. Scripts that validate or clean up on the assumption that "the directory holds exactly
four files" must exclude it.

## Overwrite, skip and --force

The table below applies to `dfp run` and `dfp aggregate`; the rules for `dfp run-files` are
different, see the end of this section. "What happens when the same command runs again" is decided
by the config and the dataset counts in `manifest.json` (`_COMPLETE.json` for shards), with no hashes
involved:

| Situation | Behavior | Exit code |
| --- | --- | --- |
| The target directory does not exist | Writes normally; on success stdout prints `run complete: <path>` (`aggregate complete: <path>` for `aggregate`) | 0 |
| The target directory exists but has no readable marker file (the previous run was interrupted, or the marker file is not a valid JSON object) | Overwrites | 0 |
| The target directory exists and the marker file is complete, and the config, dataset counts and schema version all match | Skips: prints `results already up to date, skipping: <path>`, then prints the completion line as usual | 0 |
| The target directory exists and the marker file is complete, but the config, the dataset counts or the schema version differ | Prints `error: ...` to stderr, naming the field that differs, and suggests using a different target path or adding `--force` | 1 |

The third row makes running the same `dfp run` / `dfp aggregate` command again naturally idempotent;
the fourth row protects distributed artifacts from being silently overwritten, and the error message
names the field that differs. Mismatches in the dataset counts, in `completed_shards` (see below) and
in the schema version are all rendered as the old and new values of the field in question; only when
the config itself actually differs does it fall back to a field-by-field config diff.

`dfp aggregate` compares one more item when it decides to skip: `partition.completed_shards` in the
existing `manifest.json` must equal the number of completed shards seen by this aggregation. A 60/64
partial result produced with `--allow-incomplete` is not treated as "already up to date" and skipped
when `completed_shards` goes from 60 to 64, even if the config and the dataset counts are unchanged.
An incomplete result must not be mistaken for a complete one, even if that costs one extra `--force`
on the rerun (or simply running the aggregation once more without `--allow-incomplete` after the
missing shards are filled in).

`--force` means **skip the decision for the target result directory and overwrite**; this holds for
all four cases above, including the third-row scenario of "the config has not changed but you simply
want to recompute". It is at once the switch for getting past the mismatch protection and for
skipping the idempotent short circuit. It only acts on the target directory, however: before
`dfp aggregate` looks at the target directory, it runs a **shard consistency check**. A shard whose
`output_schema_version` differs from the `OUTPUT_SCHEMA_VERSION` of the current dfp, config / dataset
counts / `num_shards` / schema version differing between shards, or missing shards (when
`--allow-incomplete` is not given) are all checked before `--force` takes effect; `--force` does not
get past them, and the only way out is to rerun the affected shards.

`WORK/<dataset>/shards/shard_NNNN/` uses the same criteria: a completed shard (one with
`_COMPLETE.json`) whose config, dataset counts and schema version all match is skipped; a mismatch is
an error, most often because the same work directory was reused by two different jobs or still holds
shards written by another dfp version; a shard without a completion marker runs normally and is
overwritten. A shard that has `_COMPLETE.json` but whose `config.json` is missing or is not valid
JSON is also an error (with the message `has a completion marker but no config to compare against`),
and adding `--force` overwrites it. When a preempted k8s Pod restarts and runs the same command
again, completed shards are skipped automatically.

### Paths must not overlap

The three directories must not contain one another; an overlap is an error before anything is
written:

- `--output`/`--work` and the dataset root (when it is a local path);
- the `--output` and `--work` of `dfp aggregate`: `--work W --output W` writes the four result files
  to `W/<dataset>/`, which is the very directory that already holds `shards/`. The result directory
  then becomes a directory that also holds `shards/`, instead of the copy with exactly four files
  that can be shipped as is; and the next aggregation, reading that `manifest.json`, decides it is
  "already up to date" and skips, so the mixing is never detected. Sibling layouts such as
  `--work W --output W/final` are not affected and remain allowed;
- `dfp run --work` and a published result directory: a `manifest.json` under `WORK/<dataset>/` is
  taken as a sign that the path points at a result directory, and DFP refuses to seed a `shards/`
  inside it.

`dfp run-files` also checks that `--work`, `--output` and the dataset root (when it is a local path)
do not contain one another, and that `--work` and `--output` do not contain each other. In addition,
it requires that `WORK/<dataset>/` contains neither `shards/` nor `manifest.json`; that is, the file
queue cannot use a shard work directory or a published result directory, and doing so is an error.

!!! note "Re-aggregation does not verify artifact bytes"

    A matching `manifest.json` only guarantees that the config and the dataset counts match;
    `aggregate` does not read or verify the content of the **published `OUT/<dataset>/` artifact
    files** (`episodes.jsonl` and so on) again. The shard side is different: while merging, it reads
    each shard's `episodes.jsonl` and checks that the number of lines equals `episode_count` in
    `_COMPLETE.json`. The integrity of published artifacts relies on file system permissions, not on
    a self-check by the pipeline. An artifact that was tampered with or truncated from outside is
    judged "already up to date" and skipped as long as `manifest.json` is still intact, and the
    tampering goes undetected.

### Rerun rules for `dfp run-files`

The result directory written by `dfp run-files` is the same as in the table above, but its rerun
rules are different:

- **Never skips.** When the target directory already has a `manifest.json`, it only compares the
  config snapshot and the dataset counts: if they match it publishes again (`created_at` is updated
  accordingly); if they differ it fails with `output differs; use a new output directory or --force`,
  and adding `--force` overwrites. It does not compare `schema_version` or `completed_shards`.
- **Checkpoint identity.** `WORK/<dataset>/job.json` records the job `identity`, a digest of the
  following: the resolved config, the object snapshots of `meta/` and `data/` (plus `videos/` when a
  video stage is included), the output schema version, the installed `dfp` source code, and the
  content of the local models, camera calibrations and mesh files referenced by Filters. When the
  identity changes within the same work directory, it fails with
  `checkpoint input/config/implementation changed; use a new work directory`; `--force` does not get
  past this check.
- **File-level reuse.** The checkpoint of each data file is reused directly when it passes
  validation and contains no `failed` episode; everything else is recomputed.
  `file queue: total=N reused=R pending=P workers=W` on stdout gives the counts, after which each
  file prints one `file start: ...` line and one `file progress: ...` line.
- **Failed episodes.** When `failed` episodes remain after all files are processed, the results are
  published as usual for diagnosis, and the command then ends with exit code 1 and the error
  `<N> failed episodes; results published for diagnosis, rerun to retry failed files`.

For the execution model, checkpoint contents and resume details, see
[File queue execution](file-queue.md).

## Consumption recommendations

1. Read `episodes.jsonl` and select only `status == "kept"`;
2. Locate the source data from `source.data_path`;
3. Pass `keep_segments` to the sampler of the training repository;
4. Have the sampler compute the start points from the current prediction horizon/history/stride;
5. Archive the `manifest.json` you used together with the training artifacts.

## Human review events and evidence

Every event consists of three parts: the prefix fields used for sorting (see the Event row section),
`length`, and a set of evidence fields for human review. The framework adds or fills in the evidence
fields uniformly after a Filter returns its result; they do not change the filtering thresholds, the
keep regions or the decision policy of any stage.

| Field | Type | Meaning |
| --- | --- | --- |
| `length` | int | the number of data frames the event covers, counted from `frame_index`: 1 for a single-frame event, and equal to the slice length for an event that covers a whole slice. Events of built-in Filters all carry this field; when a custom Filter omits it, it is treated as 1 |
| `error_reason` | string | the decision basis for humans to read (the filters currently write this note in Chinese), containing the actual metrics, thresholds and policies, or the reason the evidence was insufficient; do not parse this string for statistics. When a Filter does not provide one, the framework fills in `<stage>: <event_type>` |
| `video_key` | string / null | the review camera: the `review_video_key` from the dataset configuration, or a camera specified by the Filter itself. `null` when no review camera is available |
| `video_time_range` | `[number, number]` / null | the timestamps of the first and last data frame involved, in the source video, in seconds, both ends inclusive; for a single frame the two values are the same. `null` when the frames cannot be located, in which case `error_reason` ends with "video localization unavailable" and the reason |

The source video address is not in the event; it is in `video_segments[].uri` in `episodes.jsonl`
(see "Episode video mapping"). The framework computes `video_uri` for each event in memory and
removes it before writing to disk: the events of the same episode share the same video file, so the
address only needs to be stored once in the episode row. DFP does not generate temporary signed links.

The semantics of the prefix fields: `stage` classifies the Filter, `event_type` distinguishes the
type of reason, `episode_index` identifies the episode, and `frame_index` starts from 0. `dim=-1`
means not applicable. The frame index belongs to the original episode; it is not the frame number
within a trimmed segment or within a shared video.

Example (keys in the lexicographic order used in the file; the values only illustrate the format):

```json
{"dim":0,"episode_index":0,"error_reason":"ee_position[0]；alpha=0.1，q1=-1，q99=1，允许范围=[-1.2, 1.2]；起始帧65的值=2.4；最大超限帧80，值=3.1，超限幅度=1.9","event_type":"extreme_value_interval","frame_index":65,"length":16,"seq":0,"signal":"ee_position","stage":"extreme_value","video_key":"observation.images.top","video_time_range":[12.166666667,12.666666667]}
```

Some stages attach their own fields to events:

| Field | Present on | Meaning |
| --- | --- | --- |
| `sample_status` | `VideoStateConsistencyFilter` | the status of the sampled frame that was checked: `unavailable` (missing video frame, invalid joint state or insufficient rendered area) or `anomaly` (the rendered robot arm outline does not match the segmentation result) |
| `representative_root` / `representative_episode_index` | `EpisodeSimilarityFilter` | the dataset root URI and index of the episode kept as the representative when this episode is removed for trajectory similarity |
| `distance` / `distance_threshold` | `EpisodeSimilarityFilter` | the normalized feature distance and the decision threshold |
| `statistics_sha256` | `EpisodeSimilarityFilter` | the digest of the similarity statistics artifact |

### Evidence from each filter

All ten built-in Filters write events. The table below lists the event types and the evidence of
each Filter:

| Filter | `event_type` | Evidence |
| --- | --- | --- |
| `ExtremeValueFilter` | `extreme_value_interval` | one per out-of-bounds interval: alpha, q1/q99, the lower and upper bounds, the value at the start of the interval, the largest out-of-bounds value with its frame index, and the number of non-finite values; for invalid dimensions it states explicitly that the policy was applied |
| `SuddenChangeFilter` | `sudden_change_flag` | one per hit frame and dimension: the frame's residual, acceleration and jerk with their respective thresholds, and the combined decision relation; states that the metrics come from the preprocessed signal |
| `VideoQualityFilter` | `black`, `missing_or_undecodable`, `static_candidate` | per camera: black frames, missing or undecodable intervals, and static candidate intervals, with the brightness and difference thresholds, the duration, the protection policy and `report_only` |
| `InstructionConsistencyFilter` | `instruction_scene_misaligned`, `instruction_scene_uncertain` | the original instruction, the model's conclusion and reasoning, and the views involved; it only checks whether the first-frame scene contradicts the instruction. Events with the conclusion `uncertain` can be reviewed as well; a failed request is recorded as an execution failure and produces no quality event |
| `TrendAlignmentFilter` | `trend_alignment_review`, `trend_evaluation_unavailable` | per comparison and per dimension: DA, threshold, lag, correlation and the policy result; the range stands for the segment that took part in the statistics, not for a per-frame anomaly |
| `FKConsistencyFilter` | `fk_consistency_review`, `fk_evaluation_unavailable` | per robot arm: the statistics, the position and rotation errors with their thresholds, and the numbers of valid and invalid samples; the range stands for the segment that took part in the statistics |
| `MotionlessTrimFilter` | `motionless_trim_head`, `motionless_trim_tail`, `motionless_episode_filter`, `motionless_full_static_span` | the head and tail segments that were actually trimmed; the motionless and length policies and parameters that caused the whole episode to be filtered; or, in the `full_episode` scope (the default), each static span removed inside the episode |
| `HumanMotionTrimFilter` | `human_motion_trim_head` | the end of the common motion found from the positions and rotations of both hands, and the number of head frames trimmed, in frames and in seconds |
| `VideoStateConsistencyFilter` | `missing_video_frame`, `invalid_joint_state`, `insufficient_rendered_area`, `low_video_state_overlap` | the sampled frames checked, the IoU and the threshold; only sampled frames are evaluated, and frames that were not sampled are outside the conclusion |
| `EpisodeSimilarityFilter` | `episode_similarity_duplicate` | the whole episode is removed because its state trajectory is similar to another: the root URI and episode index of the representative that is kept, and the normalized feature distance and threshold |

`evaluation_unavailable` events are generated by the framework: when any Filter returns
`not_applicable` for a slice without attaching an event, the framework adds one that covers the whole
slice, with `error_reason` set to a Chinese note meaning "Cannot complete a valid decision: `<na_reason>`; not a confirmed
quality anomaly.". `trend_evaluation_unavailable` and `fk_evaluation_unavailable` indicate
insufficient evidence. Static candidates, `report_only` decisions and trend warnings (`warn`, which
only writes to the log and to metrics, not to events) can all appear in episodes that are kept in the
end. Human review events are not equivalent to the final decision to discard.

### View selection and localization

Video quality events use the camera that hit; instruction events use the first camera in the
configuration, with all the views involved listed in the reason; all other events use the review
camera from the dataset configuration:

```yaml
review_video_key: observation.images.top
```

When it is not configured, a camera is picked automatically only when the run configuration has
exactly one video view, or the dataset declares only one video view. When several views make the
choice ambiguous, `video_key` is `null` and the reason is stated; DFP does not guess a camera.

Localization reuses the LeRobot video metadata: the video file path, the episode's `from_timestamp`
and the `timestamp` of the data rows (falling back to the data fps when it is missing), without
downloading or additionally decoding the video. An interval carries only its first and last times,
not a complete per-frame schedule; exact per-frame localization inside an interval requires reading
the timestamps of the source data, and you cannot assume that the video frame rate equals the data
fps. An extreme value interval carries the values at the start frame and at the most severe frame,
and does not expand the value of every frame, which keeps the events from bloating.

### Video index columns

Video localization for both events and episodes relies on the video index in
`meta/episodes/*.parquet`. The reader looks up the following column names; each dataset needs only
one of the groups:

| Column name form | Example |
| --- | --- |
| `videos/<video_key>/<column>` | `videos/observation.images.top/from_timestamp` |
| `video/<column>` | `video/from_timestamp` |
| `<column>` without a prefix | `from_timestamp` |

`<column>` is one of `chunk_index`, `file_index`, `from_timestamp` and `to_timestamp`. When
`chunk_index` or `file_index` is missing, it is inferred from `chunks_size`; when `from_timestamp` is
missing, 0 is used; when `to_timestamp` is missing, the complete time bounds of the episode cannot
be given, so `video_segments` is an empty list with a `video_error` (for example
`ValueError: missing exclusive video to_timestamp`). Filters that depend on video content still
locate frames by the timestamps of the data rows and are not affected.

## Episode video mapping

Every episode row carries `video_segments`, whose elements are `uri`, `frame_range` and `time_range`:

| Field | Type | Meaning |
| --- | --- | --- |
| `uri` | string | the source video address, that is, the dataset root URI joined with the video's relative path. For a local dataset it is a file path; an S3 dataset keeps the form `s3://your-bucket/prefix/videos/...`, or `mys3:s3://your-bucket/prefix/videos/...` with a section. Credential-shaped content has been redacted |
| `frame_range` | `[int, int]` | `[0, episode length]`, relative to the original episode, closed on the left and open on the right |
| `time_range` | `[number, number]` | the start and end time, in seconds, of the frame range above in the source video, relative to the source video, closed on the left and open on the right: the start is the timestamp of the episode's first row, and the end is `to_timestamp` from the video index |

The current LeRobot scalar video index gives one segment per episode and allows several episodes to
share the same video file. The address is only for localization and is not guaranteed to play
directly in a browser; for private object storage you need to provide authentication or a media
service yourself.

The media mapping uses the real row timestamps and `to_timestamp` from the video metadata; when the
end time is missing, or the bounds do not cover all frames, `video_segments` is an empty list with a
`video_error`, which does not affect the Filter decision. Episodes that failed to read (`failed`)
keep an empty list with no `video_error`. The review view follows `dataset.review_video_key`. The
`video_time_range` of an event is the time of the event's first and last frames, including the last
frame.

The list format reserves the ability to consume multiple files; the current reader does not infer
cross-file relationships: if the same episode appears twice in the video index, it is an explicit
error rather than letting the later file override the earlier one. Non-standard multi-file sources
can be processed only after an explicit segment index is provided.

The current `OUTPUT_SCHEMA_VERSION` is 9. Shards written by another dfp version must be rerun with
the current version; they cannot be aggregated together, and `aggregate` rejects them outright.
Reference validation: `tests/unit/test_review_episode_media.py`.

The human review tool reads the `episodes.jsonl` and `events.jsonl` of the same run together and
joins the two by `episode_index`.
