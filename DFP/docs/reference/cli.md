[English](cli.md) | [简体中文](cli.zh.md)

# CLI reference

The entry point is `dfp`. Every subcommand exits with code `0` on success; on failure it prints one
`error: <reason>` line to stderr and returns `1` (the exception is a single-dataset failure in
`collection process`, see that section); command-line usage errors are reported by argparse and
return `2`. The closing message of the success path (such as `run complete: <directory>`) is written
to stdout. See [Exit codes](#exit-codes) for the full list.

## Global options and error output

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--debug` | switch | off | On an error, additionally print the traceback before the `error:` line |

`--debug` is a top-level option and must be written before the subcommand:
`dfp --debug run --config CONFIG --output OUT`. Written after the subcommand (`dfp run --debug …`),
it is treated as an unknown argument and the command exits with code `2`.

The `error:` line contains only the text of the exception, not the exception type. For example, when
the worklist (the output file of `collection discover`) already exists, `dfp collection discover`
prints only `error: /path/to/worklist.json`; the exception type and the location of the error appear
only in the traceback that `--debug` prints.

**Redaction.** The `error:` line and the `--debug` traceback are both redacted, with only four rules:

- Assignments of the form `key=value` or `key: value` whose key (case-insensitive) contains
  `access_key`, `api_key`, `secret`, `token`, `password`, `authorization` or `credential`: a quoted
  value is replaced with `"<redacted>"`, an unquoted value is replaced together with all the text
  after it by `<redacted>`;
- `Bearer <token>`;
- The userinfo in a URL (`user:pass` in `scheme://user:pass@host`);
- Everything after `?` in a string up to the next space or quote (the URL query).

Host names, bucket names, paths and dataset names are not redacted and appear as they are in error
messages. Content written to disk (the resolved config snapshot, `episodes.jsonl`, `events.jsonl`,
file queue checkpoints) uses the same rules; in addition, for fields whose key name itself looks
like a credential, the whole value is replaced with `<redacted>`. Such keys cannot be written into
YAML or a dotlist (the `a.b.c=value` overrides on the command line): loading the configuration fails
with `credential-like key forbidden in config: <path>`.

## inspect

```text
dfp inspect --config CONFIG [--episode INDEX] [OVERRIDES ...]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | run YAML |
| `--episode` | int | not specified | Decode only this episode |
| `OVERRIDES` | dotlist | none | OmegaConf dotlist applied last; see [Dotlist routing](#dotlist-routing) |

Resolves the full configuration, opens the dataset and runs the runtime validation, but creates no
output. It prints to stdout:

- the dataset's episode count and FPS;
- the final dimension names, role and orientation group mapping of each signal;
- the resolved config of each stage (the final configuration after all YAML layers and the dotlist
  are merged);
- when `--episode` is given: the shape and valid dimensions of each signal in that episode.

When `--episode` points to an index that does not exist in the dataset, the command exits with code
`1` and the `error:` line has no text. When the specified episode fails to read, it prints
`episode <N>: read failed: <reason>` and the exit code is still `0`.

## run

```text
dfp run --config CONFIG
        (--output OUT | --work WORK)
        [--shard-index INDEX]
        [--force]
        [--executor serial|pool]
        [--workers N]
        [--progress auto|bar|log|off]
        [--progress-interval SECONDS]
        [OVERRIDES ...]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | run YAML |
| `--output` | path | one of this or `--work` is required | Single-machine direct-output mode: the root directory of the final result, written to `OUT/<dataset>/`. Requires `partition.num_shards == 1` in the config; otherwise the command fails instead of silently running shard 0 only |
| `--work` | path | one of this or `--output` is required | Shard mode: the work root, with the result written to `WORK/<dataset>/shards/shard_NNNN/`; `dfp aggregate` is still required afterwards |
| `--shard-index` | int | required in `--work` mode | Number of the current shard, in the range `[0, partition.num_shards)`. Ignored in `--output` mode, where it is fixed to 0 internally |
| `--force` | switch | off | Overwrites an existing target unconditionally, skipping the idempotent short circuit and the consistency checks |
| `--executor` | `serial` or `pool` | from the run YAML | Overrides the executor kind of the run YAML |
| `--workers` | int ≥ 1 | from the run YAML | Overrides the number of workers. argparse only checks that it is an integer; `>= 1` is validated during configuration resolution |
| `--progress` | `auto` / `bar` / `log` / `off` | `auto` | Progress display mode, see below |
| `--progress-interval` | float | `60` | Heartbeat interval in seconds for `log` mode. Must be a finite positive number; it is validated before any work starts in every mode. `bar`, `off` and the progress-bar variant of `auto` do not use it |
| `OVERRIDES` | dotlist | none | OmegaConf dotlist applied last; see [Dotlist routing](#dotlist-routing) |

`--output` and `--work` are mutually exclusive; you must give exactly one of them. In `--work` mode
you must pass `--shard-index 0` explicitly even when `partition.num_shards == 1`. In addition, the
output/work directory and the local dataset root directory must not contain each other, and `--work`
cannot point to a published result directory; a violation fails immediately. For the details of the
path overlap protection, see [Understanding the outputs](../outputs.md#paths-must-not-overlap).

Progress is counted by the episodes of the current shard and written to `stderr`; the success path
finally prints `run complete: <target directory>` to `stdout`. The four progress modes are:

- `auto`: selects `bar` or `log` automatically from `stderr.isatty()`;
- `bar`: forces the dynamic tqdm progress bar held by the parent process;
- `log`: prints one plain record at start, one every `--progress-interval` seconds and one at the end;
- `off`: turns off the progress display and the related inter-process communication.

Records in `log` mode start with `dfp progress state=`, where `state` is `start`, `running`,
`complete` or `failed` (when the run ends with an exception); `eta=-` while the rate is still 0. For
the meaning of the fields, see [Run progress](../running.md#run-progress).

The progress mode only affects the display of this invocation; it is not written to the result and
takes no part in the rerun comparison.

When the target directory already has a completion marker and the configuration, dataset counts and
schema version all match, the command first prints
`results already up to date, skipping: <target directory>` to stdout, then prints `run complete:`,
and exits with code `0`. For the remaining behavior when the target directory already exists, see
the four cases in [Understanding the outputs](../outputs.md#overwrite-skip-and---force): a mismatch is an
error that suggests switching to another target path or adding `--force`.

## run-files

```text
dfp run-files --config CONFIG --work WORK --output OUT
              [--devices DEVICES] [--force] [OVERRIDES ...]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | run YAML, the same as for `dfp run` |
| `--work` | path | required | The work root of the file queue; checkpoints are written under `WORK/<dataset>/` |
| `--output` | path | required | Root directory of the final result, written to `OUT/<dataset>/` |
| `--devices` | string | `cpu` | Comma-separated device list; each item is a physical CUDA device number (such as `0`), a UUID starting with `GPU-` or `MIG-`, or `cpu`. `cpu` can only appear alone, and the list cannot be empty or contain duplicates. The number of workers equals the length of the list |
| `--force` | switch | off | Allows replacing an existing `--output` target whose configuration or dataset counts differ from this run |
| `OVERRIDES` | dotlist | none | OmegaConf dotlist applied last; see [Dotlist routing](#dotlist-routing) |

A dynamic file queue for multiple GPUs on a single machine: one worker process per device,
checkpoints written per data file; after an interruption, rerun the same command to resume, and the
number of GPUs can change on resume. There is no `--shard-index`, `--executor`, `--workers` or
`--progress`. stdout consists, in order, of the `file queue:` summary line, each worker's
`file start:` lines and `file progress:` lines; on success the last line is
`run complete: <OUT>/<dataset>`. When there are `failed` episodes, the result is published first
and the command then exits with code `1`. For the full description, see
[File queue and resume](../file-queue.md).

## aggregate

```text
dfp aggregate --work WORK
              --output OUT
              [--force]
              [--allow-incomplete]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | path | required | The work root written by `dfp run --work` |
| `--output` | path | required | Root directory of the final result, written to `OUT/<dataset>/`. It must not contain, or be contained in, `WORK/<dataset>` |
| `--force` | switch | off | Overwrites an existing `--output` target unconditionally |
| `--allow-incomplete` | switch | off | Allows missing shards; the list of missing shards is printed to stdout, and `manifest.json` / `summary.json` of the result are marked with `partition.complete: false` |

`aggregate` does not accept `--config`: the resolved config is read directly from
`WORK/<dataset>/shards/*/config.json`, and the config, dataset counts, `num_shards` and
`output_schema_version` of all shards must match field by field (the schema version must also equal
the `OUTPUT_SCHEMA_VERSION` of the current dfp; shards written by other versions are rejected, and
`--force` cannot bypass this). A mismatch is reported as an error that names the specific field (see
[Running, sharding and aggregation](../running.md#multiple-shards)). The remaining hard preconditions —
exactly one dataset directory under the work root, `shard_index` matching the directory name with no
duplicates, the number of lines in `episodes.jsonl` equal to the `episode_count` in its completion
marker (`_COMPLETE.json`), and no duplicate `episode_index` across shards — are described in the
same section.

When the `--output` target already has a `manifest.json`, the skip/error semantics are the same as
for `run`, with one more item compared: `partition.completed_shards`. On a match, it first prints
`results already up to date, skipping: <target directory>`; on a successful merge, it finally prints
`aggregate complete: <target directory>`; both lines go to stdout. For the behavior with missing
shards and `--allow-incomplete`, see [Incomplete aggregation](../running.md#incomplete-aggregation).

## diagnose-fk

```text
dfp diagnose-fk --result RESULT_DIR
                 --camera CAMERA
                 --output OUT_DIR
                 [--stage STAGE]
                 [--root-uri URI]
                 [--model-path PATH]
                 [--episodes I,J,K]
                 [--top-k N]
                 [--axis-length METERS]
                 [--crf N]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--result` | path | required | A completed final result directory (an `OUT/<dataset>/` that contains `manifest.json`). Its `schema_version` must equal the `OUTPUT_SCHEMA_VERSION` of the current dfp; result directories written by other versions are rejected |
| `--camera` | string | required | Camera configuration YAML; for the format, see [FK diagnostic videos](../diagnostics/fk-video.md) |
| `--output` | path | required | Directory the diagnostic videos are written to; a location inside `--result` is rejected |
| `--stage` | string | `fk_consistency` | Name of the FK stage; must be `FKConsistencyFilter` |
| `--root-uri` | string | from the result snapshot | Overrides the dataset root URI recorded in the result snapshot; use it when you diagnose on a different machine. Required when the root URI in the snapshot contains `<redacted>` |
| `--model-path` | path | from the result snapshot | Overrides the FK model path recorded in the result snapshot. The content SHA-256 of the replacement file must match the `model_sha256` recorded in the snapshot; it is also an error when the snapshot does not record `model_sha256` |
| `--episodes` | comma-separated int | not specified (automatic episode selection) | When given, fully overrides the automatic selection. Any index missing from the result, a non-integer, or an empty result after parsing is an immediate error |
| `--top-k` | int | `3` | In automatic selection, the number of episodes taken from each end of the `trans_l2_max` range (the largest and the smallest) |
| `--axis-length` | float | `0.05` | Length of the coordinate axis triplet (meters) |
| `--crf` | int | `20` | H.264 encoding quality |

Selects representative episodes from a completed result and renders diagnostic videos that overlay
the logged EE pose and the FK EE pose, writing them to the directory given by `--output`; on
success it prints `diagnostics written: <directory>`. This is an out-of-band tool for use after a
run: it takes no part in filtering, changes no decisions and writes nothing back to the result
directory.

Video decoding/encoding depends on the optional dependency group:
`python -m pip install -e '.[diagnostics]'`. For the episode selection rules, how to read the
picture, the camera configuration format and the first-run checklist, see
[FK diagnostic videos](../diagnostics/fk-video.md).

## collection discover

```text
dfp collection discover --root-uri URI --output WORKLIST [--force]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--root-uri` | string | required | Collection root (the root directory that holds multiple datasets); local paths and S3 URIs are supported |
| `--output` | path | required | Path of the worklist JSON to write |
| `--force` | switch | off | Overwrites a worklist that already exists (including a dangling symlink); when omitted, an existing worklist is not overwritten |

An S3 URI has the form `[section:]s3://bucket/prefix`: `section` is the name of a block in the S3
credentials file, and the file's `DEFAULT` block is used when it is omitted. The path of the
credentials file comes from the environment variable `PETRELOSS_CONF`, defaulting to
`~/.petreloss.conf`. A URI cannot carry a query, fragment or userinfo; see
[Configure a dataset](../configuration.md#dataset-paths) for details.

Walks the LeRobot v3 datasets under `--root-uri` and writes a worklist in a fixed order; when the
root directory contains no v3 dataset at all, the command fails instead of writing an empty
worklist. The reason for each of the three kinds of skipped items is written line by line to stderr
(`v2` and `other_versions` are only counted), and the summary line
`collection discovered=<N> skipped=<M> (v2=…, other_versions=…, missing_info=…, invalid_info=…, unportable_names=…)`
is written to stdout. The worklist is written in a strictly validated format (exact key match,
`format_version` 1, indices consecutive from 0, sorted by `relative_path`), so a hand-edited
worklist is easily rejected when `collection process` loads it. For the worklist fields, the skip
counts and their reasons, see
[Batch processing a dataset collection](../running.md#batch-processing-a-dataset-collection).

## collection process

```text
dfp collection process --worklist WORKLIST
                        --config CONFIG
                        --output OUTPUT_ROOT
                        [--index N | --start-index N]
                        [--dataset-workers N]
                        [--workers N]
                        [--force]
                        [--progress auto|bar|log|off]
                        [--progress-interval SECONDS]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--worklist` | path | required | The worklist written by `collection discover` |
| `--config` | path | required | The run YAML applied to every dataset; must be an existing file |
| `--output` | path | required | Mirror root directory; must be an absolute path |
| `--index` | int ≥ 0 | not specified | Processes only this index of the worklist; must be less than the total number of datasets. Mutually exclusive with `--start-index` |
| `--start-index` | int ≥ 0 | not specified | Processes from this index to the end; must be less than the total number of datasets. Rerunning the same command skips completed datasets automatically |
| `--dataset-workers` | int ≥ 1 | `1` | Number of datasets processed concurrently. Each dataset is handled by its own supervisor process, which executes the dataset and reports its result |
| `--workers` | int ≥ 1 | `8` | Number of workers in the episode process pool inside each dataset. The executor is fixed to `pool`; `executor.kind` and `executor.workers` in the run YAML have no effect in collection mode |
| `--force` | switch | off | Passed through to each dataset's `run`; overwrites existing targets unconditionally |
| `--progress` | `auto` / `bar` / `log` / `off` | `log` | When several supervisors may run at once (`--dataset-workers > 1` and more than one dataset selected), `bar` is rejected and `auto` falls back to `log` |
| `--progress-interval` | float | `60` | Heartbeat interval in seconds for `log` mode. Must be a finite positive number: validated before any supervisor starts, regardless of the value of `--progress` |

Within each dataset, the work is a single-machine direct-output `run`, that is, a `dfp run` that
writes the final result directly with `--output` (`partition.num_shards` must be 1), and the result
is written directly to `OUTPUT_ROOT/<dataset relative path>/` without a separate `aggregate` step.
`collection process` injects `dataset.name` / `dataset.root_uri` for each dataset from the worklist,
and the output location is determined by `--output` and the source-side relative path — these two
entries in the run YAML and `output_root` have no effect in collection mode.

`collection index=<N> started`, `collection index=<N> succeeded` and the summary line
`collection succeeded=<N> failed=<N> total=<N> failed_indices=<i,j,...>` are written to stdout; for a
failure, `collection index=<N> failed: <reason>` is written to stderr. Whenever any dataset fails,
the exit code is `1`. For scheduling, skipping, failure boundaries and the output layout, see
[Batch processing a dataset collection](../running.md#batch-processing-a-dataset-collection).

## compute-quantiles

```text
dfp compute-quantiles --config CONFIG
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | Statistics YAML (not a run YAML); for the fields, see [Global q1/q99 and extreme-value filtering](../statistics/quantile-statistics.md) |

Scans all input root directories, computes dataset-level q1/q99 for the selected columns and writes a
single JSON artifact. There is no dotlist, `--force` or progress option. When `output_uri` already
exists and the fingerprint matches, it is reused directly; on a mismatch the command fails with
`statistics output differs; use a new output_uri`.

stdout:

| Line | Meaning |
| --- | --- |
| `Quantile computation scanned <N> group frames: <root_uri>` | Printed once after each input root directory is scanned; `<N>` is the cumulative frame count of that group up to that point |
| `statistics_sha256: <hex>` | SHA-256 of all bytes of the final file; fill it into `statistics_sha256` in the Filter YAML |
| `quantiles complete: <output>` | Last line |

## compute-similarity

```text
dfp compute-similarity --config CONFIG
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | Statistics YAML (not a run YAML); for the fields, see [Episode features and similarity statistics](../statistics/episode-similarity.md) |

Extracts 256-dimensional features for each episode and stores the global deduplication decision
across all input root directories. When `backend` is `faiss` (the default), the optional dependency
`data-filter-pipeline[similarity]` is required, and the command fails at startup when it is
missing; `backend: exact` does not need it.

stdout:

| Line | Meaning |
| --- | --- |
| `Similarity features: <root_uri>: <N> episodes` | Printed once per input root directory |
| `similarity_sha256: <hex>` | SHA-256 of the manifest file |
| `Similarity elapsed: <seconds>s` | Total elapsed time |
| `similarity complete: <output>` | Last line |

## Dotlist routing

A dotlist is a command-line override of the form `a.b.c=value`, parsed by OmegaConf and passed as
the last positional argument of `run`, `run-files` and `inspect`.

```bash
# Run schema
partition.num_shards=8
min_slice_frames=8
executor.kind=pool
executor.workers=8

# Dataset schema
dataset.duplicate_episode_policy=first
dataset.name=my_dataset
dataset.root_uri=/path/to/datasets/my_dataset

# Filter schema
pipeline.trend_alignment.threshold=0.7
pipeline.motionless.inputs.score='[state,action]'
```

Routing rules: the `dataset.` prefix goes to the dataset layer (including `dataset.name`,
`dataset.root_uri`, `dataset.signals.*` and `dataset.filter_overrides.*`); `pipeline.<stage>.` goes
to the filter layer of the corresponding stage; everything else goes to the run layer and is
validated against RunSchema (so `executor.kind`, `executor.workers`, `partition.num_shards`,
`min_slice_frames` and so on can all be overridden, and `dataset=<path>` can point to a different
dataset YAML).

`pipeline.<stage>.<parameter>` is the supported override form: `<stage>` must be a stage name
declared in the run YAML, and an unknown stage is an immediate error; `<parameter>` must be a
parameter of that filter. The order, boundaries and membership of groups can only be declared in
YAML; rewriting them through a dotlist is not supported.

`output_root` is a non-empty field required by RunSchema, but no code path reads it: the output
location is determined only by `--output` / `--work`. Overriding `output_root` in a dotlist is
accepted but has no effect.

Runtime semantics of `min_slice_frames`: a slice shorter than this value is not handed to a filter
for evaluation but is recorded as `skipped_short_slice` with `effective_status` `pass` — frame-level
filters keep the region as it is.

> The pipeline must be a list in which each element is a group; a dict-style pipeline YAML is
> rejected. The group order, boundaries, names and `min_slice_frames` are all part of the rerun
> comparison. For the current output schema version, see `OUTPUT_SCHEMA_VERSION` in
> `dfp/io/results.py`.

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | The command succeeded |
| `1` | Configuration, data, execution or aggregation failure; `collection process` with a failed dataset or a failed final cleanup; `run-files` with `failed` episodes |
| `2` | Command-line usage error (an argparse error, such as a missing subcommand or an unknown argument) |
| `130` | Interrupted by Ctrl-C (SIGINT), or `run-files` received SIGTERM. An uncaught `KeyboardInterrupt` makes Python print an unredacted traceback and exit with `130` |
| `143` | `collection process` received SIGTERM: it first cleans up all supervisors, then exits with `143` without printing a traceback or the summary line |

The other subcommands install no handler for SIGTERM, and the main process is terminated by the
signal (exit status `143`).

Episode-level failures do not change the exit code of `dfp run` and `dfp aggregate`: as long as the
shard runs to completion and is published, the exit code is `0`, and the failure count is recorded
in `failed` of `summary.json` and in `failed=` of the progress line. `collection process` counts
such a dataset as succeeded. `dfp run-files` exits with `1` when there are `failed` episodes.
