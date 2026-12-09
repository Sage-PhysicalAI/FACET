[English](file-queue.md) | [简体中文](file-queue.zh.md)

# File queue and resume

`dfp run-files` runs a **single dataset** with a dynamic file queue: each GPU (or a single
process in CPU mode) runs one worker process, and all workers take their tasks from the same
queue. A task (work item) is one data Parquet file and the episodes in it, the same as with
`dfp run`; the evaluation semantics for episodes and groups are exactly the same too. There are
only two differences: how tasks are dispatched, and how intermediate results are written to disk.

## When to use run-files

| Scenario | Command |
| --- | --- |
| Tuning parameters, small datasets, or when you need the most reproducible way of running | [`dfp run`](running.md#running-on-a-single-machine) |
| Sharding across several machines or processes, merged at the end | [`dfp run --work` and `dfp aggregate`](running.md#multiple-shards) |
| Several GPUs on one machine, load balanced dynamically per file, only unfinished files recomputed after an interruption | `dfp run-files` |

Characteristics of `run-files`:

- **Dynamic queue.** Tasks are enqueued by estimated cost, largest first, and an idle worker
  immediately takes the next one. The estimate uses only the episode count, the frame count and
  the configured stage types (video state consistency, FK consistency, video quality,
  instruction consistency); it represents relative cost and is not a runtime guarantee.
- **One worker per device.** The number of workers equals the number of devices in `--devices`.
  How the work is executed is independent of `partition.num_shards`, `executor.kind` and
  `executor.workers` in the run YAML.
- **Checkpoints written per file.** As soon as a data file has been processed, a JSON file with
  a checksum is written. After the process is preempted, interrupted with Ctrl-C, or hit by a
  node failure, running the same command again recomputes only the files that have no valid
  checkpoint.
- **The number of GPUs can change on resume.** The identity of a checkpoint does not depend on
  the number of devices.

It only works on a single machine: all workers are scheduled locally by the same coordinator
process (the process running `dfp run-files`), and the work directory must be on the machine or
on a path mounted on it. To span several machines, use the [sharded mode](running.md#multiple-shards).

## Command and parameters

```bash
dfp run-files --config configs/runs/example_synth.yaml \
  --work /path/to/work/file-queue \
  --output /path/to/outputs \
  --devices 0,1,2,3
```

```text
dfp run-files --config CONFIG --work WORK --output OUT
              [--devices DEVICES] [--force] [OVERRIDES ...]
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | string | required | The run YAML, the same as for `dfp run` |
| `--work` | path | required | The work directory (work root). Checkpoints are written under `WORK/<dataset>/`. Both this and `--output` must be given; it is not either/or |
| `--output` | path | required | Root directory of the final artifacts; results are written to `OUT/<dataset>/` |
| `--devices` | string | `cpu` | Comma-separated list of devices. Each entry is a physical CUDA device number (such as `0`), a UUID starting with `GPU-` or `MIG-`, or `cpu`. `cpu` can only appear on its own; the list must not be empty or contain duplicates. The number of workers equals the length of the list |
| `--force` | switch | off | Allows replacing an existing `--output` target whose configuration or dataset counts differ from this run; see [Existing output and overwriting](#existing-output-and-overwriting) |
| `OVERRIDES` | dotlist | none | A dotlist is an `a.b.c=value` override on the command line, parsed by OmegaConf, the same as for `dfp run`, and applied after all YAML layers |

`run-files` has no `--shard-index`, `--executor`, `--workers` or `--progress`: the degree of
parallelism is decided by `--devices` alone, and the run log always goes to stdout (see
[Output and exit codes](#output-and-exit-codes)). When `--devices` is omitted, a single CPU worker is
used. The parameters are documented next to those of `dfp run` in the
[CLI reference](reference/cli.md#run-files).

## Directory layout and path constraints

The resolved config is the final configuration obtained after merging all YAML layers and the
dotlist overrides. The two root directories hold these files:

| Path | Content |
| --- | --- |
| `WORK/<dataset>/job.json` | The identity of this job (see [Checkpoints and resume](#checkpoints-and-resume)) and a snapshot of the resolved config |
| `WORK/<dataset>/.coordinator.lock` | The file lock held by the coordinator process. Only one coordinator process per work directory at any time; a later `run-files` waits on this lock and scans the checkpoints only after the earlier one has exited, so it usually reuses all the results directly |
| `WORK/<dataset>/files/<task_id>.json` | One checkpoint per data file. `<task_id>` is the SHA-256 of the file's relative path and its episode rows |
| `WORK/<dataset>/files/<task_id>.lock` | One mutex per task, which avoids computing the same file twice when resuming |
| `OUT/<dataset>/` | The final artifacts: `episodes.jsonl`, `events.jsonl`, `summary.json`, `manifest.json`; for the format, see [Understanding the outputs](outputs.md) |

Before writing any file, the command checks three sets of path constraints and ends with exit
code 1 when one is not met:

- neither `WORK/<dataset>` nor `OUT/<dataset>` may contain the local dataset root or be
  contained by it (this check is skipped when the dataset is on S3);
- `WORK/<dataset>` and `OUT/<dataset>` must not contain each other;
- the command refuses to run when `WORK/<dataset>` already contains `shards/` or
  `manifest.json`: the work directory of the file queue cannot also be a shard directory of
  `dfp run --work`, nor a published result directory.

## Checkpoints and resume

### Checkpoint contents and how they are written

Each checkpoint contains:

| Field | Content |
| --- | --- |
| `identity` | The checkpoint identity, the same as in `job.json` |
| `task_id` | The task identifier |
| `rows` | The result rows of every episode in the file, in the same format as the rows of the final `episodes.jsonl`, after the same non-finite value cleanup and redaction |
| `events` | The events produced by the file |
| `telemetry.device` | The device that processed the file |
| `telemetry.seconds` | The total time spent on the file |
| `telemetry.stages` | The cumulative `evaluate` seconds of each stage |
| `telemetry.cache` | Cache counters: `object_hits`, `object_misses`, `derived_hits`, `derived_misses`, `download_seconds`, `download_bytes`, `lock_wait_seconds` |
| `sha256` | The checksum of all the content except this field |

The write order is: first write a temporary file and `flush` and `fsync` it, then atomically
rename it over the target file, and finally `fsync` the containing directory. While a task is
running its checkpoint does not exist, so a file that is interrupted midway leaves no
half-written result behind.

### Behavior when rerun

Running the same command again resumes the work:

- a file whose checkpoint is valid (checksum, `identity`, `task_id` and the episode set all
  match) and which contains no `failed` rows is skipped directly;
- a file whose checkpoint is missing or corrupt, or which contains one or more `failed` episode
  rows, is recomputed in full. A failed file is retried once on each rerun; it is not retried
  again within the same run;
- an interrupted file has no checkpoint, so it is also recomputed in full;
- `--devices` can add or remove devices; checkpoints do not depend on the number of devices.

### Checkpoint identity

`identity` is a SHA-256 digest of the following; a change in any one of them invalidates the
existing checkpoints:

- **the resolved config snapshot**: the dataset definition (name, `root_uri`,
  `review_video_key`, the duplicate episode policy, signals), the filter configuration of each
  stage and `min_slice_frames`. Within it, `partition` is always recorded as
  `{num_shards: 1, strategy: file_queue}`;
- **the input snapshot**: the size, ETag, version and modification time of every object under
  the dataset's `meta/` and `data/`; when `VideoQualityFilter`,
  `VideoStateConsistencyFilter` or `InstructionConsistencyFilter` is configured, it also
  includes the objects under `videos/`;
- **the output schema version**;
- **the source code of the installed `dfp` package**: the `implementation_sha256` computed over
  every `*.py` file in the package (the Python interpreter and third-party libraries are not
  included);
- **the contents of local resources**: the `camera_paths`, `model_path` and `sam3.model_path`
  referenced by the filter configuration, and the `urdf_path` of each arm and the mesh files it
  references, which give `resources_sha256`.

When the work directory already holds a `job.json` whose identity differs from this run, the
command ends with exit code 1 and prints
`error: checkpoint input/config/implementation changed; use a new work directory`. It does not
recompute anything, and there is no switch that skips this check: use a different work
directory. The `cache_dir` in each filter configuration is part of the resolved config, so it
must also stay unchanged while resuming.

If the source code of the `dfp` package changes while the command is running (for example the
package is reinstalled mid-run), the command exits with an error before merging the results and
does not publish the final artifacts.

### Worker processes

- Workers are started with `spawn` (fresh processes that do not inherit the running state of
  the parent). Each worker takes one device from the device queue, sets
  `CUDA_VISIBLE_DEVICES` before initializing the filters, then initializes Storage and the
  filters once and reuses the loaded models.
- Workers check for their parent process once per second and exit on their own once the
  coordinator process is gone.
- When the coordinator process receives SIGTERM it turns it into an interrupt: it terminates
  the worker process pool first and then exits; checkpoints already written are unaffected.
- When a worker process crashes (for example it is OOM killed), the whole command ends with
  exit code 1 and does not publish the final artifacts; run it again to continue.

## Existing output and overwriting

The final artifacts are published only after every file has been processed. Before publishing,
the command checks whether `OUT/<dataset>/manifest.json` already exists:

| Situation | Behavior |
| --- | --- |
| The target does not exist, or has no readable `manifest.json` | Written as normal |
| The target exists, `--force` is off, and its config and dataset counts match this run | Published again, with an updated `created_at` |
| The target exists, `--force` is off, and its config or dataset counts differ from this run | Error `output differs; use a new output directory or --force`, exit code 1, nothing is overwritten |
| `--force` is given | Overwritten directly |

Two points differ from the [skip semantics](outputs.md#overwrite-skip-and---force) of `dfp run`:

- `run-files` does not skip because the target already exists and matches. It always computes
  from the checkpoints first and then publishes the result once more.
- This check happens after the computation. Without `--force`, an inconsistent target only
  produces its error after all files have been processed; the checkpoints are still valid at
  that point, so running again with `--force` does not recompute anything.

`--force` only acts on the final result directory; it does not bypass the checkpoint identity
check.

## Output and exit codes

All run logs go to stdout, with no switch to turn them off:

| Line | Meaning |
| --- | --- |
| `file queue: total=<M> reused=<R> pending=<P> workers=<W>` | Summary printed after the checkpoint scan: total number of files, files that can be reused directly, files that need computing, number of workers |
| `file start: device=<D> path=<P> episodes=<N>` | A worker starts computing a file; printed by the worker process |
| `file progress: completed=<C>/<M> active=<A>` | Printed once when no task has completed for 30 consecutive seconds |
| `file progress: completed=<C>/<M> path=<P> {...}` | A task has completed. The JSON holds `episodes`, `failed`, `device`, `seconds`, `stages`, `cache`; when a checkpoint is reused it holds only `episodes` and `"reused": true` |
| `run complete: <OUT>/<dataset>` | The last line on success |

Exit codes:

| code | Meaning |
| ---: | --- |
| `0` | Every episode has been processed with no `failed` rows, and the final artifacts have been published |
| `1` | There are `failed` episodes: the final artifacts are published as usual so that you can diagnose the problem, then `error: <N> failed episodes; results published for diagnosis, rerun to retry failed files` is printed |
| `1` | Any other error: an invalid device list, overlapping paths, a changed checkpoint identity, checkpoints still missing or invalid after the run, a worker crash, and so on. The final artifacts are not published in this case |
| `130` | Interrupted by Ctrl-C or SIGTERM: the worker process pool is terminated first, then a traceback is printed and the command exits. Checkpoints already written are kept |
| `2` | Command-line usage error |

When there are `failed` episodes the exit code is 1, but the artifacts have been published.
Look at `failed` in `summary.json` and the `error` field in `episodes.jsonl` first, then run the
same command again to retry the failed files.

## Final artifacts

After all tasks are complete, the command merges the rows from all checkpoints:

- the episode_index values must match the episodes in the dataset metadata exactly (none
  missing, none duplicated); otherwise the command exits with an error;
- rows are sorted by `episode_index`, and events are given deterministic sequence numbers by
  the same rules as in `dfp run`;
- the final artifacts are a fixed set of four files, with the same format as `dfp run`; see
  [Understanding the outputs](outputs.md).

`manifest.json` records the result as one complete logical partition (`partition` is
`{num_shards: 1, completed_shards: 1, complete: true}`); the number of GPUs does not affect the
partition. Compared with the manifest of `dfp run` it has two additions:

- `execution`: `strategy` (always `file_queue`), `files` (the number of files), `devices` (the
  device list of this run) and `identity`;
- `config` additionally holds `implementation_sha256`, `resources_sha256` and
  `input_snapshot_sha256`.

The checkpoints under `files/` are read only by `run-files`. `dfp run` and `dfp run --work` do
not use them, so switching between these two commands means recomputing.

## Media cache

The video filters (`VideoQualityFilter`, `VideoStateConsistencyFilter`,
`InstructionConsistencyFilter`) and the statistics commands use caches to avoid downloading and
decoding repeatedly. This mechanism belongs to the filter layer and behaves the same in
`dfp run` and `dfp run-files`; the only additional effect for `run-files` is that `cache_dir` is
part of the checkpoint identity.

**Object cache.** Remote objects (usually video files) are downloaded to `<cache_dir>/objects/`
the first time they are used, with a budget of `cache_max_bytes` (20 GiB by default):

- one fixed lock per object; a very short global lock protects LRU (least recently used)
  eviction, byte reservation and atomic publication, and network transfers take place outside
  the global lock;
- at most 4 different objects are downloaded at the same time into the same cache directory.
  This is the default of `ObjectCache`; `compute-similarity` raises it to `max(4, workers)`;
- a file that is being read holds a shared lock and is not evicted;
- reserved bytes count against the budget. When the owner of a download has disappeared, its
  reserved space and temporary file are reclaimed the next time space is evaluated;
- when the budget cannot hold the current working set, the error
  `cache budget exhausted by files in use or downloads; increase cache_max_bytes` is raised, and
  a single object larger than the budget raises an error as well. Increase `cache_max_bytes`
  when either of these two errors appears.

**Derived cache.** Intermediate results obtained by decoding are accounted for separately:

- video features: `feature_cache_max_bytes`, 1 GiB by default, files under `<cache_dir>/features/`;
- VLM (vision-language model) decisions: `verdict_cache_max_bytes`, 64 MiB by default.

Both are generated by key: one lock guarantees that the same key is generated only once, and
readers hold a shared lock; eviction is by LRU, and abandoned temporary files are cleaned up.
The budget only constrains published artifacts; each task that is still generating may
additionally hold one temporary file. Lock files are small and kept forever, because deleting a
lock file that is in use breaks mutual exclusion.

Each filter decodes video on its own; only the object files, the video features and the VLM
decisions are cached.
