[English](running.md) | [简体中文](running.zh.md)

# Running, sharding and aggregation

DFP splits execution into two explicit stages: `dfp run` produces one shard (on a single machine
with a single shard, `--output` writes the final artifacts directly), and `dfp aggregate`
validates and merges all shards. `aggregate` only reads shards that are already on disk; it never
starts the missing computations.

This page covers `dfp run` and `dfp aggregate`. For `dfp run-files`, which uses several GPUs on
one machine and resumes per file, see [File queue and resume](file-queue.md); to process
several datasets at once, see [Batch processing a dataset collection](#batch-processing-a-dataset-collection); for
parameter definitions, see the [CLI reference](reference/cli.md).

## Running on a single machine

=== "Serial"

    ```bash
    dfp run --config CONFIG --output OUT
    ```

    Suitable for tuning parameters, small datasets, and the most reproducible debugging runs.
    With a single shard on a single machine, `run` does everything in one step: no separate
    `aggregate` call is needed, and the results go to `OUT/<dataset>/`.

=== "Process pool"

    ```bash
    dfp run --config CONFIG --output OUT --executor pool --workers 8
    ```

    Each worker process initializes Storage and the filters once; the unit of work is one data
    Parquet file (a work item), not a single frame or episode.

    The process pool limits how many work items are in flight at once (two per worker), and the
    returned results are still ordered by the input work items. The final episode and event
    ordering is not affected by the order in which the workers finish.

## Run progress

`dfp run` uses `--progress auto` by default. `auto` decides only by whether stderr is a TTY
(`stderr.isatty()`): an interactive terminal shows an episode-level tqdm progress bar; in
environments where stderr is not a TTY, such as a k8s Pod, it prints plain log lines at startup,
every `--progress-interval` seconds (60 by default), and at the end. Note that redirecting only
stdout (`dfp run ... > run.log`) does not change the decision, so the progress bar is still
shown:

```text
dfp progress state=running shard=12/64 episodes=340/1280 percent=26.6 rate=1.80ep/s elapsed=00:03:12 eta=00:08:50 kept=310 filtered=28 failed=2
```

| Field | Meaning |
| --- | --- |
| `state` | `start` (startup), `running` (heartbeat), `complete` (finished successfully), `failed` (ended with an error) |
| `shard=<a>/<b>` | 1-based index of the current shard / total number of shards, i.e. `--shard-index + 1` |
| `episodes=<c>/<t>` | Episodes completed in the current shard / total number of episodes |
| `percent` | Percentage completed |
| `rate` | Episodes completed per second |
| `elapsed` / `eta` | Elapsed time / estimated remaining time; `eta=-` while the rate is still 0 |
| `kept` / `filtered` / `failed` | Number of episodes in each state in the current shard |

Process pool workers only report episode completion events; the dynamic bar and the log lines
are always written by the main process, so several progress displays never overwrite each other.
You can choose explicitly:

```bash
# Force the dynamic progress bar
dfp run --config CONFIG --output OUT --progress bar

# Force plain log lines every 10 seconds
dfp run --config CONFIG --output OUT --progress log --progress-interval 10

# Turn off progress and its inter-process communication entirely
dfp run --config CONFIG --output OUT --progress off
```

`--progress-interval` is used only in `log` mode; give it a finite positive number, because in
`log` mode the code only checks that it is greater than `0`. Progress goes to `stderr` and does
not affect the ordering of the results or the content of the artifacts written. `--progress` and
`--progress-interval` only affect what this invocation displays: they are not written into the
artifacts and take no part in rerun comparisons.

`collection process` appends `dataset_index=<index>` to every progress line, at the end of the
line rather than between `dfp progress` and `state=`, so grep patterns and log collection rules
that match the `dfp progress state=` prefix still match under parallel runs.

## Multiple shards

Work items are first sorted by their relative data path and then assigned with
`position % num_shards`, so the same data snapshot and the same number of shards always produce
the same partition. With multiple shards, use `--work` instead of `--output`: each shard's
results first land under the work root, and once all of them are complete, `aggregate` merges
them into the final artifacts.

```bash
# shell 1
dfp run --config CONFIG --work WORK partition.num_shards=4 --shard-index 0 \
  --executor pool --workers 8

# shells 2..4 use --shard-index 1, 2 and 3 respectively

# after all shards have completed
dfp aggregate --work WORK --output OUT
```

In `--work` mode `--shard-index` is always required; even when `partition.num_shards` is 1 you
must pass `--shard-index 0` explicitly. The `partition.num_shards=4` in the example is a dotlist
override (`a.b.c=value` on the command line); for the syntax, see
[Dotlist routing](reference/cli.md#dotlist-routing).

`aggregate` does not accept `--config`: the resolved config (the final configuration obtained
after merging all YAML layers and the dotlist overrides) is read directly from the `config.json`
that each shard writes.
All shards must have resolved the same:

- resolved config (pipeline, dataset, `min_slice_frames` and so on, compared field by field in
  plain text);
- dataset state (number of episodes, total number of frames);
- `num_shards`;
- `output_schema_version` (which must also equal the `OUTPUT_SCHEMA_VERSION` of the current dfp).

If any of the four differs, `aggregate` reports an error that names the exact field and the two
shards that disagree (see [Understanding the outputs](outputs.md#manifestjson)). Changing
`workers` or `executor` therefore does not make `aggregate` refuse to merge; changing the
pipeline configuration, the dataset or `num_shards` does. When a shard's `output_schema_version`
differs from the `OUTPUT_SCHEMA_VERSION` of the current dfp (for example because the two sides
run different versions), you must rerun those shards with the current version.

`aggregate` also has several hard preconditions and fails immediately when one is not met:

- the work root must hold exactly one dataset directory;
- the `shard_index` in each shard's `_COMPLETE.json` must match its directory name `shard_NNNN`,
  and duplicates are not allowed;
- a shard that has a completion marker but no `config.json` is treated as corrupt;
- the number of lines in each shard's `episodes.jsonl` must equal the `episode_count` in its
  completion marker;
- the same `episode_index` must not appear in more than one shard.

## k8s Indexed Job

To shard across several machines, you can use the Indexed completion mode of k8s: one Pod
processes one shard, and Kubernetes injects `JOB_COMPLETION_INDEX` into each Pod, which you pass
straight to `--shard-index`:

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: dfp-shards
spec:
  completionMode: Indexed
  completions: 64
  parallelism: 16
  backoffLimit: 4
  template:
    spec:
      restartPolicy: OnFailure
      containers:
        - name: dfp
          image: your-registry/dfp:tag
          command:
            - dfp
            - run
            - --config=/configs/runs/example_synth.yaml
            - --work=/work
            - --shard-index=$(JOB_COMPLETION_INDEX)
            - partition.num_shards=64
          env:
            - name: JOB_COMPLETION_INDEX
              valueFrom:
                fieldRef:
                  fieldPath: metadata.annotations['batch.kubernetes.io/job-completion-index']
          volumeMounts:
            # Every Pod needs the repository's complete configs/ directory: the run YAML references the
            # dataset and filter YAML by relative path, so a lone run YAML fails. You can also bake it into the image
            - name: config
              mountPath: /configs
              readOnly: true
            # The work root shared by all Pods; its volume must allow several Pods to write at once (for example ReadWriteMany)
            - name: work
              mountPath: /work
      volumes:
        - name: config
          persistentVolumeClaim:
            claimName: dfp-configs
        - name: work
          persistentVolumeClaim:
            claimName: dfp-work
```

The example has three requirements:

- `--config` must point to a single-dataset run YAML that can be run as is (such as
  `configs/runs/example_synth.yaml`). It references the dataset YAML and the filter YAML by
  relative path, so every Pod must get the complete `configs/` directory at the same path; the
  directory can be baked into the image or mounted as in the example.
- The dataset that the run YAML points to must be reachable from every Pod: an S3 URI, or a
  local directory mounted at the same path. Use a dotlist override when needed, for example
  `dataset.root_uri=s3://your-bucket/prefix/my_dataset`.
- `--work` is the work root shared by all Pods; its volume must allow `parallelism` Pods to
  write at the same time. Each shard writes to `WORK/<dataset>/shards/shard_NNNN/`, so they do
  not conflict with each other.

One Indexed Job processes one dataset. To process several datasets in bulk, use the collection
CLI described in [Batch processing a dataset collection](#batch-processing-a-dataset-collection).

When a preempted Pod retries the same index, `dfp run --work` sees that the shard is already
complete with a matching configuration and skips it, so the Job can be retried safely.

`aggregate` can only run once every shard is on disk, so it is a **separately submitted** Job.
Do not put it in the same manifest as the Job above and apply them together: Kubernetes does not
delay scheduling because of the order in which the objects are written, so aggregate starts
immediately while the work directory is still empty and fails (`work root must hold exactly one
dataset, found []`); once the `restartPolicy: OnFailure` retries have exhausted `backoffLimit`,
the Job has failed permanently. Express the ordering either in the scheduling layer (Argo
Workflows and the like), or submit aggregate by hand after you have confirmed that the Indexed
Job succeeded:

```bash
dfp aggregate --work /work --output /path/to/outputs
```

`--output` must not contain the work directory or be contained in it; for the constraints, see
[Understanding the outputs](outputs.md#paths-must-not-overlap).

In non-TTY environments (including k8s Pods), `auto` selects plain log lines. Each Pod counts
only its own shard, and every record carries `shard=<current index>/<total>`; even when several
Pods write to the same log, you can still tell where each line comes from. Note that the
`shard=` number in the progress lines is 1-based (`shard_index + 1`), while `--shard-index` /
`JOB_COMPLETION_INDEX` is 0-based: the Pod running with `--shard-index 11` prints `shard=12/64`,
so take this offset into account when you attribute progress lines to Pods.

## Batch processing a dataset collection

When one root directory holds several LeRobot v3 datasets (called a collection below), process
them in bulk with `dfp collection`, in two steps:

- `dfp collection discover` walks the collection and writes the datasets it finds to a worklist
  (a JSON file);
- `dfp collection process` runs one single-machine direct-output `run` per dataset in the
  worklist (a `dfp run` that writes the final artifacts directly with `--output`). Each dataset
  gets its own final artifacts directly, without going through `aggregate`.

### Generating the worklist

```bash
dfp collection discover \
  --root-uri mys3:s3://your-bucket/prefix \
  --output /path/to/worklist.json
```

`--root-uri` accepts a local path or an S3 URI. An S3 URI has the form
`[section:]s3://bucket/prefix`: `section` is the name of one block of the S3 credentials file,
and the file's `DEFAULT` block is used when it is omitted. The path of the credentials file
comes from the environment variable `PETRELOSS_CONF` and defaults to `~/.petreloss.conf`. For
details, see [Configure a dataset](configuration.md#dataset-paths).

`discover` fails instead of overwriting when the worklist already exists (including when it is
a dangling symbolic link); add `--force` explicitly when you really need to rebuild it.

The written worklist looks like this:

```json
{
  "format_version": 1,
  "root_uri": "mys3:s3://your-bucket/prefix",
  "discovery": {
    "discovered_v3": 2,
    "skipped_v2": 0,
    "skipped_other_versions": 0,
    "skipped_missing_info": 0,
    "skipped_invalid_info": 0,
    "skipped_unportable_names": 0
  },
  "datasets": [
    {
      "index": 0,
      "relative_path": "train/pick_place/cam_top",
      "root_uri": "mys3:s3://your-bucket/prefix/train/pick_place/cam_top",
      "dataset_name": "cam_top",
      "total_episodes": 120,
      "total_frames": 36000
    },
    {
      "index": 1,
      "relative_path": "train/pick_place/cam_wrist",
      "root_uri": "mys3:s3://your-bucket/prefix/train/pick_place/cam_wrist",
      "dataset_name": "cam_wrist",
      "total_episodes": 80,
      "total_frames": 24000
    }
  ]
}
```

| Field | Description |
| --- | --- |
| `format_version` | Always `1` |
| `root_uri` | Canonical form of the collection root: local paths are resolved to absolute paths, S3 URIs lose their trailing `/` |
| `discovery.discovered_v3` | Number of v3 datasets registered, equal to the length of `datasets` |
| `discovery.skipped_*` | Counts of the five kinds of skipped items; see the next section for what they mean |
| `datasets[].index` | Consecutive from 0 |
| `datasets[].relative_path` | Path relative to the collection root. `datasets` is sorted by it, and duplicates are not allowed |
| `datasets[].root_uri` | Root URI of the dataset, obtained by joining the collection root and `relative_path` |
| `datasets[].dataset_name` | Last segment of `relative_path`, i.e. the `dataset.name` injected into the run at processing time |
| `datasets[].total_episodes` / `total_frames` | Taken from each dataset's `meta/info.json`. `total_frames` is used to order the datasets for concurrent scheduling |

The worklist is a strictly validated format: `format_version` must be 1, the keys must match
exactly, `root_uri` must be in canonical form, each dataset's `root_uri` must equal the
collection root plus its `relative_path`, and the indices must be consecutive from 0, sorted by
`relative_path`, with no duplicates. A hand-edited worklist is very likely to be rejected when
`collection process` loads it. To adjust the selection, use `--index` / `--start-index`, or run
`discover` again.

### Discovery rules and skipped items

Discovery validates only the generic LeRobot metadata: `meta/info.json` must be an object and
`codebase_version` must be parseable; a v3 dataset must additionally have a positive integer
`total_episodes` and a non-negative integer `total_frames`. Discovery does not validate the
robot, the FPS or the feature schema: `collection` is generic infrastructure, and when the
selected configuration is incompatible with the signals, the dataset fails by index during
`collection process`.

Directories that cannot be registered are skipped and counted instead of failing the whole
discovery: one unrelated sibling directory, or one dataset that is still uploading, should not
cost the operator all the other datasets under the root. The five kinds of skipped items are:

- `v2` / `other_versions`: `codebase_version` is not v3. These two kinds are only counted; no
  per-item log line is printed.
- `missing_info`: the directory has `meta/` but `meta/info.json` cannot be read, usually a
  dataset that has not finished uploading. Such a directory is treated as a dataset boundary;
  discovery does not descend further into its chunk directories.
- `invalid_info`: `meta/info.json` can be read but is unusable: it is not an object,
  `codebase_version` cannot be parsed, or the v3 `total_episodes` / `total_frames` is missing or
  invalid (for example an empty dataset).
- `unportable_names`: a directory name is outside `[A-Za-z0-9_.=-]`, so it cannot safely be used
  as a path component.

Every item of the last three kinds prints one line to stderr,
`collection discover: <path> <reason>; skipped`. All skipped items are counted in a single
counter of the summary line, which goes to stdout:

```text
collection discovered=12 skipped=5 (v2=2, other_versions=0, missing_info=1, invalid_info=1, unportable_names=1)
```

Two situations make the whole discovery fail with exit code `1` instead of skipping:

- the root contains no v3 dataset at all: the error is
  `collection contains no LeRobot V3 datasets`, and no empty worklist is written;
- some `meta/info.json` exists but is not valid JSON (for example half a file left behind by an
  interrupted upload): the parse error is not treated as a skipped item.

A directory hierarchy deeper than 32 levels fails immediately, with the path in the error
message: a normal collection tree is nowhere near that deep, and this is almost always a
directory symlink that points back at its own ancestor. Directory symlinks that point outside
the storage root are not listed, so they take no part in the traversal either.

### Processing the worklist

```bash
dfp collection process \
  --worklist /path/to/worklist.json \
  --config configs/runs/example_synth.yaml \
  --output /path/to/mirror-root \
  --dataset-workers 2 \
  --workers 4 \
  --progress log
```

`--workers` is the number of workers in the episode process pool **of each dataset**;
`--dataset-workers` is the number of datasets processed concurrently. The command above
therefore has at most `2 × 4 = 8` episode workers running at the same time. With
`--dataset-workers > 1`, datasets are selected by `total_frames` from largest to smallest (ties
by worklist index), and the next one is added as soon as any supervisor (the process that runs a
single dataset) finishes, so that long-tail datasets are processed as early as possible.

`--index` runs a single dataset on its own (for example inside a batch job sharded by index,
using the `JOB_COMPLETION_INDEX` of a k8s Indexed Job as the index); it is mutually exclusive
with `--start-index`, and both must be smaller than the number of datasets in the worklist.
Internally, each index is one single-machine direct-output `run` without a separate `aggregate`
step; it differs from a hand-written `dfp run` in two ways: `dataset.name` / `dataset.root_uri`
come from the worklist, and the executor is fixed to `pool` with the worker count taken from
`--workers` (8 by default).

### Configuration overridden in collection mode

`collection process` overrides three settings in the run YAML that concern "which dataset to run
and where to write":

- `executor.kind` is forced to `pool` (the worker count comes from `--workers`); even if the run
  YAML says `executor: {kind: serial}`, collection mode still runs a process pool;
- `dataset.name` and `dataset.root_uri` are injected per dataset from the worklist;
- the output location is decided by `--output` plus the dataset's relative path on the source
  side; the `output_root` of the run YAML has no effect.

The same run YAML can therefore serve both single-dataset debugging and bulk processing: the
pipeline and filter configuration is shared, while in collection mode the CLI takes
precedence for the dataset and execution parameters.

### Output layout

`--output` is the mirror root and must be an absolute path. Each dataset's output strictly
preserves its relative path on the source side: for example, `train/pick_place/cam_top` in the
worklist is written to `/path/to/mirror-root/train/pick_place/cam_top`, without an extra `dfp`
or collection-name directory level. The degree of parallelism does not change this layout; each
dataset's output is directly its final result directory.

### Progress, success and failure

Every dataset runs in its own supervisor process, even with `--dataset-workers 1`. The
supervisor starts the dataset's process pool and reports the result: when a dataset triggers an
OOM kill or a native crash, it is that supervisor that dies, the index is recorded as failed,
and the other datasets continue. With a single supervisor, datasets are processed in worklist
order, and when nothing fails the `succeeded` lines form a contiguous prefix of the worklist.

Scheduling progress lines are flushed immediately:

| Line | Stream | Meaning |
| --- | --- | --- |
| `collection index=<N> started` | stdout | Processing of index N has started |
| `collection index=<N> succeeded` | stdout | index N succeeded. When the dataset is skipped because its results already exist, stdout also carries the line `results already up to date, skipping: <directory>` |
| `collection index=<N> failed: <reason>` | stderr | index N failed; the reason is redacted |
| `collection index=<N> cleanup: <explanation>` | stderr | index N has reported a successful result, but the supervisor did not exit in time and was cleaned up forcibly; it still counts as successful |
| `collection index=<N> cleanup failed: <reason>` | stderr | index N has ended, but its process group is still alive after SIGKILL; the dataset's own result is kept |
| `collection succeeded=<N> failed=<N> total=<N> failed_indices=<i,j,...>` | stdout | Final summary. `failed_indices` is in ascending order and empty when nothing failed |

Each dataset's own `dfp progress` lines still go to stderr and carry `dataset_index=`.

An ordinary failure of a single-dataset run, or of its supervisor, is a dataset-scoped failure
that affects only that dataset: the failed index prints one stderr line and the other datasets
continue; whenever such a failure occurs, the final exit code of `collection process` is `1`,
and there is no `error:` line. The following situations are likewise recorded only as the
result of that one index, with an explanation, and do not hold up the other datasets:

- the supervisor process cannot be started (for example a transient ENOMEM): the index is
  recorded as failed;
- the supervisor does not exit within 60 seconds after reporting its result: it is terminated
  forcibly. One that has reported a successful result still counts as successful; one that has
  reported a failed result, or no result, is recorded as failed, with the cleanup explanation
  appended after its own failure reason;
- the supervisor's process group is still alive after SIGKILL: the dataset's own result is kept
  (a success is still a success); if it is still alive at final cleanup, the exit code of the
  whole command is `1`.

An invalid result type or index that a supervisor sends back over inter-process communication,
or an interrupt received by the parent process, is a global failure: no new datasets are
dispatched, every active supervisor process group is cleaned up, and the command exits; the
remaining datasets are not run.

A failed final cleanup (some process group is still alive at the very end) does not swallow the
summary line: `collection scheduler backend close failed: <reason>` is printed to stderr first,
then the `succeeded=/failed=/total=/failed_indices=` summary line is printed as usual, and the
exit code is `1`, so the resume point always stays in the log.

### Interruption and recovery

| Signal | Behavior | Exit code |
| --- | --- | ---: |
| Ctrl-C (SIGINT) | Handled as a global failure: stop dispatching, clean up every supervisor, then exit, and print a traceback | `130` |
| SIGTERM | Likewise cleans up every supervisor before exiting; prints neither a traceback nor the summary line | `143` |

When the process is SIGKILLed by node preemption or a timeout, there is no final cleanup at
all, but scheduling progress lines are flushed immediately, so the log still shows which index
was the last to complete.

The collection mode has no separate checkpoint file, but each dataset's result directory is
itself the checkpoint: after an interruption, rerun the same command and every dataset that has
already written `manifest.json`, with an unchanged configuration, dataset counts and schema
version, is skipped directly by the [skip semantics](outputs.md#overwrite-skip-and---force); only the
parts that did not really finish are recomputed. Rerunning the whole worklist from the start
(without `--start-index`) is therefore safe and cheap. `--index` / `--start-index` exist to run
only part of the worklist, not to resume.

## Completion markers and reruns

Within a shard, `episodes.jsonl`, `events.jsonl` and `config.json` are written atomically
first. `_COMPLETE.json` is published last; it is the commit marker that makes the shard eligible
for aggregation, and it holds six fields: `shard_index`, `num_shards`, `episode_count`,
`dataset` (the dataset counts), `output_schema_version` and `created_at`. That is enough for
`aggregate` to make its [skip/error decisions](outputs.md#manifestjson), and it contains no
hashes of the result files. Note that the schema version key in the shard marker is
`output_schema_version`; it holds the same number as `schema_version` in the final
`manifest.json`, under a different key name.

Concurrent reruns of the same shard publish serially under a file lock. The old
`_COMPLETE.json` is removed before the new payload is written, so the aggregator never mistakes
a half-updated directory for a completed one.

## Incomplete aggregation

By default, any missing shard makes the command fail, with an `error:` line of the form
`missing 2 shard(s): shard_0003, shard_0007; rerun them, or pass --allow-incomplete`:

```bash
dfp aggregate --work WORK --output OUT
```

To review partial results, you can allow missing shards explicitly:

```bash
dfp aggregate --work WORK --output OUT --allow-incomplete
```

`--allow-incomplete` prints the list of missing shards to stdout
(`--allow-incomplete: N shard(s) absent, their episodes are omitted: shard_0003, ...`), which
leaves a record of which shards still need to be run. This line is printed before the
`--output` target is checked, so you see it first even when the command then skips or fails. In
the `manifest.json` of a partial aggregation `partition.complete` is `false`, and `summary.json`
is marked accordingly. Later, to run the remaining shards and aggregate a complete result, simply
add `--force` to overwrite the same `--output`: a changed `completed_shards` is judged
"inconsistent with the existing target", so without `--force` the command fails instead of
merging silently.

## Failure boundaries

DFP separates domain failures from infrastructure failures:

| Scope | Handling |
| --- | --- |
| A single filter raises an exception | The stage is marked `failed` and the other stages of the current group continue; later groups are recorded as `upstream_failed` and skipped |
| A single episode fails to load or evaluate | One `failed` episode row is written and the adjacent episodes continue |
| An ordinary parse error in a Parquet file | The episodes in that file are marked as failed |
| The data snapshot changes during the run | The whole run/shard is aborted and no completion marker is published (`manifest.json`/`_COMPLETE.json`). If the change is only detected while a filter is evaluating (for example when reading video), it is handled as "a single filter raises an exception" |
| Storage authentication error, worker crash | The whole shard is aborted |

These boundaries keep data quality problems auditable and prevent infrastructure errors from
being quietly downgraded to "bad data".

Episode-level failures do not change the exit code of `dfp run`: as long as the shard finishes
and is published, the exit code is `0`; the failure count is recorded in `failed` in
`summary.json` and in `failed=` in the progress lines. On k8s, a Job in which every episode
failed still shows as complete, so you need to check `summary.json`. `collection process` counts
such a dataset as successful. `dfp run-files` exits with `1` when there are `failed` episodes;
see [File queue and resume](file-queue.md#output-and-exit-codes).

Ctrl-C (SIGINT) interrupts any subcommand and prints an unredacted traceback, with exit code
`130`; `dfp run` and `dfp aggregate` do no cleanup when they receive SIGTERM, and the main
process is killed by the signal. For the exit codes of each subcommand, see the
[CLI reference](reference/cli.md#exit-codes).
