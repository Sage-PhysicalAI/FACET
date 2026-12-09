[English](cli.md) | [简体中文](cli.zh.md)

# CLI reference

After installation, `dap` and `python -m dap.cli` are the same entry point; run them from the repository root in the controller environment.

```text
dap list
dap plan CONFIG --output PLAN
dap run --plan PLAN
dap progress --plan PLAN [--episodes-output FILE]
dap publish --plan PLAN
dap export CONFIG --node NODE --dataset KEY [--revision REV] --destination DIR
```

All commands follow the same convention: the result JSON is written to standard output and logs to standard error. Redirect the two separately, for example `dap run --plan plan.json > result.json 2> run.log`.

The typical order of a run is `plan → run → progress`; `publish` is used, once inference is complete, to finish only the publication, and `export` is used to export a published snapshot to a new directory.

## list

List the registered node types.

```bash
dap list
```

```json
[{"name": "optical_flow", "schema_version": "1", "work_kind": "video_file"}, ...]
```

| Field | Meaning |
| --- | --- |
| `name` | Node type, written to `type` in the node YAML |
| `schema_version` | Version of the node's output contract |
| `work_kind` | `video_file` is scheduled by physical video; `episode_camera` by episode × camera or episode |

## plan

Read the configuration and the dataset metadata and generate the execution plan. It runs no models and occupies no GPUs.

```bash
dap plan my-deploy/run.yaml --output my-deploy/plan.json
```

```json
{"plan_id": "…", "tasks": 3, "path": "my-deploy/plan.json"}
```

| Argument | Description |
| --- | --- |
| `CONFIG` | Path of the run YAML |
| `--output PLAN` | Output path of the plan; an existing file is not overwritten, so delete it or use another name first |

The plan records the resolved configuration, the input identity of each task (file name, size, ETag), the computation signature, and which tasks each official file depends on. It is the common input of `run`, `progress` and `publish` and stays unchanged during the run. It must be regenerated after any YAML or executable code is modified; `run` rejects a plan that does not match the current code version.

The `plan` stage checks configuration values, the dataset selection scope, and, when no adapter is declared, whether the number of rows of each episode matches the number of video frames. It does not verify that a model can load or that the inference is correct.

## run

Execute the plan: first resume existing results, then execute the missing tasks, and finally assemble and publish.

```bash
dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

Example result:

```json
{"plan_id": "…", "computed": 3, "reused": 0, "failed": 0, "status": "complete",
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0,
 "publications": [{"status": "published", "revision": "…", "published_units": 3, "accepted_units": 3}]}
```

| Field | Meaning |
| --- | --- |
| `plan_id` | The plan executed this time |
| `computed` | Number of tasks newly computed and accepted in this run |
| `reused` | Number of tasks that reused existing accepted results |
| `failed` | Number of failed tasks |
| `status` | `complete`: everything delivered; `partial`: there are failures or episodes not complete |
| `total_episodes`, `completed_episodes`, `pending_episodes` | Progress counted in episodes; an episode counts as complete only after all its applicable results are delivered |
| `publications` | Publication result of each node × dataset: `status`, `revision`, `published_units`, `accepted_units` |
| `failure_report_prefix` | Appears only with `execution.continue_on_error: true`; points to the failure record directory in the state |

Behavior at startup:

- Fails immediately when the code version does not match the plan: `Executable code changed since planning; build a new plan`.
- The resume check decides whether each task needs computing in the order "official output → local undelivered cache → recompute", see [Architecture](architecture.md#resume-and-result-delivery).
- When new inference is needed, verifies the third-party sources and patches of the selected nodes before requesting GPUs, and confirms that every Ray host sees the same state directory.
- Connects to an already started Ray when `ray.address` is `auto`; a single-machine run needs `ray start --head` first, see [Quick Start](getting_started.md#4-start-ray-and-run).

Stop a foreground run with Ctrl+C; accepted results are kept, and you can resume with the same plan.

## progress

Show computation and delivery progress without starting Ray or models.

```bash
dap progress --plan my-deploy/plan.json
dap progress --plan my-deploy/plan.json --episodes-output my-deploy/episodes.jsonl
```

```json
{"total": 3, "accepted": 3, "published": 3, "pending_inference": 0, "pending_publication": 0,
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0}
```

| Field | Meaning |
| --- | --- |
| `total` | Total number of tasks in the plan |
| `accepted` | Number of tasks that are accepted and reusable |
| `published` | Number of tasks whose required official files have been delivered |
| `pending_inference` | Number of tasks that still need computing: `total - accepted` |
| `pending_publication` | Number of tasks computed but not delivered, including tasks waiting for the results of the same group |
| `total_episodes`, `completed_episodes`, `pending_episodes` | Progress counted in episodes |
| `total_videos`, `completed_videos`, `pending_videos` | Appear only when the plan contains video tasks; counted by physical video × camera |
| `updated_at`, `progress_source` | Appear only when a snapshot recorded during the run is returned; `progress_source` is `delivery-checkpoints` |

Without `--episodes-output`, if `run` has recorded a progress snapshot, the latest snapshot is returned directly; otherwise the progress is computed live from the delivery records. With `--episodes-output`, it is always computed live, and the per-episode details are written to the specified file (which must not exist):

```json
{"node_id": "depth", "dataset_key": "my_task/schema=one", "episode_index": 0,
 "source_dataset": "/path/to/datasets/my_task/schema=one",
 "cameras": ["observation.images.top_camera"], "status": "complete"}
```

A `status` of `complete` means all tasks of that episode under that node have been delivered; otherwise it is `pending`.

## publish

Only assemble and publish, without starting Ray or loading models. Use it when inference is complete but files have not been written yet, for example after an interrupted upload.

```bash
dap publish --plan my-deploy/plan.json
```

The result format is the same as `run`. If tasks still lack computed results, the command fails with the message:

```text
Inference cache is incomplete; run the missing tasks before publication
```

In this case use `dap run` instead. `publish` cannot produce the missing annotations.

## export

Export one published snapshot of a node × dataset to a new local directory, for inspection or distribution.

```bash
dap export my-deploy/run.yaml --node depth --dataset my_task/schema=one --destination /path/to/export-depth
# {"files": 12}
```

| Argument | Description |
| --- | --- |
| `CONFIG` | The run YAML, used to locate the output location |
| `--node` | Node type |
| `--dataset` | The `dataset_key`, the location of the dataset relative to the data root |
| `--revision` | Snapshot revision; default `current` (the version currently delivered) |
| `--destination` | The new local directory; it must not exist |

The export directory contains all official files of the snapshot and one `_revision.json`. Before reading, confirm that the revision of the snapshot matches the delivery records; see [Output Contracts](output_contracts.md#completion-and-compatibility).

## Exit codes and logs

| Exit code | Meaning |
| --- | --- |
| 0 | The command completed; for `run` and `publish`, everything is delivered |
| 1 | An error; for `run` and `publish`, there are failed tasks or episodes not complete |
| 2 | Invalid command-line arguments |

Logs are written to standard error through loguru: `DEBUG` for diagnostic details, `INFO` for milestones (task dispatch, acceptance, publication), and `ERROR` for handled failures. Log lines of Ray workers carry a `(Worker pid=…)` prefix. When troubleshooting, filter the logs of a single task by `unit=` or `unit_id`.
