[English](operations.md) | [简体中文](operations.zh.md)

# Operations manual

This page covers the work around a single run: what to watch while it runs, how to stop and resume, what to do after a failure, what can be cleaned up, how to upgrade code or models, and what to consider for performance and quality. The order in which resume decisions are made is described in [Architecture](architecture.md#resume-and-result-delivery); this page focuses on the operations.

## Life cycle of a run

```text
Prepare environments → write configuration → check_environment → plan → start Ray → run → (interrupted? → run / publish) → progress → read results
```

Keep a separate directory for each combination of "data selection × node parameters × output location", holding the four kinds of YAML, `plan.json`, `result.json`, the run logs and the progress output. Both resuming and troubleshooting start from this plan.

## Monitoring

### Progress

```bash
dap progress --plan my-deploy/plan.json
```

| Observation | Meaning | Action |
| --- | --- | --- |
| `pending_inference` keeps decreasing | Tasks are being computed normally | None |
| `accepted` grows while `published` does not | Results have been computed and are waiting for the other tasks in the same group or for assembly | Normal; if it stays unchanged for a long time, look at the publication thread in the logs |
| `pending_inference` unchanged for a long time | A task may be stuck in model loading, long-video inference or retries after a failure | Check the logs; the task fails once `task_timeout_seconds` expires |
| `pending_episodes` greater than 0 while `pending_inference` is 0 | Some results of an episode have not been delivered | Check `publications` and the failure records |

### Logs

`dap run` writes its logs to standard error. Key lines:

| Log line | Meaning |
| --- | --- |
| `Recovery selected_tasks=… accepted_receipts=…` | After the recovery check, the number of tasks selected for this run and the number of reusable accepted results |
| `Task staged node=… unit=… seconds=…` | The input has been staged and the model is about to run inference (`DEBUG` level) |
| `Task inferred node=… unit=… seconds=… artifacts=…` | Inference has finished; the number of artifacts produced (`DEBUG`) |
| `Accepted node=… dataset=… unit=… persist_seconds=… total_seconds=…` | The result is accepted and can be reused |
| `Incremental publication node=… status=published published_units=…` | Assembly and publication are complete |
| `Retrying node=… unit=… attempt=…` | A task failed and is about to be retried |
| `Episode/task failed; continuing …` | The task has used up its attempts; the remaining tasks continue because of `continue_on_error` |

Log lines of Ray workers start with `(Worker pid=…)`; the logs of the node model processes are forwarded here as well. When troubleshooting a single task, filter by `unit_id`. By default the logs go to the terminal; when you redirect them, keep the result JSON and the logs separate:

```bash
dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

### Result JSON

After a run finishes, `status` in `result.json` is `complete` or `partial`, `failed` is the number of failed tasks, and `publications` lists the publication status of each node × dataset. For the meaning of the fields, see [CLI Reference](cli.md#run).

## Stopping

- Stop a foreground `dap run` with **Ctrl+C**. The scheduler terminates the workers; accepted results are kept in the state directory.
- Use `ray stop` to stop a Ray instance that is dedicated to the single machine and no longer in use; do not run it on a node that carries other workloads.
- Do not delete the contents of `scratch.directory` or `state_uri` while a run is in progress.

After stopping, check the progress first to confirm what has been completed:

```bash
dap progress --plan my-deploy/plan.json
```

## Resume and result delivery

Keep the original plan, state directory, code and model environments. Choose the command according to the work that remains:

| Situation | Command | Needs Ray and GPU |
| --- | --- | --- |
| Tasks still need to be computed | `dap run --plan my-deploy/plan.json` | Yes |
| Inference is complete and only assembly or upload is missing | `dap publish --plan my-deploy/plan.json` | No |
| You only want to see what remains | `dap progress --plan my-deploy/plan.json` | No |

When it starts, `run` performs the recovery check itself and computes only the missing tasks; in `result.json`, `reused` is the number of reused results and `computed` the number of newly computed ones. If `pending_inference` is 0, `publish` is enough; `publish` fails on tasks whose computed results are missing and tells you to use `run` instead.

Recovery relies on accepted results and delivery records; it does not trust files that merely exist. A task whose official file and local cache are both missing is computed again and is not counted as a reusable result.

### Common recovery scenarios

| Where the run was interrupted | What to do |
| --- | --- |
| During input download or decoding | Just `run`; the input is prepared again |
| During inference, result not accepted | Just `run`; the task is computed again |
| Accepted, waiting for the other tasks in the group | Just `run`; only the missing tasks are filled in, then the results are assembled |
| During assembly or upload | `publish`, or just `run` |
| State directory lost | Official files that have been delivered remain valid; results not yet delivered must be recomputed, and `run` decides this itself |
| Code or configuration changed | Run `plan` again and use a new output location as the situation requires; see below |

## Handling failures

### Locating failed tasks

`Annotation failed after N attempts: <unit_id>` in the logs identifies the failed task; with `continue_on_error: true` enabled, every failed task leaves a record at `_failures/<plan_id>/<unit_id>.json` in the state directory, containing the number of attempts, the dataset, the episode and the error message, and the run continues without interruption. `failure_report_prefix` in `result.json` points to this directory.

### Common causes

| Cause | Symptom | Action |
| --- | --- | --- |
| Model environment problem | The worker fails immediately after starting; the logs contain `ImportError`, `undefined symbol` or a CUDA error | Go back to the node README to check the environment; run `check_environment.py` |
| Insufficient GPU memory | The logs contain `out of memory` | Reduce `max_workers` or the tasks running concurrently on the same GPU; check other processes on the machine |
| Input problem | The logs contain `Pinned source video changed`, or the frame count does not match | See [FAQ and Troubleshooting](troubleshooting.md) |
| Task timeout | The logs contain `Ray work exceeded deadline` | Confirm whether it is a long video or a first-time compilation; increase `task_timeout_seconds` if necessary |
| Publication failure | Inference was already `Accepted`, then an exception traceback appears | After fixing the cause, run `publish` to finish the publication; no new inference is needed |

`max_attempts` controls the number of attempts per task; the default is 2. After fixing the environment, just `run`; accepted tasks are not recomputed.

## Cleanup

| Location | Can it be deleted | Notes |
| --- | --- | --- |
| `scratch.directory` | Yes, when no run is in progress | Input cache and temporary files; prepared again if lost |
| `_units/` and video segment checkpoints in `state_uri` | Managed automatically by DAP | DAP deletes the corresponding large local files automatically once the official files are delivered |
| The rest of `state_uri` | Do not delete if you need to resume | Acceptance receipts, delivery records and recovery state are all kept here |
| `_dap_delivery/` in the output directory | Do not delete | The only proof of successful publication |
| `plan.json` | Do not delete if you need to resume or query progress | `run`, `progress` and `publish` all depend on it |

Once all results of a dataset have been officially delivered and you are sure that you will not resume, you can archive its state directory to free space; the delivery records in the official output are sufficient proof that publication is complete.

## Upgrading code or switching models

DAP uses two kinds of identity to prevent results from being reused incorrectly:

- **Code version**: `run` checks that the current code matches the plan; after modifying the execution code you must run `plan` again.
- **Computation signature**: computed from the node parameters, the `identity` of the runtime, environment variables and so on. After you change the model, parameters, dependencies or model assets, new tasks have a different signature from the old ones and are not treated as the same computation.

Recommended procedure:

1. After updating the code or environment, run `check_environment.py` again.
2. Run `plan` again. When you widen the selection of existing files (for example, adding other episodes of the same video), or change the model or parameters, use a **new output location**; do not mix the results of different computations into the same directory.
3. Keep the old plan and old state until you have confirmed that the new results are correct.

## Performance tuning

First confirm whether the GPUs are being used effectively, then adjust the parameters. For the meaning of each parameter, see [Architecture](architecture.md#scheduling-policies-and-concurrency-settings).

| Method | Parameter | Notes |
| --- | --- | --- |
| More workers | `max_workers` | Increases the number of occupied GPUs linearly; limited by the number of GPUs on the machine |
| Higher utilization per GPU | `max_in_flight_per_worker` | For episode nodes, input preparation overlaps with model calls while model calls remain serial; video nodes also need `video_task_granularity: episode` |
| Raising the global limit | `execution.max_in_flight` | Must be no less than `max_workers × max_in_flight_per_worker` of each node, otherwise it becomes a bottleneck |
| Interleaving several nodes | `execution.max_parallel_nodes` | When greater than 1, several node types run at the same time and share the cluster resource budget |
| Faster upload | `output.delivery_workers` | Number of parallel uploads during publication, 1–16 |
| Faster assembly | `output.publication_workers` | Number of datasets assembled at the same time, 1–8 |
| Fewer repeated reads | `scratch.cache_bytes` | Upper limit of the local input cache; effective when tasks from several cameras read the same video |

Other lessons from experience:

- Model loading time is amortized per worker. With few tasks you do not need several workers; with many tasks, more workers mean a smaller share of loading overhead.
- Compilation, autotuning and model download on the first run count towards the elapsed time (for example on the normal node); compare timings in the steady state after warm-up.
- Video nodes are scheduled by complete file: one long video is one task and cannot be parallelized within a single video by adding workers; choosing `video_task_granularity: episode` splits it by episode.
- Reserve CPU and memory for the controller's decoding, assembly and publication; do not assign all CPUs to workers.

## Quality checks

A successful delivery only means that the files were written according to the contract; it does not mean that the annotation quality meets your requirements. Each node provides its own quality or diagnostic information, which you should check as needed before downstream use:

| Node | Quality information | Location |
| --- | --- | --- |
| depth | Covered frame ranges, quantization range | `.selection.json` of each video; the depth range in `meta/info.json` |
| optical_flow | Saturated pixel ratio; `flow_cap` setting | The `flow.*` fields in `meta/info.json` |
| instance_segmentation | ReID audit and validation results | `instance_segmentation_reid/<R>/meta/reid/`, `meta/reid_validation/` |
| keyframe | Raw events, selection decisions, captioning time | `keyframe/<R>/review/` |
| robot_camera_calibration | Fitting quality and failure reason of each episode | `meta/qa.json`, `quality.json` in the diagnostic tree |

`completed_episodes` in the progress only counts delivered results; it does not assess quality. The first time you process a new dataset, run a small selection of episodes first and spot-check the visualizations before opening it up to the full set.

### Reproducibility

With the same inputs and parameters, the output of each node is structurally identical; inference and optimization on the GPU may show small numerical differences between repeated runs (such as depth quantization codes differing by 1–2 levels, or the third decimal place of a pose). DAP provides no determinism switch; when comparing two runs, allow for such differences instead of requiring byte-for-byte identity.
