[English](architecture.md) | [简体中文](architecture.zh.md)

# Architecture

DAP consists of a shared controller layer and independent annotation nodes. The controller layer handles data planning, resource scheduling, result assembly and recovery; the nodes run model inference in their own Python environments. The input is a LeRobot v3 dataset, and the official results are written to a local directory or S3.

## Overall architecture and code responsibilities

| Module | Responsibility |
| --- | --- |
| `dap/cli.py`, `dap/config.py` | Accept commands, parse and validate the four kinds of YAML configuration |
| `dap/registry.py` | The declaration of each node: parameter defaults and validation, task shape, output layout, and the paths of the hooks inside the node package |
| `dap/lerobot/`, `dap/execution/plan.py` | Read the dataset metadata and generate the compute tasks and the file assembly relationships |
| `dap/media/` | Dataset-level adapters: exact row-to-frame projection, clock matching, video reading |
| `dap/execution/` | Manage workers through Ray, dispatch tasks, retry and record progress |
| `dap/runtime/` | Start the node process with the specified Python and manage initialization, requests and exit |
| `dap/annotations/<node>/` | The node's own model, preprocessing, inference and output semantics |
| `dap/storage/`, `dap/outputs/` | Input cache, result acceptance, file assembly and official delivery |

For deployment topologies and storage choices see the [Deployment Guide](deployment.md); for day-to-day monitoring and resuming see the [Operations Manual](operations.md).

A run first resolves the configuration into an execution plan, and workers then process the tasks in it. Each result is accepted and stored separately; once the conditions for file assembly are met, the official annotations are written. The input cache, the run state and the official results are managed separately.

The shared layer does not distinguish nodes by name. `NodeDefinition` uses attributes to describe how a node is scheduled and published (task kind, GPUs per worker, output namespace, the report suffix beside each video, and so on); differences that attributes cannot express, such as the file grouping of instance segmentation, the paired-file publication of calibration or the dataset metadata of each video node, point to implementations inside the node package through `module:function` paths. To add a node, register it in `registry.py` and implement these hooks; the shared layer needs no changes.

## Input planning

You provide one run YAML; it references the dataset and the environment, and the dataset in turn references the nodes. The data scope, the node algorithms, the deployment environment and the policy of this run are configured separately; for concrete examples see the [Configuration Reference](configuration.md).

`dap plan` reads the dataset metadata, maps episodes, cameras and source files to tasks, and saves the result as `plan.json`. The plan contains the resolved configuration, input version information, the compute tasks, and which results each official file depends on.

The plan contains no videos and no model weights. It stays unchanged during the run; `run`, `progress` and `publish` all use the same plan, and progress and artifacts are written to the state directory. After changing the input selection or the algorithm parameters, regenerate the plan instead of editing the checksum fields of the JSON by hand.

Tasks can be split by complete physical video, by episode × camera, or by joint multi-view episode. What the scheduler processes are these units of work, so you cannot take the number of units of work directly as the number of episodes. For the exact split see [Pipelines](pipelines.md#scheduling-dimensions).

The adapters that the dataset declares in `source` are passed down with the tasks: `row_mapping` is used by the exact-projection nodes, and `time_policy` by keyframe. When no adapter is declared, the planning stage checks that the number of numeric rows of each episode matches the number of video frames.

## Model allocation and runtime environments

A worker is a Ray actor: it keeps receiving work and starts the node's model process with the Python specified in the environment. The controller environment loads no model backends such as Torch; node initialization, annotation and resource release are done through `setup`, `annotate` and `close` respectively.

A worker can own one model, or the group of models that the node needs. Models are reused across consecutive tasks of the same worker; different workers each hold their own model process and do not share weights through one Python object. An individual node may organize several subprocesses by stage.

`resources.num_gpus` is the number of GPUs requested **per worker**, and `max_workers` is the upper limit of workers for that node. For example, 8 workers with 1 GPU each need up to 8 GPUs; 4 workers with 2 GPUs each likewise need up to 8 GPUs. Each worker must land on one host, and the CPUs, GPUs and runtime capability it requests must all be provided by that host; GPUs cannot be pooled across two machines.

Ray decides which GPU IDs are actually visible, and the model subprocess inherits this assignment. The environment configuration should not set `CUDA_VISIBLE_DEVICES` on its own. The optional `worker_capability` restricts workers to machines where the corresponding environment has been deployed.

## Scheduling policies and concurrency settings

The scheduler keeps a pending queue for each node. It first reuses completed results, then assigns the remaining tasks under the resource and concurrency limits; when a result arrives it reclaims the slot and keeps dispatching. By default several nodes can run interleaved, which does not mean their models are automatically chained into a sequence of dependencies.

| Parameter | Defined in | What it controls |
| --- | --- | --- |
| `resources.num_cpus` / `num_gpus` | node | CPUs / GPUs reserved for one worker |
| `max_workers` | node | How many workers can be created at most for that node |
| `max_in_flight_per_worker` | node | How many unfinished items of work one worker holds at the same time; default 1 |
| `execution.max_in_flight` | run | Upper limit of compute tasks that are not yet finished in the whole run |
| `execution.max_parallel_nodes` | run | How many kinds of nodes can run at the same time at most; when set to 1, they run one kind at a time |
| `execution.node_order` | run | The scheduling order of the nodes; must list all node IDs of this run |

**Example: one node, one GPU per worker.** The cluster provides 8 GPUs; the node sets `num_gpus: 1`, `max_workers: 8` and 1 in flight per worker, and the run sets `max_in_flight: 8`, so at most 8 items of work run at the same time. If the global in-flight limit is changed to 4, at most 4 items are dispatched even with 8 GPUs.

**Example: concurrency with a shared model.** With 3 in flight per worker, 4 workers hold at most 12 items of work; the limit of the run must be at least 12 so that it does not restrict this further. Raising the in-flight number does not add model replicas or GPU quota, and it does not mean the model receives a tensor batch at once. Episode nodes can overlap preparation and output, while calls to the shared model entry point are serialized; video file tasks require the limit to be 1. For the switch that controls overlapping execution see the [Configuration Reference](configuration.md#overlapping-episodes).

The actual concurrency is limited at the same time by the number of available tasks, host resources, the number of workers and the global in-flight limit. In a multi-node run these share the cluster budget; you should also reserve CPU and memory for data preparation, assembly and publication. The requested amount of resources by itself does not guarantee enough GPU memory or full GPU utilization.

## Result assembly and delivery

The worker stages the input, completes decoding, preprocessing and inference, and writes the result to a separate directory. After the result passes the structural, provenance and applicability checks, an acceptance record is saved; the CPU publication process then assembles the official files according to the dependencies in the plan.

Several computations may together make up one Parquet file. When one task finishes first, its result is kept; the file is assembled once the other tasks in the same group have finished. If one of them fails, the accepted results can still be reused, and the affected file group keeps waiting. Assembly can overlap with the inference of other tasks.

| Progress | Meaning |
| --- | --- |
| `accepted` | Number of units of work that are accepted and reusable |
| `published` | Number of units of work officially delivered |
| `pending_inference` | Number of units of work that still need computing |
| `pending_publication` | Computed but not delivered; includes tasks waiting for the results of the same group |
| `completed_episodes` | Number of episodes for which all applicable cameras and required results have been delivered |

The official output keeps delivery records; a consumer cannot conclude that the whole group is complete merely because one file has appeared. Files are written object by object, and an S3 directory has no atomic update guarantee as a whole; delivery success and model quality also need to be judged separately. For the form of the results of each node see [Output Contracts](output_contracts.md).

## Storage and run state

| Location | Content | Life cycle |
| --- | --- | --- |
| `plan.json` | Execution list and input identity | Kept for queries and resume |
| `environment.scratch.directory` | Download cache, temporary files for decoding and requests | Can use the local disk of the machine; prepared again when lost |
| `output.state_uri` | Accepted results, failure records, assembly and recovery state | Stored persistently; mounted jointly by all hosts |
| `output.root_uri` | Official annotations and delivery records | Local directory or S3, read by downstream consumers |

The input cache can be rebuilt; the state, where unpublished artifacts live, must not be cleaned up as if it were a cache. The state is stored on a file system; a multi-host run can use a shared mount, and storing the run state in S3 is not supported. When `state_uri` is not filled in, the state is located under scratch by default; for a multi-host run you should set a persistent directory explicitly.

Once an official file has been uploaded successfully and the upload receipt has been saved, the corresponding large local file is deleted immediately; once everything in the same group has been delivered, the inference segments used for assembly are deleted. Files that were not uploaded successfully and segments whose assembly is not yet finished stay on the local disk. Intermediate artifacts are not backed up to S3 again for the sake of cleanup. After a complete-video task is accepted, an accepted artifact already stands in for its segment checkpoints, and the duplicate copies are deleted right away.

The state keeps only the small metadata and result references that incremental assembly needs; progress numbers are not used as a basis for recovery. An incremental publication that is under way reuses earlier upload receipts and does not walk or read the delivered large files again.

For large files that have been cleaned up, the official output is authoritative. If the official file and the corresponding local cache are both missing, that unit of work must be computed again and does not count toward reusable coverage.

## Resume and result delivery

Resume is based on "accepted computed results" and "official delivery records". A failure or interruption never counts unfinished work as successful; the resume check validates the reusable results instead of only looking at whether files exist.

Decisions are made in a fixed order, **official output → local undelivered cache → recompute**:

| Official output | Local cache | Action |
| --- | --- | --- |
| The file and its necessary companion results are all present | Any | Skip the model, clean up local copies that can be confirmed as delivered |
| Incomplete | Usable computed artifacts exist | Only finish the assembly, the upload of missing files and the necessary metadata |
| Incomplete | Segment checkpoints supported by the node exist | Reuse the existing segments and compute only the missing part |
| Incomplete | No usable artifacts | Recompute that task |

The normal path checks file names, sizes, ETags and small output metadata. Progress counts never make a missing file count as complete, nor do they require downloading all completed videos locally.

### Resuming interrupted tasks

First make sure the old `run` has exited, and keep the original plan, state directory, code and model environments. Run in the controller environment:

```bash
# Show delivered results and local state without starting models
python -m dap.cli progress --plan my-deploy/plan.json

# After starting or connecting to the Ray cluster of the original configuration, finish the missing computations and publish
python -m dap.cli run --plan my-deploy/plan.json
```

`run` performs the resume check itself at startup and only fills in the missing tasks. To see the remaining work before GPUs are requested, check `pending_inference` from `progress` first.

### Finishing only assembly and publication

If inference is finished and only the files not yet written remain to be handled:

```bash
python -m dap.cli publish --plan my-deploy/plan.json
python -m dap.cli progress --plan my-deploy/plan.json
```

`publish` does not start Ray or models. If a file still lacks computed results, you need to go back to `run`; the publish command cannot produce the missing annotations.

### Scope of recovery and failure handling

| Point of interruption | How to recover |
| --- | --- |
| During input download or decoding | Prepare the necessary inputs again |
| Results not yet accepted | Rerun the task; reuse only internal checkpoints the node explicitly supports |
| Accepted, waiting for other tasks | Reuse the artifacts and only fill in the missing tasks |
| During assembly or upload | Continue processing the unfinished files according to the publication records |
| State directory lost | Check the delivered results; artifacts that were not published and are lost must be recomputed |

`max_attempts` controls the maximum number of attempts per task, and `task_timeout_seconds` limits the duration of one execution. `continue_on_error: true` lets the other tasks continue; failures are still recorded in `_failures/<plan_id>/` in the state, and the run returns a status that is not a full success.

Result delivery works per task and per file; there is no promise that every output can resume from the byte position where it was interrupted. When you change the model or the processing parameters, or widen the selection scope of existing files, generate a new plan and use a new output location; do not rewrite old plans or receipts to force reuse. Tasks with a different computation signature are not treated as results of the same computation.
