[English](tutorial.md) | [简体中文](tutorial.zh.md)

# End-to-end tutorial

This page starts from a dataset and goes through configuration, planning, execution, reading the results and resuming, then explains how to scale out to multiple GPUs, multiple nodes and multiple hosts. The example is based mainly on the depth node and adds the DINOv2 feature node at the end. Run all commands from the repository root in the controller environment; `my-deploy/` is the directory that holds the configurations for this run, so replace the example paths with your own locations.

## Prepare the data

DAP reads datasets in the LeRobot v3 layout. A minimal dataset looks like this:

```text
/path/to/datasets/my_task/schema=one/
├── meta/
│   ├── info.json                         # fps, feature list, data_path and video_path templates
│   ├── episodes/chunk-000/file-000.parquet  # Row count, data shards and video time range of each episode
│   └── tasks.parquet                     # Optional: task text
├── data/chunk-000/file-000.parquet       # Numeric data: state, action, timestamp and the five index columns
└── videos/
    └── observation.images.top_camera/chunk-000/file-000.mp4
```

`meta/info.json` contains at least `codebase_version: v3.0`, `fps`, `features`, `data_path` and `video_path`; the feature key of an RGB video has the form `observation.images.<camera name>` and its `dtype` is `video`. The data Parquet keeps the five index columns `timestamp`, `frame_index`, `episode_index`, `index` and `task_index`, and the output uses them to align with the source data.

Before you start, confirm three things:

1. In `meta/episodes`, the `length` of each episode matches the frame count of its video. Datasets whose videos were resampled separately need a declared adapter, see [Configuration Reference](configuration.md#mapping-rows-to-frames).
2. Nodes that need task text (DINOv2, CLIP) require `meta/tasks.parquet`.
3. The data location meets the modification time requirements in [Deployment Guide](deployment.md#local-path-requirements).

## Step 1: Copy the templates

`configs/` provides a set of commented templates. Copy them to your deployment directory and keep the relative location of the `nodes/` subdirectory:

```bash
mkdir -p my-deploy/nodes
cp configs/dataset.example.yaml configs/environment.example.yaml configs/run.example.yaml my-deploy/
cp configs/nodes/depth.yaml configs/nodes/dinov2.yaml my-deploy/nodes/
```

Each of the four file types answers one question:

| File | Question it answers |
| --- | --- |
| `dataset.yaml` | Where the data is, which episodes and cameras to select, and which nodes to run |
| `nodes/<node>.yaml` | Which model and which parameters to use, and how many resources each worker takes |
| `environment.yaml` | Which Python environment each node uses, where Ray is, and what the storage credentials are |
| `run.yaml` | Where the results are written, and how concurrency, retries and timeouts are set |

The reference relationships are `run → dataset → nodes` and `run → environment`. Relative paths are resolved relative to the file that contains them.

## Step 2: Fill in the dataset configuration

```yaml
schema_version: 1
name: my_task
format: lerobot_v3
source:
  root_uri: /path/to/datasets          # Data root: a local directory or an object storage prefix
  scan_uri: /path/to/datasets/my_task  # Datasets are looked up inside it; must be inside root_uri
  # storage: source                    # Fill in the profile name from environment when using S3
selection:
  episodes: [0, 1]                     # Try a run with two episodes first; omitted means all
  cameras: all                         # Or a list of RGB feature keys
  shard_policy: strict
nodes:
  - id: depth
    config: nodes/depth.yaml
```

For the first run, select only a few episodes and one camera, for example `cameras: [observation.images.top_camera]`, and open it up once you have confirmed that the flow works. When `episodes` is an empty list, no episode is selected; omitting the key means all.

There can be several datasets under `root_uri` (each subdirectory of the data root contains its own `meta/info.json`), and `scan_uri` limits the scope scanned this time. The `dataset_key` in the output path is the location of the dataset relative to the data root, for example `my_task/schema=one`.

## Step 3: Fill in the node configurations

The complete content of `configs/nodes/depth.yaml`:

```yaml
schema_version: 1
type: depth                 # Node type; determines the model and the scheduling mode
runtime: depth              # Name of the runtime in environment
resources:
  num_cpus: 4               # CPUs reserved for each worker
  num_gpus: 1               # GPUs reserved for each worker
max_workers: 8              # Maximum number of workers created for this node
max_in_flight_per_worker: 1 # Number of unfinished tasks one worker receives at the same time
video_task_granularity: file
params:
  model_revision: 8615eefb62f2db4f8d6ebaa59160086981672829   # Revision of the pinned DA3 weights
```

Only `type`, `runtime` and the required `params` are mandatory; the remaining parameters take the defaults in `dap/registry.py`, and a misspelled parameter name is rejected at parse time. Set `max_workers` to 1 for the first run. For the meaning of each parameter, see the node README and the template comments.

This example also runs DINOv2. Its four required parameters are the model and the VQ tokenizer, each with its pinned revision:

```yaml
# my-deploy/nodes/dinov2.yaml (excerpt)
params:
  model: facebook/dinov2-base                    # Hub repository id or a local directory
  model_revision: <40-character commit>
  patch_vq_model: EPFL-VILAB/4M_tokenizers_DINOv2-B14_8k_224-448
  patch_vq_revision: <40-character commit>
  sample_fps: 2.0                                # How many frames are sampled per second
  input_size: 448
  max_workers: 1
```

List both nodes in the dataset:

```yaml
nodes:
  - id: depth
    config: nodes/depth.yaml
  - id: dinov2
    config: nodes/dinov2.yaml
```

Each node type can appear only once in the same dataset configuration; to run the same node with different parameters, use another dataset and run configuration and specify a different output location.

## Step 4: Fill in the environment configuration

```yaml
schema_version: 1
ray:
  address: auto                       # Connect to a running Ray; on a single machine, run ray start first
scratch:
  directory: /var/tmp/dap             # Local staging directory of the worker
  max_task_bytes: 107374182400
  cache_bytes: 0                      # Upper limit of the local input cache; 0 means no caching
storage_profiles: {}                  # Leave empty when the data and the output are both in local directories
runtimes:
  depth:
    python: /opt/dap/envs/depth/bin/python   # Interpreter of the node environment
    working_dir: /path/to/data_annotation_pipeline
    identity: depth-da3-2026-10        # Environment identity: must be updated when dependencies or models change
    env:
      DA3_REPO: /path/to/Depth-Anything-3    # Environment variables this node needs
      DA3_MODEL_DIR: /path/to/ckpt/da3
  dinov2:
    python: /opt/dap/envs/features/bin/python
    working_dir: /path/to/data_annotation_pipeline
    identity: features-cu128-2026-10
    env:
      HF_HOME: /path/to/hf-cache
      PYTHONPATH: /path/to/ml-4m               # Source location of the 4M VQ tokenizer
```

Key points:

- `python` points to the interpreter of the node environment and `working_dir` to the repository path. The model process does not inherit the Python and dynamic library paths of the controller, so all dependencies must be in the node environment.
- `identity` takes part in the identity of each result. Update it when the locked dependencies or model assets change; otherwise old results are reused as the same computation.
- `env` holds the environment variables that the node README requires. You cannot override GPU visibility (`CUDA_VISIBLE_DEVICES` and similar) or Python path settings here; configuration parsing rejects them.
- When the data or the output is on S3, define a profile in `storage_profiles` and reference its name in `source.storage` of the dataset and `output.storage` of the run; the credentials themselves are not written into the YAML, see [Deployment Guide](deployment.md#storage-and-credentials).

## Step 5: Fill in the run configuration

```yaml
schema_version: 1
dataset: dataset.yaml
environment: environment.yaml
output:
  root_uri: /path/to/annotations/v1     # Official results; must not be inside the data source
  state_uri: /path/to/annotations/v1_state   # Accepted results and recovery state; must be a shared mount for multi-host runs
  delivery_workers: 1
  publication_workers: 4
execution:
  max_parallel_nodes: 1                  # Run one node type at a time on the first run, to make problems easier to locate
  node_order: [depth, dinov2]            # List all node instances of this run
  max_in_flight: 1                       # Allow only one unfinished task on the first run
  max_attempts: 1                        # Stop on failure, no automatic retry
  task_timeout_seconds: 86400
```

The top-level `selection` in `run.yaml` can override the selection in the dataset, which is handy for temporarily switching to another batch of episodes without touching the dataset file. When `state_uri` is not filled in, the state is located under `scratch.directory`; that directory may be cleaned up, so set a persistent location explicitly for official runs.

## Step 6: Preflight and plan

```bash
python scripts/check_environment.py my-deploy/run.yaml
python -m dap.cli plan my-deploy/run.yaml --output my-deploy/plan.json
# {"plan_id": "...", "tasks": 3, "path": "my-deploy/plan.json"}
```

`plan` only reads metadata and does not run any model. The plan it generates is the sole basis for the subsequent `run`, `progress` and `publish`: regenerate it after modifying any YAML, and when the file that `--output` points to already exists, it refuses to overwrite.

To keep its size down, the plan file folds repeated content into `shared` tables, which makes it inconvenient to read directly; use the script below to see what this run will actually process:

```bash
python - <<'PY'
import json
from dap.execution.serialization import expand_plan

plan = expand_plan(json.load(open("my-deploy/plan.json")))
print("Tasks:", len(plan["tasks"]))
for task in plan["tasks"]:
    episodes = [episode["episode_index"] for episode in task["episodes"]]
    print(f'{task["node"]:8s} {task["kind"]:14s} {task["camera"]:32s} episodes={episodes} '
          f'video={task.get("video_path")} selection={task.get("video_selection")}')
PY
```

The output looks like this:

```text
Tasks: 3
depth    video_file     observation.images.top_camera  episodes=[0, 1] video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=full
dinov2   episode_camera observation.images.top_camera  episodes=[0]     video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=selected
dinov2   episode_camera observation.images.top_camera  episodes=[1]     video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=selected
```

Note that depth has only one task: it is scheduled by complete physical video, the two episodes are in the same MP4, and selecting either one processes the whole file. `video_selection: full` means the output covers the complete video, and `selected` means only the selected range is written. For how tasks are actually divided, see [Pipelines](pipelines.md#scheduling-dimensions).

Common problems can be caught at this step: `Unknown episode selection` and `Unknown camera selection` mean the selection is written incorrectly; `physical video length differs from the data rows` means an episode-indexed node has run into a dataset whose rows and frames do not match, and an adapter needs to be declared.

## Step 7: Start Ray and run

For a single-machine run, first start a Ray dedicated to this run:

```bash
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

The standard output of `run` is the result JSON and the standard error is the log; saving them separately makes them easier to inspect. There is a model loading period before the model starts inferring; after that, lines such as `Accepted node=... unit=...` keep appearing in the log, indicating that another task has passed acceptance.

After the run finishes, look at the result:

```bash
cat my-deploy/result.json
# {"computed": 3, "reused": 0, "failed": 0, "status": "complete", "total_episodes": 2, ...}
```

| Field | Meaning |
| --- | --- |
| `computed` | Number of tasks newly computed and accepted in this run |
| `reused` | Number of tasks that reused existing results |
| `failed` | Number of failed tasks |
| `status` | `complete` or `partial` |
| `total_episodes`, `completed_episodes`, `pending_episodes` | Progress counted in episodes |
| `publications` | Publication status and revision of each node × dataset |

Exit code: 0 when everything is delivered, 1 when there are failures or unfinished tasks.

## Step 8: Check progress

During the run, you can check from another terminal:

```bash
python -m dap.cli progress --plan my-deploy/plan.json
python -m dap.cli progress --plan my-deploy/plan.json --episodes-output my-deploy/episodes.jsonl
```

```json
{"total": 3, "accepted": 3, "published": 3, "pending_inference": 0, "pending_publication": 0,
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0}
```

When `accepted` is greater than `published`, the results have been computed, but the required files are still waiting for tasks in the same group or for assembly. `--episodes-output` additionally saves a per-episode completion detail (JSONL); the file must not exist yet. For the meaning of the fields, see [CLI Reference](cli.md#progress).

## Step 9: Read the results

The official files are located under `output.root_uri` and organized as `<node>/<dataset_key>/...`. Depth is video and DINOv2 is Parquet:

```text
/path/to/annotations/v1/
├── depth/my_task/schema=one/
│   ├── videos/observation.depth.top_camera/chunk-000/file-000.mp4
│   ├── videos/observation.depth.top_camera/chunk-000/file-000.mp4.selection.json
│   ├── data/chunk-000/file-000.parquet
│   └── meta/info.json ...
└── dinov2/my_task/schema=one/
    ├── data/chunk-000/file-000.parquet
    └── meta/info.json
```

Read the DINOv2 features:

```bash
python - <<'PY'
import pyarrow.parquet as pq

table = pq.read_table("/path/to/annotations/v1/dinov2/my_task/schema=one/data/chunk-000/file-000.parquet")
column = "observation.dinov2.top_camera"
print(table.num_rows, "rows; rows with features:", sum(bool(value) for value in table[column].to_pylist()))
record = table[column][0].as_py()[0]        # A valid row is a single-element list; a row that was not sampled is an empty list
print("Global feature dimension:", len(record["global_feature"]), "| number of patch tokens:", len(record["patch_tokens"]))
PY
```

For how to read each node's output, and the meaning of units and empty values, see [Reading Outputs](reading_outputs.md).

## Step 10: Stop and resume

Stop a foreground run with Ctrl+C; when the dedicated local Ray is no longer needed, run `ray stop`. Keep `plan.json` and `state_uri`, and after restarting or connecting to Ray, resume with the same plan:

```bash
python -m dap.cli run --plan my-deploy/plan.json        # Only complete the missing computation and publication
python -m dap.cli publish --plan my-deploy/plan.json    # When inference is fully complete, only complete assembly and publication
```

When resuming, `reused` in `result.json` equals the number of reused tasks, and `computed` counts only the newly computed part. For finer-grained recovery scenarios, see [Operations Manual](operations.md#resume-and-result-delivery).

## Scaling to more resources

Once the flow is confirmed to work, adjust the concurrency to the size of your machines. The following is a typical setting for running the depth node on a machine with 8 GPUs:

```yaml
# nodes/depth.yaml
resources: {num_cpus: 4, num_gpus: 1}
max_workers: 8
max_in_flight_per_worker: 1
```

```yaml
# run.yaml
execution:
  max_parallel_nodes: 4          # Multiple node types can run interleaved
  max_in_flight: 16              # Number of unfinished tasks the whole run allows
  max_attempts: 2
```

`resources` is the amount requested **per worker**, and `max_workers` is the upper limit on the number of workers: 8 workers with 1 GPU each occupy at most 8 GPUs. The actual concurrency is also limited by the number of tasks, the host resources and the global `max_in_flight`. For the relationship between these parameters and examples, see [Architecture](architecture.md#scheduling-policies-and-concurrency-settings).

Nodes where the input preparation and result writing of the same episode can overlap while model calls stay serial can raise the utilization of a single GPU through `max_in_flight_per_worker`; video nodes must also set `video_task_granularity: episode`. For which nodes support this and how to set it, see [Configuration Reference](configuration.md#overlapping-episodes).

With multiple hosts, all hosts join the same Ray cluster, `ray.address` is set to the head node address, and `state_uri` is placed on a shared mount. For the preparation steps, see [Deployment Guide](deployment.md#multi-host-ray-cluster).

## Next steps

- Switch to another node: start from [Pipelines](pipelines.md) to reach the node README, and copy the corresponding node template.
- The rows and frames of the dataset do not correspond one to one: [Configuration Reference](configuration.md#mapping-rows-to-frames).
- Format and semantics of the results: [Reading Outputs](reading_outputs.md).
- A run fails: [FAQ and Troubleshooting](troubleshooting.md).
