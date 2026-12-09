[English](configuration.md) | [简体中文](configuration.zh.md)

# Configuration reference

One run is described by four kinds of YAML. Under `configs/` there is one commented template for each kind; copy it and modify it as needed. Paths are relative to the file that contains them, and URIs are used as is. A misspelled field name or an invalid value is rejected when the configuration is parsed.

| File | Template | Question it answers |
| --- | --- | --- |
| dataset | `configs/dataset.example.yaml` | Where the data is, how rows correspond to frames, which nodes run |
| node | `configs/nodes/<type>.yaml` | Which model and which parameters to use, how many resources each worker takes |
| environment | `configs/environment.example.yaml` | Which Python environments, which machines, which storage credentials |
| run | `configs/run.example.yaml` | Where the results are written, how concurrency, retries and timeouts are set |

The run references the dataset and the environment, and the dataset references the nodes. `selection` in the run is merged with the one in the dataset, and the run takes precedence.

## Dataset: data location and adapters

```yaml
schema_version: 1
name: my_dataset
format: lerobot_v3
source:
  root_uri: s3://your-bucket/datasets
  scan_uri: s3://your-bucket/datasets/my_dataset
  storage: source
selection:
  cameras: all
  shard_policy: strict
nodes:
  - id: depth
    config: nodes/depth.yaml
```

| Field | Meaning |
| --- | --- |
| `source.root_uri` | Data root; a local directory or an object storage prefix |
| `source.scan_uri` | The location in which the dataset is looked up; it must be inside `root_uri` and equals `root_uri` when omitted |
| `source.storage` | The name of an entry in `storage_profiles` in the environment; access is anonymous when omitted |
| `source.row_mapping` | Optional; exact row-to-frame projection, see below |
| `source.time_policy` | Optional; tolerant clock matching, see below |
| `source.episode_tables` | Optional; episode-level auxiliary tables, see below |
| `selection.episodes` | The episodes to annotate; omitted means all, and an empty list means no episode is selected |
| `selection.cameras` | `all` or a list of RGB feature keys |
| `selection.shard_policy` | `strict` keeps only the selected episodes; `expand_to_full_video` adds all episodes related to the selected videos |
| `nodes[].id` | Node instance name, a Python identifier; each kind of node can have only one instance |
| `nodes[].config` | Node file path |
| `node_overrides` | Optional; overrides node parameters by instance name |

`dataset_key` in the output path is the location of the dataset relative to the data root, for example `my_dataset/task_7/schema=one`. The dataset layout must be LeRobot v3: `meta/info.json`, `meta/episodes/*.parquet`, `data/` and `videos/`.

When `root_uri` is a local directory, a video is identified by "file size + modification time", which is checked once more when the task ends. The local directory must be on a file system whose modification times are stable. A mount that rewrites file timestamps when reading (for example some FUSE or S3 gateway mounts) makes long-running tasks fail at the final verification; in that case use an object storage address instead, or copy the required files to a local disk first.

### Mapping rows to frames

By default, numeric rows must correspond one to one to video frames: each row corresponds to one frame in the video of its episode, and `frame_index` is consecutive starting from 0. For datasets whose videos were resampled separately, or whose rows are duplicated or missing, declare one of the two adapters below according to the use. The column names of both are given in YAML; the code knows no specific dataset.

**`source.row_mapping`: exact projection.** Used by instance segmentation, DINOv2, CLIP and silhouette-fitting calibration to put per-frame results back onto the numeric rows.

| Field | Meaning |
| --- | --- |
| `version` | Adapter version. The `sync_version` in the schema metadata of the data Parquet and the `version` of every video sidecar must both equal it |
| `row.timestamp` | Data column: the integer source time of the row |
| `row.frame_index` | Data column: the source frame number of the row |
| `row.valid` | List of data columns: the row is usable when all of them are true |
| `sidecar.timestamp` | Sidecar column: the source time of the physical frame |
| `sidecar.frame_index` | Sidecar column: the index of the frame within the video file |
| `sidecar.status` | Sidecar column: the trust status of the entry |
| `sidecar.confirmed` | The `status` value that makes an entry trusted |
| `sidecar.fallback` | Optional: `{status, frame_index}`, serving only rows where at least one validity is false |

The sidecar is a `<video>.parquet` with the same name as the video, one row per physical frame, carrying the schema metadata `output_identity` (the `etag` and `size` of the video). Each row maps to exactly one physical frame through a trusted timestamp; the task fails when the mapping is missing or not unique.

**`source.time_policy`: clock matching.** Used only by the keyframe node to publish labels onto numeric frames. Each row is matched to the trusted sidecar frame with the smallest clock difference; the match is accepted only when the difference is less than `tolerance_ns` (or no greater than it when `inclusive: true`).

| Field | Meaning |
| --- | --- |
| `numeric_key` | Data column, the source time of the row; when omitted, only `fallback_keys` is used |
| `video_key` | Sidecar column, the source time of the frame |
| `unit` | `ns` or `s` |
| `tolerance_ns` | The largest clock difference for a match to be accepted |
| `statuses` | The sidecar `mapping_status` values that are trusted |
| `fallback_keys` | Data columns used when `numeric_key` is missing; all of them must exist |
| `inclusive` | Whether a match is accepted when the difference equals the threshold |

A numeric row that is not matched to a frame stays unlabeled; `keyframe.require_complete_coverage: true` can turn this into a failure.

**`source.episode_tables`: episode-level auxiliary tables.** List the Parquet directories inside the dataset that are sharded by episode (such as `meta/provenance`); like `meta/episodes`, they carry an `episode_index` column and are pinned to the task inputs. The columns of these tables become fields of the node path templates together with the columns of `meta/episodes`, for example the `calibration_json: .../{episode_uuid}.json` of the calibration node.

For complete configuration examples of common scenarios see the [End-to-End Tutorial](tutorial.md); for multi-host deployment, storage and capacity planning see the [Deployment Guide](deployment.md).

## Node: algorithm and per-worker resources

```yaml
schema_version: 1
type: depth
runtime: depth
resources: {num_cpus: 4, num_gpus: 1}
max_workers: 8
max_in_flight_per_worker: 1
video_task_granularity: file
params: {...}
```

| Field | Meaning |
| --- | --- |
| `type` | Node type, see [Pipelines](pipelines.md) |
| `runtime` | The name of an entry in `runtimes` in the environment |
| `resources` | CPUs and GPUs reserved for each worker |
| `max_workers` | Upper limit of workers for that node |
| `max_in_flight_per_worker` | Number of unfinished tasks one worker holds at the same time; default 1 |
| `video_task_granularity` | Video nodes only: `file` means one task processes a complete video; `episode` means one task processes one episode |
| `params` | Model parameters and output parameters; for the available names see the README of each node and `dap/registry.py` |

Each worker must land on one host; GPUs cannot be pooled across machines. The keyframe node needs at least 2 GPUs per worker (the first runs the segmentation model, the rest run the caption model), while the other nodes need 0 or 1.

### Overlapping episodes

When `max_in_flight_per_worker` is greater than 1, several episodes overlap within the same worker: their input preparation and result writing run in parallel, while model calls are serialized. A video node can use this only when `video_task_granularity: episode` is set as well; file tasks require the limit to be 1.

## Environment: machines and model environments

```yaml
schema_version: 1
ray: {address: auto}
scratch: {directory: /var/tmp/dap, max_task_bytes: 107374182400, cache_bytes: 536870912000}
storage_profiles:
  source: {credential_profile: annotation-source, region: us-east-1}
runtimes:
  depth: {...}
```

| Field | Meaning |
| --- | --- |
| `ray.address` | Ray cluster address |
| `scratch.directory` | Worker-local input staging and unpublished output; default `/tmp/dap` |
| `scratch.max_task_bytes` | Upper limit of task input that may be staged |
| `scratch.cache_bytes` | Upper limit of the local input cache; 0 means no caching |
| `storage_profiles` | Credential profiles and regions listed by name, for the dataset and the run to reference |
| `runtimes.<name>.python` | The interpreter of the node's model process |
| `runtimes.<name>.working_dir` | The working directory of the model process |
| `runtimes.<name>.identity` | Environment identity. It must be updated when pinned dependencies or model assets change, and it takes part in the identity of every result |
| `runtimes.<name>.env` | Environment variables passed to the model process; they cannot override GPU visibility or the Python path settings |
| `runtimes.<name>.worker_capability` | An optional Ray custom resource; only hosts that declare it run workers of that node |

The model process does not inherit the Python or the dynamic library paths of the controller. For credentials only the profile name is written; credentials themselves are not written into the YAML.

## Run: output and this run's execution policy

| Field | Meaning |
| --- | --- |
| `output.root_uri` | Location of the official results; must not be inside the data source |
| `output.state_uri` | Directory for accepted results and recovery state; must be a shared mount in a multi-host run |
| `output.storage` | The storage profile in the environment |
| `output.prefix_mapping` | Rewrites selected output prefixes to another location |
| `output.delivery_workers` | Number of parallel uploads at publication, from 1 to 16 |
| `output.publication_workers` | Number of datasets assembled at the same time, from 1 to 8 |
| `execution.node_order` | Node scheduling order; must list all node instances |
| `execution.max_parallel_nodes` | Upper limit of nodes running at the same time |
| `execution.max_in_flight` | Upper limit of unfinished compute tasks in the whole run |
| `execution.max_attempts` | Attempts per task; default 2 |
| `execution.task_timeout_seconds` | Time limit of a single task |
| `execution.progress_timeout_seconds` | Longest time without progress |
| `execution.continue_on_error` | When `true`, the remaining tasks continue after a task fails |

When `state_uri` is not filled in, the state is located under `scratch.directory`; for a multi-host run you should set a persistent directory explicitly. After changing the model, the parameters or the selection scope, use a new `root_uri` or a new subdirectory; do not mix results of different computations into the same location.

## Command reference

Run them from the repository root in the controller environment; after installation, `dap` and `python -m dap.cli` are the same entry point. For the output fields of each command, the details of `--episodes-output` and the exit codes see the [CLI Reference](cli.md).

| Command | Purpose |
| --- | --- |
| `list` | List the registered nodes |
| `plan CONFIG --output PLAN` | Read the configuration and metadata and generate the plan without running models |
| `run --plan PLAN` | Resume existing results, execute the missing tasks and publish |
| `progress --plan PLAN` | Show computation and delivery progress |
| `progress --plan PLAN --episodes-output FILE` | Also save the per-episode completion details as JSONL |
| `publish --plan PLAN` | Only finish assembly and publication, without starting Ray or models |
| `export CONFIG --node NODE --dataset KEY --destination DIR` | Export a published snapshot to a new local directory |

```bash
python -m dap.cli plan my/run.yaml --output my/plan.json
python -m dap.cli run --plan my/plan.json
python -m dap.cli progress --plan my/plan.json
```

The plan records the resolved configuration, input versions, compute tasks, and which results each official file depends on. It stays unchanged during the run; regenerate the plan after modifying the YAML or the executable code.
