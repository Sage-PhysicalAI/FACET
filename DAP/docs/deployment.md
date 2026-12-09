[English](deployment.md) | [简体中文](deployment.zh.md)

# Deployment guide

A DAP deployment consists of four parts: the code, the controller environment, the node environments with their model assets, and the locations of data and output. This page explains how they are arranged on a single machine, on multiple hosts and in containers, and what to consider for storage, credentials and capacity planning. For installing the environments themselves, see [Installation](installation.md).

## Deployment forms

| Form | Use case | Ray | Extra preparation |
| --- | --- | --- | --- |
| Single machine | Trial runs, small batches, single-node validation | `ray start --head` on the local machine, `ray.address: auto` | None |
| Multi-host Ray cluster | Large volumes of data, several node types in parallel | A head node plus several worker nodes | The same paths on every host, a shared state directory, custom resources |
| Containers and schedulers | Shared clusters, GPUs requested on demand | Single-machine Ray started inside a container, or several containers networked together | Mounts, images, state directory |

All three forms use the same YAML; they differ only in `ray.address`, the location of `state_uri` and how `worker_capability` is used.

## Single machine

1. Prepare the controller environment and the environments and models of the nodes you need, following [Installation](installation.md).
2. Write the configuration: fill in `auto` for `ray.address` and leave `worker_capability` empty.
3. Once `python scripts/check_environment.py` and `dap plan` pass, start Ray and run:

   ```bash
   ray start --head --num-cpus=16 --num-gpus=8 --include-dashboard=false
   dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
   ```

`--num-cpus` and `--num-gpus` are the total amount of resources Ray can allocate; do not exceed what the machine actually has, and reserve a few CPUs for the controller and the system. When the Ray service that serves only this run is no longer in use, stop it with `ray stop`; do not run that command on a node that carries other workloads.

## Multi-host Ray cluster

### Paths and environments

All hosts must meet the following requirements:

- The repository checkout is at the **same absolute path** on all hosts, and the code version is identical. `run` checks that the code version of every task matches the plan.
- The environments of the nodes in use are at the same path, or are configured per host (see `worker_capability` below).
- The model assets are readable by every worker; models referenced from the Hub are available in each host's `HF_HOME`, or shared storage is used.
- `.aws/credentials` (or the file that `AWS_SHARED_CREDENTIALS_FILE` points to) exists on every host and is read-only.
- Clocks are synchronized between hosts; the Ray ports (by default 6379 and its dynamic port range) are reachable from one host to another.

The simplest approach is to put the repository, the environments and the models on read-only storage shared by all hosts, with identical paths and identical versions.

### Starting the cluster

Start Ray on the head node and note the address:

```bash
ray start --head --port=6379 --num-cpus=40 --num-gpus=8 --include-dashboard=false
# Once the Ray service has started, it prints the Node IP address and the address, for example 10.0.0.1:6379
```

On the remaining hosts, join the cluster and use `--resources` to declare which node environments are installed on the host:

```bash
# A host with only the depth and clip environments installed
ray start --address=10.0.0.1:6379 --num-cpus=40 --num-gpus=8 \
    --resources='{"runtime_depth": 1, "runtime_clip": 1}'
# A host with every node environment installed
ray start --address=10.0.0.1:6379 --num-cpus=40 --num-gpus=8 \
    --resources='{"runtime_depth": 1, "runtime_clip": 1, "runtime_dinov2": 1, "runtime_instance_segmentation": 1}'
```

The resource names are arbitrary identifiers; reference the same names in `runtimes.<name>.worker_capability` in the environment YAML:

```yaml
ray:
  address: 10.0.0.1:6379
runtimes:
  depth:
    worker_capability: runtime_depth
    # ...
  clip:
    worker_capability: runtime_clip
    # ...
```

A node without a declared `worker_capability` can be scheduled on any host that satisfies the CPU and GPU counts. Therefore omit it **only** when every host has that node's environment installed; otherwise a worker that lands on a machine without the environment fails when the model starts.

### State directory

In a multi-host run, `output.state_uri` must be on a shared filesystem that all hosts can see. Before requesting GPUs, `run` checks on every host that the contents of the state directory are identical, and fails if they are not:

```text
Execution state is not shared on this Ray host: ...; configure output.state_uri on a shared filesystem
```

When `state_uri` is not set, the state defaults to a location under `scratch.directory`, which is a machine-local directory, so a multi-host run must set it explicitly.

### Node placement on multiple hosts

All resources of one worker (CPU, GPU, `worker_capability`) must be satisfied by the same host; GPUs cannot be pooled across machines. Each worker of the keyframe node needs 2 GPUs, so it can only land on a host with at least 2 idle GPUs. For the GPU requirements of each node, see [Pipelines](pipelines.md).

## Containers and schedulers

DAP does not depend on a specific scheduler. Running in containers requires the following:

| Item | Requirement |
| --- | --- |
| Image | Contains the system libraries required by the node environments; the easiest option is an image that matches the dependency snapshot in each node's README |
| GPU | The number of GPUs visible in the container matches `ray start --num-gpus`; DAP uses the visibility assigned by Ray, so do not set `CUDA_VISIBLE_DEVICES` yourself |
| Mounts | Code, node environments, model assets, data, output and the state directory; the state directory must still exist after the container is recreated |
| Command | Start Ray inside the container, then run `dap run`; see the example below |
| Environment | Use an option such as `--no-env` to avoid inheriting the environment variables of the submitting side; write the variables you need into `env` in the environment YAML |

The entry script of a single-container job can be very short:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
export PATH=/opt/dap/controller/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH=/opt/dap/data_annotation_pipeline PYTHONNOUSERSITE=1
cd /opt/dap/data_annotation_pipeline
ray stop >/dev/null 2>&1 || true
ray start --head --num-gpus="${GPUS:-2}" --num-cpus=14 --include-dashboard=false --disable-usage-stats
trap 'ray stop >/dev/null 2>&1 || true' EXIT
dap plan "$JOB_DIR/run.yaml" --output "$JOB_DIR/plan.json"
dap run --plan "$JOB_DIR/plan.json" > "$JOB_DIR/result.json" 2> "$JOB_DIR/run.log"
```

When several containers are networked together, the scheduler provides the network between them: the first container acts as the Ray head node, and once the other containers have joined, one of them runs `dap run`. The job directory on shared storage holds `plan.json`, `result.json`, logs and state, which remain available after the containers exit.

> **Note**
> When submitting a job, do not put storage credentials on the command line or in the submission logs. Credentials are provided through a mounted file or the scheduler's secret mechanism; DAP only reads the profile name.
>
> Scheduler logs may contain the complete job specification (including mounted credentials). Before saving or forwarding job logs, confirm that they contain no sensitive information.

## Storage and credentials

### Locations and separation

| Location | Can be | Requirement |
| --- | --- | --- |
| Data source `source.root_uri` | Local directory, `file://`, `s3://bucket/prefix` | Used read-only |
| Official output `output.root_uri` | Local directory or `s3://` | Must not be inside the data source |
| State `output.state_uri` | Local or shared filesystem directory | Cannot be S3; must be persistent |
| Staging `scratch.directory` | Worker-local directory | Speed comes first; can be rebuilt |

The data root, output root and state root must not be identical to or contain one another; this is checked when the configuration is parsed. An output root that has only been used for some of the episodes can continue to take other episodes; when you change the model or parameters, or widen the selection of existing files, use a new output location.

### Local path requirements

When `root_uri` is a local directory, a source video is identified by "file size + modification time", which is checked once more when the task finishes. Local data must therefore be on a filesystem with stable modification times. Some network or FUSE mounts (certain object storage gateways, S3 FUSE) rewrite the timestamp on the storage side when a file is read, which makes long-running tasks fail the check at the end:

```text
Pinned source video changed while processing episode
```

In that case, access the data through its object storage address instead, or copy the required files to local disk first.

### S3 and S3-compatible storage

Define profiles in the environment YAML; the dataset and run files reference them by name:

```yaml
storage_profiles:
  source:
    credential_profile: annotation-source     # Profile name in ~/.aws/credentials
    region: us-east-1
    endpoint_url: https://s3.example.com      # Required for S3-compatible storage; can be omitted for native AWS
    addressing_style: path                    # Some compatible storage supports only the path style
  output:
    credential_profile: annotation-output
    region: us-east-1
    endpoint_url: https://s3.example.com
    addressing_style: path
  public:
    anonymous: true                          # Public read-only bucket: no credentials are used
```

By default the credentials file is `.aws/credentials` under the repository root, provided on each host separately; use the environment variable `AWS_SHARED_CREDENTIALS_FILE` to point to another location. Credentials are never written into any YAML.

Source objects on S3 are identified by ETag, size and version ID, so modification time is not an issue. Once an official file has been uploaded successfully and its receipt saved, the local copy is deleted immediately; the state directory keeps only small metadata and references.

## Capacity planning

### GPU and worker

`resources` is the amount requested for each worker, and `max_workers` is the upper limit on the number of workers:

| Node | GPU / worker | Typical `max_workers` (8-GPU machine) | GPU memory and notes |
| --- | ---: | ---: | --- |
| depth | 1 | 8 | Requires about 40 GiB of free GPU memory before the model is loaded |
| optical_flow | 1 | 8 | |
| normal | 1 | 4–8 | FLUX.2 base model; the first run includes compilation and autotuning overhead |
| edge | 1 | 8 | |
| dinov2, clip | 1 | 8 | Can share a machine with other nodes |
| instance_segmentation | 1 | 4–8 | The VLM and SAM use the same GPU one after the other |
| keyframe | 2 | 1–4 | TempSeg on the first GPU, Captioner on the others; with 2 GPUs the Captioner has an 80 GB GPU to itself, peak about 66 GiB |
| robot_camera_calibration | 1 | 8 | |

The GPU count is a quota request; it does not guarantee that GPU memory is sufficient or that the GPUs are fully loaded. `gpus_per_worker` is determined by the node type, and invalid values are rejected when the configuration is parsed (at least 2 for keyframe, 0 or 1 for the others).

### CPU, memory and disk

- **CPU**: reserve `num_cpus` for each worker (the template default is 4, 8 for keyframe); also reserve CPU for the controller's assembly and publication.
- **Memory**: nodes that load large models need ample host memory. The keyframe Captioner weights are about 106 GB (fp32 checkpoint, loaded as bf16); host memory of at least 128 GiB is recommended.
- **Local disk**: `scratch.directory` must hold the staged inputs and the unpublished output; `scratch.max_task_bytes` limits the maximum input of a single task. When output goes to S3, the local copy of an official file is deleted after delivery.

### Reference timings

The table below is an order-of-magnitude reference from one measured run: a single A100 80GB (2 for keyframe) and one episode with 458 frames, 640×480 and 3 cameras, including model loading time, with output to a local directory. Actual timings depend on resolution, frame rate, machine and storage; use it only to estimate scale.

| Node | Whole run | Notes |
| --- | ---: | --- |
| optical_flow | about 1 minute | |
| clip | about 0.5 minutes | |
| dinov2 | about 1 minute | 2 fps sampling |
| edge | about 2 minutes | |
| depth | about 4 minutes | |
| robot_camera_calibration | 1–4 minutes | Including SAM and geometric fitting |
| instance_segmentation | about 10 minutes | 2 cameras; VLM inventory and SAM tracking |
| normal | about 13 minutes | Including compilation and autotuning on the first run |
| keyframe | about 5 minutes of model loading, about 1 minute of inference | 3 viewpoints; the Captioner loads 109 GB from network storage |

Inference and optimization on the GPU may produce small numerical differences between repeated runs (for example depth quantization codes differing by 1–2 levels, or the third decimal place of a pose); this is normal. DAP currently provides no determinism switch; if you need byte-for-byte comparable results, evaluate the determinism settings of the model and the CUDA operators in the node environment yourself.

## Security

- Credentials exist only in the host environment (credentials file, environment variables or the scheduler's secret mechanism); keys never appear in YAML, plan files or logs.
- Model assets and environment directories only need to be readable by workers; the data source is read-only.
- Do not put `state_uri` or the output directory inside the data source; DAP rejects this when the configuration is parsed.

## Next steps

- Day-to-day monitoring, resuming and cleanup: [Operations Manual](operations.md).
- How resources and concurrency parameters relate: [Architecture](architecture.md#scheduling-policies-and-concurrency-settings).
