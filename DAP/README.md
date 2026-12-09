[English](README.md) | [简体中文](README.zh.md)

# Data Annotation Pipeline

An automatic annotation tool for **LeRobot v3 robot datasets**. It describes the data location, model environments and run policies in YAML, uses Ray to execute the work in batches on a single machine or on multiple hosts, and produces annotation videos or Parquet files that correspond frame by frame to the source data.

The repository is not tied to any dataset. All differences related to datasets and robots are written in the configuration: the column names and clock mapping of the dataset, the algorithm parameters of the nodes, and the interpreter and model paths on the machine. The shared layer only reads data, allocates resources, tracks progress and writes results; each node is responsible for model loading, inference and its own output format.

- **Independent model environments**: each node uses its own Python and model dependencies; the controller environment only schedules.
- **Declarative data adaptation**: the correspondence between numeric rows and video frames, episode-level auxiliary tables and path templates are all declared in the dataset YAML.
- **Preserved data correspondence**: videos and numeric data are read according to the metadata, and annotations correspond one to one to the source episodes, frames and files.
- **Resume and result delivery**: accepted results are stored separately, a resumed run only fills in the missing computations, and once the results are complete they are assembled and published to a local directory or S3.
- **Single machine or multi-host**: the same configuration can be tried out on one GPU and also scales to a Ray cluster of several hosts.

## Nodes

| Node | Models used | What it produces |
| --- | --- | --- |
| [depth](dap/annotations/depth/README.md) | Depth Anything 3 | Depth videos |
| [optical_flow](dap/annotations/optical_flow/README.md) | FreeFlow | Optical flow visualization videos |
| [normal](dap/annotations/normal/README.md) | TransNormal-2 + FLUX | Surface normal videos |
| [edge](dap/annotations/edge/README.md) | SAM + SAUGE | Edge videos |
| [dinov2](dap/annotations/dinov2/README.md) | DINOv2 + 4M VQ | Image features and discrete tokens |
| [clip](dap/annotations/clip/README.md) | CLIP + 4M VQ | Image features and discrete tokens |
| [instance_segmentation](dap/annotations/instance_segmentation/README.md) | Qwen3-VL + SAM 3.1 | Object segmentation, tracking and optional ReID |
| [keyframe](dap/annotations/keyframe/README.md) | Flora-TempSeg + Flora-Captioner | Subtask segmentation and text captions |
| [robot_camera_calibration](dap/annotations/robot_camera_calibration/README.md) | SAM 3.1 + geometric fitting | Camera extrinsics and end-effector projections |

For the environment, parameters and output fields of each node, see its README; for resources and scheduling dimensions, see [Pipelines](docs/pipelines.md).

## Quick start

In a dedicated Python 3.12 environment, install the main program from this directory (`DAP/`):

```bash
python -m pip install -e '.[controller]'
python -m dap.cli list
```

The controller environment handles scheduling; install the model environment of each node you need separately, as described in the node's README, and prepare the model source code and weights as described in [Installation](docs/installation.md). For S3 access, `.aws/credentials` under `DAP/` is read by default; you can also use `AWS_SHARED_CREDENTIALS_FILE` to point to another file. The YAML only holds the profile name, and credentials are not committed to the repository.

Start from the templates in `configs/`: copy `dataset.example.yaml`, `environment.example.yaml`, `run.example.yaml` and the `nodes/*.yaml` files you need, fill them in following the comments, then run:

```bash
python scripts/check_environment.py my-deploy/run.example.yaml   # Read-only preflight
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json
python -m dap.cli progress --plan my-deploy/plan.json
```

`plan` only reads the metadata and runs no model; `run` resumes existing results and executes the missing tasks; `progress` shows the computation and delivery progress. For the complete workflow, see [Quick Start](docs/getting_started.md) and the [End-to-End Tutorial](docs/tutorial.md).

## Documentation

The user documentation starts at [docs/README.md](docs/README.md). Every page also exists in Chinese; use the link at the top of each page to switch languages.

| Document | Content |
| --- | --- |
| [Quick Start](docs/getting_started.md) | A small sample run with the depth node |
| [Installation](docs/installation.md) | System requirements, controller and node environments, third-party sources, model assets |
| [End-to-End Tutorial](docs/tutorial.md) | The complete workflow from data to results, and scaling to multiple GPUs and nodes |
| [Configuration Reference](docs/configuration.md) | Fields of the four kinds of YAML, dataset adaptation declarations |
| [Pipelines](docs/pipelines.md) | Models, environments, resources and scheduling types of all nodes |
| [Architecture](docs/architecture.md) | From input planning to execution, assembly and resume |
| [CLI Reference](docs/cli.md) | Commands of `dap`, output fields and exit codes |
| [Output Contracts](docs/output_contracts.md) / [Reading Outputs](docs/reading_outputs.md) | Overview table of output paths and formats; per-node reading instructions and semantics |
| [Deployment Guide](docs/deployment.md) / [Operations Manual](docs/operations.md) | Single-machine and multi-host deployment, storage and capacity planning; monitoring, resuming, upgrades and tuning |
| [FAQ and Troubleshooting](docs/troubleshooting.md) | Common errors and questions |
| [Environments and Dependencies](docs/runtime_dependencies.md) | Third-party sources, patches, model assets and release acceptance |
| [Development Guide](docs/development.md) | Development environment, tests, adding nodes |

## Repository layout

```text
dap/                     Source code: the shared control layer and the nodes under dap/annotations/<node>/
configs/                 Commented templates of the four kinds of configuration
scripts/                 Third-party sources, model assets, environment preflight tools
third_party/ patches/    Pinned versions of upstream sources and this project's patches
assets/assets.yaml       Model asset manifest and checksums
docs/                    User documentation; docs/deployment/ holds dependency version snapshots
tests/                   pytest tests
```

## Environment requirements

Linux, an NVIDIA GPU with its driver, ffmpeg / ffprobe, and Git. The controller uses Python 3.12; for the Python and dependency versions of each node, see its README. For installation steps and offline deployment, see [Installation](docs/installation.md); for multi-host and container environments, see [Deployment Guide](docs/deployment.md).

## Development and testing

```bash
python -m pip install -e '.[controller,test]'
python -m pytest -q tests
```

The regular tests require no GPU or model. For code conventions, how to add a node and the documentation rules, see [Development Guide](docs/development.md); for repository-wide engineering rules, see [AGENTS.md](AGENTS.md).
