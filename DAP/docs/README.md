[English](README.md) | [简体中文](README.zh.md)

# DAP user guide

Data Annotation Pipeline (DAP) is an automatic annotation tool for robot data. It reads LeRobot v3 datasets and, in isolated model environments, generates annotations that stay frame-aligned with the source videos for every episode: depth, surface normals, optical flow and edges as visual videos, image features and discrete tokens, instance segmentation and tracking, subtask segmentation with captions, and camera extrinsics with end-effector projections.

This page is the entry point of the documentation. If you are new to DAP, read the three "Get started" pages in order; afterwards use the "Reference" and "Operations" pages as needed.

The documentation is available in Simplified Chinese and English: use the links at the top of each page when reading the repository, or the language menu in the header on the documentation site; both open the current page in the other language.

## What DAP does

- **One configuration, many annotations.** Data location, model parameters, runtime environments and output location live in four kinds of YAML; the same data can run through several annotation nodes in sequence or in parallel.
- **An isolated environment per node.** Each model runs in its own Python environment while the controller only schedules; dependencies of different models never interfere.
- **Frame-aligned with the source.** Outputs keep the mapping between episodes, frames and source files. Datasets whose numeric rows do not correspond one to one to video frames declare the mapping in configuration, without code changes.
- **Resume and result delivery.** Every computed unit is accepted separately; after an interruption, rerunning the same plan only recomputes what is missing and finishes the pending delivery.
- **Single machine or cluster.** Scheduling goes through Ray, so the same configuration runs on one GPU for a trial and scales out to several hosts.

## What DAP does not do

- It does not convert raw recordings (ROS bags, image directories, proprietary archives) into LeRobot v3; conversion happens outside DAP.
- It does not train or fine-tune models; nodes use pinned model versions.
- It does not guarantee that every annotation meets a quality bar. Delivery, structural integrity and model quality are three different things; each node provides its own quality records, see [Reading Outputs](reading_outputs.md) and the [Operations Manual](operations.md#quality-checks).

## Documentation map

### Get started

| Page | Content | Audience |
| --- | --- | --- |
| [Quick Start](getting_started.md) | A small run with the depth node: environments, configuration, planning, execution, resume | Everyone, first use |
| [Installation](installation.md) | System requirements, controller environment, node environments, third-party sources, model assets, preflight | Engineers deploying environments |
| [End-to-End Tutorial](tutorial.md) | The complete path from a dataset to reading the results, and how to scale to more GPUs and nodes | Everyone |

### Concepts

| Page | Content |
| --- | --- |
| [Architecture](architecture.md) | Controller and node responsibilities, input planning, resources and concurrency, result delivery, recovery |
| [Pipelines](pipelines.md) | The nine annotation nodes: models, scheduling dimensions, input requirements and output locations |

### Reference

| Page | Content |
| --- | --- |
| [Configuration Reference](configuration.md) | Every field of the dataset, node, environment and run YAML; dataset adapter declarations |
| [CLI Reference](cli.md) | Arguments, output and exit codes of `dap list / plan / run / progress / publish / export` |
| [Output Contracts](output_contracts.md) | Output paths and formats; the meaning of `accepted` and `published` |
| [Reading Outputs](reading_outputs.md) | Per node: how to read the output, units and coordinate conventions, meaning of empty values |
| [Environments and Dependencies](runtime_dependencies.md) | Third-party sources and patches, dependency snapshots, release acceptance |

### Operations

| Page | Content |
| --- | --- |
| [Deployment Guide](deployment.md) | Single machine, multi-host Ray, containers; storage and credentials; capacity planning |
| [Operations Manual](operations.md) | Monitoring, stopping and resuming, cleanup, upgrades, tuning, quality checks |
| [FAQ and Troubleshooting](troubleshooting.md) | Causes and fixes of common errors, and frequent questions |

### Contributing

| Page | Content |
| --- | --- |
| [Development Guide](development.md) | Development environment, tests, adding an annotation node, documentation rules |

Model details, parameter meanings and output fields of each node are kept in the node's own README, reachable from [Pipelines](pipelines.md). The files under `docs/deployment/` are dependency snapshots and asset checklists of the node environments; their headers state what they are.

## Glossary

| Term | Meaning |
| --- | --- |
| dataset | One LeRobot v3 data root containing `meta/`, `data/` and `videos/` |
| episode | One recorded trajectory; the basic unit of selection, progress and most scheduling |
| camera | One viewpoint, corresponding to an RGB feature key of the dataset such as `observation.images.top_camera` |
| node | One annotation capability, for example depth, clip or keyframe; selected by `type` |
| runtime | The interpreter, working directory and environment variables used by a node's model process |
| worker | A Ray actor that holds one model process of the node and keeps processing tasks |
| plan | The execution list produced by `dap plan`: tasks, input identities, parameters and output dependencies |
| task | One unit of work in the plan, split by complete video, episode × camera or episode |
| `accepted` | The computed result has been accepted and can be reused when resuming |
| `published` | The official files required for that unit of work have been delivered |
| `dataset_key` | The location of the dataset relative to the data root; it appears in output paths |
| state | The directory holding accepted results, recovery state and delivery records; it must be persistent |
| scratch | The worker-local staging directory: input cache, decoding and unpublished artifacts |

## Conventions

- Commands run from the repository root in the controller environment unless stated otherwise.
- Paths in examples are placeholders such as `/path/to/...` and `s3://your-bucket/...`; replace them with your own locations.
- Command-line results are written to standard output as JSON and logs to standard error; keep the two separate when redirecting.
- Relative paths in YAML resolve against the file that contains them; URIs such as `s3://` are used as is.

## Getting help

For errors start with [FAQ and Troubleshooting](troubleshooting.md). To change or extend DAP read the [Development Guide](development.md); repository-wide engineering rules are in [AGENTS.md](../AGENTS.md).
