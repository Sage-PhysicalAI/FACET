[English](README.md) | [简体中文](README.zh.md)

# Data Filter Pipeline

`dfp` is a deterministic data filtering pipeline for **LeRobot v3 datasets**. It reads datasets from a local disk or S3, runs ordered groups of filters, supports reproducible multi-process execution and multi-machine sharding, and publishes one clean result directory per dataset: episode-level keep/drop decisions, kept frame ranges that are independent of the training horizon, and audit data for review.

The repository is not tied to any dataset. Signal columns, storage paths and parameters are declared in YAML; the shared layer reads, schedules, resumes and writes results, while each filter owns its decision logic and output metrics.

- **Ten built-in filters**: sudden changes, motionless and human-motion trimming, state/action alignment, extreme values, FK consistency, instruction consistency, video quality, video-state consistency and episode deduplication.
- **Declarative configuration**: the run YAML references a dataset YAML and one YAML per filter; dotlist overrides on the command line are applied last; `dfp inspect` prints the fully resolved configuration and signal layout before a run.
- **Reproducible**: numeric filters are deterministic and external VLM responses are reused through a cache; the resolved configuration and the dataset counts are written into the result and compared field by field on a rerun.
- **From one machine to a cluster**: `dfp run --output` writes the final result in one step; multiple machines run shards that `dfp aggregate` merges; video filters on GPUs resume through the `dfp run-files` file queue.
- **Source data stays read-only**: DFP never modifies the original Parquet files or videos; results go to a separate output directory.

## Filters

| Filter | `type` | What it checks | Unit | Extra requirements |
| --- | --- | --- | --- | --- |
| [Sudden Change](docs/filters/sudden-change.md) | `SuddenChangeFilter` | Isolated spikes that break the local trend; only the flagged frames are removed | frame | — |
| [Motionless Trim](docs/filters/motionless.md) | `MotionlessTrimFilter` | Trims the stationary waiting frames at the head and tail of an episode, then removes the long static spans inside it | frame | — |
| [Human Motion Trim](docs/filters/human-motion.md) | `HumanMotionTrimFilter` | Locates the start of the manipulation from the hand motion at the beginning of an episode and trims what precedes it | frame | — |
| [Trend Alignment](docs/filters/trend-alignment.md) | `TrendAlignmentFilter` | Whether action and state agree in correlation, lag and motion direction | episode | — |
| [Extreme Value](docs/filters/extreme-value.md) | `ExtremeValueFilter` | Flags out-of-range intervals per dimension against dataset-wide q1/q99 | frame | statistics from `compute-quantiles` |
| [FK Consistency](docs/filters/fk-consistency.md) | `FKConsistencyFilter` | Compares the end-effector pose from forward kinematics with the logged pose | episode | `[mjcf]` for MJCF models |
| [Instruction Consistency](docs/filters/instruction-consistency.md) | `InstructionConsistencyFilter` | Uses a VLM to check that the first frame matches the task instruction | episode | `[diagnostics]`, a VLM service |
| [Video Quality](docs/filters/video-quality.md) | `VideoQualityFilter` | Black, static, missing-frame and undecodable video segments | frame | `[diagnostics]` |
| [Video-State Consistency](docs/filters/video-state-consistency.md) | `VideoStateConsistencyFilter` | Whether the projected robot model overlaps the instance segmentation in the video | episode | `[video-state]`, SAM3 weights |
| [Episode Similarity](docs/filters/episode-similarity.md) | `EpisodeSimilarityFilter` | Finds and drops duplicate episodes by global features | episode | `[similarity]`, statistics from `compute-similarity` |

Filters run in the order their groups are declared; the stages inside one group evaluate the same input independently and their frame-level keep regions are intersected at the end of the group. See [How filters combine](docs/filters/index.md) for the rules and each filter's page for its parameters, events and metrics.

## Quick start

Python 3.10 or newer is required. From this directory (`DFP/`), install into an isolated environment and download a small official dataset:

```bash
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py
```

This normally downloads `svla_so101_pickplace` into `datasets/` in the current directory. `configs/runs/20260721_so101.yaml` is the configuration that matches it (six-dimensional joint-space state/action); its `root_uri` already points at that directory, so nothing needs editing. Check the resolved configuration first, then run:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

`inspect` only reads metadata and runs no filter; on success `run` prints `run complete: outputs/so101/svla_so101_pickplace` to standard output. That directory is the final result and can be distributed as is:

```text
outputs/so101/svla_so101_pickplace/
├── episodes.jsonl   # decision, keep_segments and source locators of every episode
├── events.jsonl     # totally ordered diagnostic events
├── summary.json     # aggregate counts
└── manifest.json    # resolved configuration, dataset counts and completeness
```

`keep_segments` are half-open frame ranges that do not depend on the training horizon; the training side derives sample starts inside them from its own prediction horizon, observation history and stride.

To process your own dataset, copy a dataset YAML and a run YAML and fill in `root_uri`, `signals` and the filters to run. The complete flow is in [Installation and first run](docs/getting-started.md) and the [End-to-end example](docs/tutorial.md); sharding, the file queue and batch processing of dataset collections are in [Running, sharding and aggregation](docs/running.md).

## Documentation

The documentation is available in Simplified Chinese and English: use the links at the top of each page when reading the repository, or the language menu in the header on the documentation site. It starts at [docs/index.md](docs/index.md).

| Documentation | Content |
| --- | --- |
| [Installation and first run](docs/getting-started.md) | Requirements, sample data, the first run |
| [Configure a dataset](docs/configuration.md) / [Configuration fields](docs/reference/config.md) | Merge order of the YAML layers; every field, type and default |
| [Signal preprocessing](docs/signals.md) | Dimension selection, scaling, orientation normalization and role inference |
| [End-to-end example](docs/tutorial.md) | The complete flow from credentials and statistics to a multi-filter run and result validation |
| [Running, sharding and aggregation](docs/running.md) / [File queue and resume](docs/file-queue.md) | Single machine, shards, k8s, dataset collections; the GPU file queue |
| [Understanding the outputs](docs/outputs.md) / [Worked examples](docs/examples.md) | Every file and field of the result directory; decisions on synthetic data |
| [How filters combine](docs/filters/index.md) | Group and stage rules, status priority, the pages of all ten filters |
| [Global quantile statistics](docs/statistics/quantile-statistics.md) / [Episode features and similarity statistics](docs/statistics/episode-similarity.md) | The two statistics commands and their artifacts |
| [CLI reference](docs/reference/cli.md) | Every subcommand, flag, output line and exit code |
| [FK diagnostic videos](docs/diagnostics/fk-video.md) | Rendering comparison videos for FK results |
| [Implementing a new filter](docs/extending/new-filter.md) / [Development and tests](docs/extending/development.md) | Steps for a new filter; development environment, tests and the documentation site |
| [Self-hosting](docs/self-hosting.md) | Preview, build and container deployment of the documentation site |

Preview the documentation site locally:

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve
```

## Repository layout

```text
dfp/            source: cli, config, LeRobot reading and signal preprocessing, filters, runner, collection, statistics, diagnostics, storage
configs/        example dataset, filter, run and statistics configurations
scripts/        tools such as the sample dataset downloader and worklist splitting, plus the documentation site hook
docs/           user documentation and source directory of the MkDocs site (Chinese and English)
tests/          pytest: unit, integration and golden baseline
assets/robots/  robot model assets
Dockerfile.docs  compose.docs.yaml  deploy/   image and deployment configuration of the documentation site
```

## Requirements

Python 3.10 or newer. The core dependencies are only NumPy, PyArrow, OmegaConf, boto3/botocore, tqdm and packaging. Optional features are installed on demand:

| extra | Purpose |
| --- | --- |
| `download` | download the sample dataset |
| `mjcf` | MJCF robot models for FK (MuJoCo) |
| `diagnostics` | video-reading filters and FK diagnostic videos (PyAV, Pillow) |
| `video-state` | video-state consistency filter (PyTorch, Transformers, trimesh) |
| `similarity` | episode deduplication (faiss) |
| `docs` | documentation site |
| `dev` | pytest and black |

S3 access reads a local credentials file whose path is given by the `PETRELOSS_CONF` environment variable; credentials never go into YAML.

## Development and tests

```bash
python -m pip install -e '.[dev,mjcf,diagnostics,video-state,similarity,download]'
python -m pytest
```

The unit tests need no real data, GPU or network. The output-schema version contract, the golden baseline and the documentation rules are in [Development and tests](docs/extending/development.md).
