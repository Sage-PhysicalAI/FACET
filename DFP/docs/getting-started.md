[English](getting-started.md) | [简体中文](getting-started.zh.md)

# Installation and first run

This page covers the shortest path: install DFP, check the configuration, and produce the final artifacts in one step.

## Requirements

- Python 3.10 or later;
- a LeRobot V3 dataset;
- the local directory that holds the dataset, or an S3 path (for the syntax, see [Configure a dataset](configuration.md)). When accessing S3, the credentials come from an **S3 credentials file** in INI format; its path is given by the environment variable `PETRELOSS_CONF` and defaults to `~/.petreloss.conf`. DFP does not use the AWS credential chain.

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DFP
python -m pip install -e .
```

For a development and test environment:

```bash
python -m pip install -e '.[dev]'
```

Only the FK consistency filter needs MuJoCo, and only when an MJCF robot model is used; it is an optional dependency. When it is missing, the related tests are skipped automatically and URDF models are not affected:

```bash
python -m pip install -e '.[dev,mjcf]'
```

The repository registers ten built-in filters. Sudden Change, Motionless Trim, Trend Alignment, Human Motion Trim and Extreme Value need only the core dependencies, and so does FK Consistency with a URDF model. The optional dependencies of the remaining filters are:

| Filter | Optional dependency | Description |
| --- | --- | --- |
| Video Quality | `diagnostics` | Decodes video frames and detects black frames, missing frames and motionless candidates |
| Instruction Consistency | `diagnostics` | Reads the first frame and hands it to an external VLM service to decide whether the image conflicts with the instruction |
| Video-State Consistency | `video-state` | Also needs PyTorch and other packages on top of the `diagnostics` dependencies, for robot projection and SAM3 segmentation |
| Episode Similarity | None | Only reads the artifacts of `dfp compute-similarity`; that command uses FAISS by default and needs `similarity` (not needed with `backend: exact`) |

```bash
python -m pip install -e '.[diagnostics]'   # Video Quality, Instruction Consistency
python -m pip install -e '.[video-state]'   # Video-State Consistency
python -m pip install -e '.[similarity]'    # default backend of dfp compute-similarity
```

For the complete workflow from installation to checking the artifacts, see [End-to-end example](tutorial.md).

## Prepare the data

If you already have a LeRobot V3 dataset, just confirm that its directory contains at least:

```text
my_dataset/
├── meta/
│   ├── info.json
│   └── episodes/**/*.parquet
└── data/**/*.parquet
```

You can also download a small public dataset for a smoke test:

```bash
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py   # downloads to datasets/ in the current directory by default
```

The script tries several public LeRobot dataset repositories in a fixed order and downloads the first one that meets two conditions: it has `meta/info.json`, and the major version of its `codebase_version` is 3. It downloads only `meta/*` and `data/*`, stores them under `<dest>/<repo name>`, and writes `dfp_sample_manifest.json` under `<dest>`, which records the selected `repo_id` and the local directory `path`. To skip the candidate list, specify the repository with `--repo-id`, for example `--repo-id lerobot/svla_so101_pickplace`. When the destination directory cannot be created (no write permission, for example), the script fails immediately without downloading. When a candidate fails to download (a network error, for example), the script prints one line, `<repo>: <error>`, to stderr and tries the next one; when all of them fail, it writes `no v3 candidate dataset available` to stderr and exits with code 1.

When `--dest` is omitted, the environment variable `DFP_DATA_ROOT` is used; when that variable is not set, the default is `datasets/` in the current directory (the repository `.gitignore` already ignores it). Run from the repository root, the command needs no arguments. The integration tests also read `dfp_sample_manifest.json` from the same location to locate the sample data.

DFP requires the major version parsed from `codebase_version` in `meta/info.json` to be `3`. The check is the
same as in LeRobot upstream (only the major version is compared after `packaging.version.parse`), so `v3.0`,
`3.0`, `v3` and `V3.0` are equivalent, while `v2.1`, `v4.0` and values that cannot be parsed are always rejected.

When the pipeline contains none of the media filters (Video Quality, Instruction Consistency, Video-State Consistency), the dataset does not need a video directory, and the script above does not download videos either. When the pipeline contains any of these filters, the dataset must include the video files; their locations are determined by the `video_path` template in `meta/info.json`.

## Choose a run configuration

The repository provides an example set that runs as is, made up of two files:

- `configs/runs/20260721_so101.yaml`: a run YAML for a six-dimensional joint space that configures the Motionless Trim, Sudden Change and Trend Alignment stages in one group;
- `configs/datasets/svla_so101_pickplace.yaml`: the matching dataset YAML. Its signal layout corresponds to the public sample dataset `lerobot/svla_so101_pickplace`: `observation.state` and `action` are both six-dimensional and have no orientation components, so there is no orientation group.

The repository also contains `configs/runs/example_synth.yaml`, an example for seven-dimensional synthetic data: dimensions 3–5 are the RPY orientation, which is converted from RPY into a continuous rotation vector. It describes the data layout of a synthetic fixture in the test suite; that synthetic dataset is neither released with the repository nor downloadable, so the file only illustrates the configuration structure and cannot be run as is.

`root_uri` in `configs/datasets/svla_so101_pickplace.yaml` is already `datasets/svla_so101_pickplace`, the default download directory, so nothing needs editing when the command above is run from the repository root; when the data lives elsewhere, change `root_uri` or override it on the command line as shown below. The `output_root` field in the run YAML is required, but where the artifacts are actually written is decided by `--output`/`--work` of `dfp run` below. Then check the resolved result:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
```

If you do not want to edit the YAML, you can override with a dotlist at the end of the command. A dotlist is an `a.b=value` argument at the end of the command line; it is applied after all YAML layers:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml \
  dataset.root_uri=/path/to/datasets/svla_so101_pickplace
```

The output lists the number of episodes, the FPS, the final dimension names and inferred roles of each signal, and the full merged configuration of each filter. `inspect` does not print `partition`, `executor`, `min_slice_frames` or `output_root`, and does not check the sharding parameters either.

Check how a specific episode is read:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml --episode 0
```

`--episode` takes an `episode_index` that actually exists in the dataset. Given an index that does not exist, `inspect` prints the configuration and then ends with a single line `error: ` (the error message is empty) and exit code 1.

!!! warning "Inspect first, then run"

    The `dims` in a filter configuration use the **final dimension indices after preprocessing**. Orientation normalization may turn a four-dimensional quaternion into a three-dimensional rotvec, so do not copy the raw feature indices directly.

## Run the filters

On a single machine with a single shard, `dfp run --output` does everything in one step and needs no separate `aggregate` call:

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs
```

`--output` requires `partition.num_shards` in the run YAML to be 1. On success, stdout prints:

```text
run complete: /path/to/outputs/<dataset>
```

`/path/to/outputs/<dataset>/` holds the final artifacts: the four files `episodes.jsonl`, `events.jsonl`,
`summary.json` and `manifest.json`, ready to be packaged and distributed as is. For sharding across
several machines, use `--work` together with `dfp aggregate` instead; see
[Running, sharding and aggregation](running.md).

### Exit codes and reruns

`dfp run`, `dfp inspect` and `dfp aggregate` share the exit codes below; for the other commands and for exit codes on interruption by a signal, see the [CLI reference](reference/cli.md):

| Exit code | Meaning | Output |
| --- | --- | --- |
| `0` | Success; also `0` when the run is skipped because the target is already up to date | stdout prints `run complete: <output directory>`; when skipping, it first prints `results already up to date, skipping: <output directory>` |
| `1` | Runtime error | stderr prints `error: <redacted error message>` |
| `2` | Command-line usage error, for example `--episode abc` | stderr prints the argparse usage message |

When the target directory already contains artifacts, DFP first compares the configuration, dataset counts and schema version: if they match, it skips; if they differ, it reports an error that names the specific field and finally prints the hint `use a different target path, or pass --force to overwrite`. `--force` overwrites unconditionally:

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs --force
```

The optional FK cleanup requires you to first prepare a local URDF, joint/EE signals and a mapping configuration for the target robot. To enable it, append a group at the end of `pipeline` in the run YAML:

```yaml
pipeline:
  # ... existing groups
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.example.yaml
```

FK does not run unless this group is declared. `configs/filters/fk_consistency.example.yaml` is a template
to be filled in for the target robot (model path, joint mapping, EE link, and so on) and cannot be run as
is; once it is filled in, save it under your own file name and reference that file in `config:`.

Then look at the summary:

```bash
cat /path/to/outputs/<dataset>/summary.json
```

`keep_segments` in `episodes.jsonl` is the final filtering contract. DFP does not compute training sample
start points; the training repository should generate the samplable start points independently within
each kept segment, based on its own prediction horizon, observation history and stride.

## Override parameters temporarily

OmegaConf dotlists are supported at the end of the command. Overrides are applied after all YAML layers:

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs \
  pipeline.trend_alignment.threshold=0.72 \
  pipeline.motionless.pre_roll=4
```

`pipeline.<stage>.<parameter>` is the supported form of a filter override; rewriting the order or membership of groups through a dotlist is not supported. For the complete routing rules, see [Configure a dataset](configuration.md).

Common overrides:

```bash
# Use the process pool
dfp run --config CONFIG --output OUT --executor pool --workers 8

# The first of two shards (sharded mode uses --work, not --output)
dfp run --config CONFIG --work WORK partition.num_shards=2 --shard-index 0

# Print a redacted traceback
dfp --debug run --config CONFIG --output OUT
```

Next: learn [how the configuration is layered](configuration.md), or go straight to [how filters combine](filters/index.md).
