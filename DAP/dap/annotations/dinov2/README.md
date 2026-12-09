[English](README.md) | [简体中文](README.zh.md)

# DINOv2 · visual features

Extract image features with DINOv2 ViT-B/14 and quantize the patch features into discrete tokens with the 4M VQ tokenizer. The output is Parquet saved per sampled row.

## Processing steps

Frames are sampled from each episode at the sampling rate, with the aspect ratio kept and the padding centered; the model outputs global features and patch tokens, and rows that are not sampled have no features.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-features
pyenv activate dap-features
python -m pip install -r dap/annotations/dinov2/requirements-cu128.txt
git clone https://github.com/apple/ml-4m.git scratch/sources/ml-4m
git -C scratch/sources/ml-4m checkout 6ab03b8d48fd62098e1c3fae8c2513a6e946338f
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.dinov2.python` in the environment YAML, set `working_dir` to the repository path, and specify the Hub cache with `env.HF_HOME`. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

The target is Python 3.11 / CUDA; the vision model and the VQ model are resolved from the Hub at pinned revisions into `HF_HOME`, or a local directory is used. For dependencies, see [requirements.txt](requirements.txt), the [cu128 snapshot](requirements-cu128.txt) and the [deployment snapshot](../../../docs/deployment/features.txt). CLIP can share this environment.

## Inputs and scheduling

LeRobot v3 RGB videos and `meta/tasks.parquet`. Scheduling is by **episode × camera**; each viewpoint of an episode is an independent task.

The node defaults to `max_in_flight_per_worker: 1`. For datasets whose numeric rows do not map one-to-one to video frames, declare `source.row_mapping` in the dataset YAML; the node runs inference on the declared physical frames and writes the results back to the numeric rows.

## Output contract

`dinov2/<dataset_key>/data/…parquet` and `meta/info.json`. The feature column is `observation.dinov2.<camera>`; a valid sample is a `list<struct>` of length 1.

The ViT-B/14 global feature is FP16[768]; a 448 input gives 32×32 patches and 224 gives 16×16. VQ codes are 0–8191; a patch that lies entirely in the padding is recorded as 8192, and its original code is kept in `padding_codes`.

The five source indexes `timestamp`, `frame_index`, `episode_index`, `index` and `task_index` keep their original values and are ordered by increasing `index`. The camera column is a non-null `list<struct>`: a single-element list when there is a result and `[]` when there is none; do not count `[]` as an extracted feature. The struct fields (model and VQ versions, scaling and padding dimensions, patch grid, timestamp) are defined in [records](../visual_features/records.py).

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model, the parameters or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/visual_features tests/dap/test_feature_publication.py
```

See the [node YAML](../../../configs/nodes/dinov2.yaml) for parameters; for implementation details, see the [model](model.py), [VQ](vq.py) and [config validation](config.py).
