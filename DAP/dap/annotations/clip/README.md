[English](README.md) | [简体中文](README.zh.md)

# CLIP · visual features

Extract image features with CLIP ViT-B/16 and quantize the patch features into discrete tokens with the 4M VQ tokenizer. The output is Parquet saved per sampled row and is read the same way as DINOv2.

## Processing steps

Frames are sampled from each episode at the sampling rate, with the aspect ratio kept and the padding centered; the model outputs global features and patch tokens, and rows that are not sampled have no features.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-features
pyenv activate dap-features
python -m pip install -r dap/annotations/clip/requirements-cu128.txt
git clone https://github.com/apple/ml-4m.git scratch/sources/ml-4m
git -C scratch/sources/ml-4m checkout 6ab03b8d48fd62098e1c3fae8c2513a6e946338f
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.clip.python` in the environment YAML, set `working_dir` to the repository path, and specify the Hub cache with `env.HF_HOME`. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

The target is Python 3.11 / CUDA; the vision model and the VQ model are resolved from the Hub at pinned revisions into `HF_HOME`, or a local directory is used. For dependencies, see [requirements.txt](requirements.txt), the [cu128 snapshot](requirements-cu128.txt) and the [deployment snapshot](../../../docs/deployment/features.txt). DINOv2 can share this environment.

## Inputs and scheduling

LeRobot v3 RGB videos and `meta/tasks.parquet`. Scheduling is by **episode × camera**; each viewpoint of an episode is an independent task.

The node defaults to `max_in_flight_per_worker: 1`. For datasets whose numeric rows do not map one-to-one to video frames, declare `source.row_mapping` in the dataset YAML; the node runs inference on the declared physical frames and writes the results back to the numeric rows.

## Output contract

`clip/<dataset_key>/data/…parquet` and `meta/info.json`. The column name is `observation.clip.<camera>`; the five source indexes of the sampled rows are kept, and a missing camera feature is `[]`.

The ViT-B/16 projected CLS is FP16[512] **without L2 normalization**. A 448 input has 28×28 patches and 224 has 14×14; interpolating the position encoding does not add detail of the original image. Valid VQ codes are 0–8191; full padding is recorded as 8192, and `padding_codes` is kept. Do not mix it with the dimensions of DINOv2. The struct fields are defined in [records](../visual_features/records.py).

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model, the parameters or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/visual_features tests/dap/test_feature_publication.py
```

See the [node YAML](../../../configs/nodes/clip.yaml) for parameters; for implementation details, see the [model](model.py), [VQ](vq.py) and [config validation](config.py).
