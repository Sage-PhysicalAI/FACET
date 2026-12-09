[English](README.md) | [简体中文](README.zh.md)

# Edge · edges

The node uses the SAM ViT-B and SAUGE matched backends to extract edges and outputs a grayscale HEVC video that keeps the size and timeline of the original video.

## Processing steps

The node combines SAM and SAUGE to extract edges, fuses the predictions and applies a threshold, and outputs a grayscale HEVC video.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.10.16
pyenv virtualenv 3.10.16 dap-edge
pyenv activate dap-edge
EDGE_PYTHON="$(pyenv which python)" bash scripts/install_edge_env.sh
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.edge.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

Python 3.10 in a standalone environment that matches Torch / CUDA; Triton is required to run the fused operators. You can use the [installation script](../../../scripts/install_edge_env.sh).
The three assets `sam_ckpt`, `sauge_ckpt` and `matched_ckpt` and the SAUGE source are required; the [asset checklist](../../../docs/deployment/edge-assets.yaml) records the checksums.

## Inputs and scheduling

Scheduling is by **physical video × camera**. The inputs are RGB videos and episode spans; duplicated or missing value rows do not change the frame order of the complete video. Selecting one episode still includes the entire MP4 that contains it.

By default the node uses file tasks. If you need overlapping episodes, set `video_task_granularity: episode` and `max_in_flight_per_worker: 2`; the limit for file tasks is 1.

## Output contract

`edge/<dataset_key>/videos/observation.images.<camera>/…mp4`; the camera name and the source chunk/file path are preserved, and the necessary info / episodes and the selection mapping are published.

The model produces uint8 edge frames, which are encoded directly as HEVC / yuv420p; the official files are lossy grayscale visualizations. The metadata is tagged with `is_edge_map`. The source RGB, state/action and tasks tables are not copied.

## Execution and recovery

The shared assembly processes at most 4 independent final videos concurrently; a single assembly call shares a cap of at most 4 concurrent full-decode verifications of segments / final videos, and each decode uses 4 threads. Segments are concatenated by copying their bitstreams in source time order, and the final video is published only after it passes the full verification.

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/edge
```

For the parameters, see the [node YAML](../../../configs/nodes/edge.yaml); for implementation details, see [inference](inference.py) and [encoding](video.py).
