[English](README.md) | [简体中文](README.zh.md)

# Optical Flow

The node uses FreeFlow to compute the forward optical flow between adjacent frames within an episode and outputs a color video at the original resolution. Color represents direction and magnitude; the exact displacement cannot be recovered from it.

## Processing steps

Within each episode, the node computes optical flow for adjacent RGB frames, converts the displacement into a color visualization and encodes it as an H.264 video; frame pairs across episodes are not computed.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-flow
pyenv activate dap-flow
python -m pip install -r docs/deployment/optical_flow.txt
git clone https://github.com/msu-video-group/freeflow.git scratch/sources/freeflow
git -C scratch/sources/freeflow checkout 9f14da84ab45a2992d4f231f0dabe091ac955d45
python -m pip install --no-deps -e scratch/sources/freeflow
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.optical_flow.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

The target is Python 3.11 / CUDA with the pinned FreeFlow source and a local model snapshot; ffmpeg / ffprobe must support libx264.
For dependencies, see [requirements.txt](requirements.txt) and the [deployment snapshot](../../../docs/deployment/optical_flow.txt). Models are not downloaded implicitly at run time.

## Inputs and scheduling

Scheduling is by **physical video × camera**; selecting one episode processes its complete MP4. An episode must lie within a single physical video.
The first frame of each episode is a black zero-flow sentinel; frame pairs across episodes are not computed.

By default the node uses file tasks. If you need overlapping episodes, set `video_task_granularity: episode` and `max_in_flight_per_worker: 2`; the limit for file tasks is 1.

## Configuration

Set the following parameters in the [node YAML](../../../configs/nodes/optical_flow.yaml); the interpreter and model environment variables go in the environment configuration.

| Parameter | Meaning |
| --- | --- |
| `model` / `model_revision` | Local snapshot, or Hub repository and pinned version |
| `batch_size` | Inference batch |
| `flow_cap` | Displacement in source-image pixels that corresponds to maximum brightness; default 16 |
| `crf` | H.264 quality; default 23 |

## Output contract

`optical_flow/<dataset_key>/videos/observation.optical_flow.<camera>/…mp4`, plus five-index data, metadata and `.selection.json`.

The long side is scaled to 504 and the width and height are aligned to a 14-pixel grid; dx/dy are each converted to pixel units of the source width and height, then interpolated to the source resolution. The HSV hue comes from the direction, and the brightness is `sqrt(min(magnitude / flow_cap, 1))`.
Encoding uses H.264 medium with GOP 30; odd dimensions use yuv444p to avoid cropping the source picture. The lossy color video must not be read as numerical optical flow.

## Execution and recovery

The shared assembly processes at most 4 independent final videos concurrently; a single assembly call shares a cap of at most 4 concurrent full-decode verifications of segments / final videos, and each decode uses 4 threads. Segments are concatenated by copying their bitstreams in source time order, and the final video is published only after it passes the full verification.

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/test_optical_flow.py tests/test_flow_visualization.py tests/test_flow_optimization.py
```

For implementation details, see the [inference backend](backend.py), [encoding](encoding.py) and [task splitting](jobs.py).
