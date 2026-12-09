[English](README.md) | [简体中文](README.zh.md)

# Depth

The node uses Depth Anything 3 to estimate depth for RGB videos. The output is restored to the source resolution and then quantized into a 12-bit depth video; it is not an ordinary RGB visualization.

## Processing steps

The node runs DA3 temporal windows per episode, scale-aligns the window results and blends them across overlaps, then restores the source resolution and quantizes the depth into an HEVC video. The output keeps the correspondence with the source data.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-depth
pyenv activate dap-depth
python -m pip install -r docs/deployment/depth.txt
python -m pip install --no-deps -e third_party/Depth-Anything-3
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.depth.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

Python 3.11 / CUDA; the DA3 source and pinned weights; ffmpeg / ffprobe must support 12-bit libx265.
`DA3_REPO` points to the source and `DA3_MODEL_DIR` to the model. The backend runs a preflight check for about 40 GiB of free GPU memory; a single-GPU resource quota does not guarantee that enough GPU memory is available.
For dependencies, see [depth.txt](../../../docs/deployment/depth.txt) and the [asset checklist](../../../docs/deployment/depth-assets.yaml).

## Inputs and scheduling

The inputs are LeRobot v3 RGB, episode video spans and the source index. Scheduling is by **physical video × camera**; selecting one episode also includes the other episodes in the complete video that contains it.
The frame count of a physical video is independent of the number of value rows; inference runs per episode internally, and for episodes that cross files the adapter layer keeps the complete context.

By default the node uses file tasks. If you need overlapping episodes, set `video_task_granularity: episode` and `max_in_flight_per_worker: 2`; the limit for file tasks is 1.

## Configuration

Set the following parameters in the [node YAML](../../../configs/nodes/depth.yaml); the interpreter and model environment variables go in the environment configuration.

| Parameter | Meaning |
| --- | --- |
| `model_revision` | Identity of the pinned weights |
| Environment `DA3_*` | Source, model and backend options; see the environment template |

## Output contract

`depth/<dataset_key>/videos/observation.depth.<camera>/chunk-*/file-*.mp4`, plus the source five-index data, the necessary metadata and the video selection mapping.

DA3 runs 32-frame windows with 4-frame overlap blending on its native grid; the float32 depth in meters is first bilinearly resized back to the source width and height, then logarithmically quantized and losslessly encoded with HEVC. Depth values are not multiplied by the image scale factor, and the quantized codes are not interpolated.
Lossless encoding preserves the quantized code values, which does not mean there is no quantization error; read them according to the depth definition in the output metadata. Results are published only once the complete source video is covered.

During assembly, the full-decode frame-count check is kept for each segment and for the final MP4; at most 4 segments of the same video are verified concurrently and concatenated in the original order.

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/depth
```

For implementation details, see [backend](backend.py), [inference](inference.py) and [assembly](assembly.py). For the full meaning of the configuration fields, see the [Configuration Reference](../../../docs/configuration.md).
