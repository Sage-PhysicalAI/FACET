[English](README.md) | [简体中文](README.zh.md)

# Normal · surface normals

The node uses TransNormal-2 and the FLUX base model to estimate surface normals and outputs an RGB visualization video in the OpenCV camera coordinate convention.

## Processing steps

The node estimates surface normals frame by frame for the RGB video, unifies the coordinate and orientation conventions, and then encodes the result as an RGB visualization video.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.10.16
pyenv virtualenv 3.10.16 dap-normal
pyenv activate dap-normal
python -m pip install -r docs/deployment/normal.txt
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.normal.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks; tasks automatically use the sub-environment set up here to load the model.

Python 3.10, Torch 2.5.1 / CUDA 12.4, Diffusers and a matching FlashAttention.
For the pinned dependencies, see [requirements.txt](requirements.txt); the FLUX and TransNormal weights and ffmpeg / ffprobe must be deployed beforehand. Upstream declarations are kept in the package's `third_party/`.

### Native compilation cache

Normal creates a separate worker-local temporary directory for each resident model and holds it until the model is closed. The caches of TorchInductor, Triton, CUDA and Torch extensions, as well as the compilation temporary files, use this directory and do not inherit the identically named cache settings on the shared data disk.

The default local root is `/tmp`. If the worker uses a dedicated NVMe temporary disk, set `DAP_NORMAL_CACHE_ROOT` in `runtimes.normal.env` to an absolute directory on that disk; the directory must be on a worker-local POSIX file system that supports loading native dynamic libraries, and it must not point to an S3 mount or a shared annotation directory. When a process is killed forcibly, Python cannot run its cleanup; the deployment side should reclaim its local temporary disk after the task container exits.

## Inputs and scheduling

Scheduling is by **physical video × camera**. Selecting an episode expands to the complete related video, preserving the source width and height, FPS, frame order and episode boundaries.

The Normal annotator reads only the width, height, FPS and available frame count from the source video container; it does not fully decode the source MP4 to count frames for every episode.
When the selected range is actually read, seeking, dimensions, FPS and missing frames are checked; the output segments obtain their frame count, dimensions, FPS, duration and per-frame keyframe information through one complete decode. Output verification uses 4 decoding threads.

The shared assembly processes at most 4 independent final videos at the same time and shares a cap of at most 4 concurrent decode verifications of segments / final videos, with 4 threads per decode. Segments that pass verification are concatenated by copying their bitstreams in source order, and the final video is still published only after full-decode verification.

By default the node uses file tasks. If you need overlapping episodes, set `video_task_granularity: episode` and `max_in_flight_per_worker: 2`; the limit for file tasks is 1.

## Output contract

`normal/<dataset_key>/<source video relative path>`, a per-video `.normal.json` and `_normal_run.json`; data / meta are not copied in addition.

The output is a lossy visualization of the normals, not an archive of floating-point vectors. The OpenCV axes are X to the right, Y down and Z forward; for the conversion from the model's axes and the color decoding, see [Coordinates and colors](#coordinates-and-colors). The per-video report records the source / output frame ranges, versions and actual timings.
The per-video `.normal.json` reports the following: `source_frames` is the frame count declared by the container, not a value measured by a complete decode; it is `null` when the container does not provide a frame count. `source_frames_method` is `container_nb_frames` or `unavailable`.
The first compilation and resolution changes may add startup cost and should be measured separately from steady-state inference.

## Coordinates and colors

The output uses OpenCV camera coordinates: X to the right, Y down, Z forward. The raw TransNormal-2 normals are first negated and normalized to unit length, and then their orientation is unified against the camera rays: if `dot(n, ray) > 0`, they are flipped so that the normals face the camera. A surface facing the camera is usually `(0, 0, -1)` at the image center.

Each component is mapped to RGB with `uint8(clip((n + 1) / 2 * 255, 0, 255))`. Color represents direction, not distance; the H.264 video cannot restore exact floating-point normals. To convert to world coordinates, multiply by the camera rotation matrix only, without adding the translation.

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/normal
```

For the parameters, see the [node YAML](../../../configs/nodes/normal.yaml); for implementation details, see the [geometry implementation](normal_ops.py) and [acceleration](acceleration.py).
