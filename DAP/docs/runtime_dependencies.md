[English](runtime_dependencies.md) | [简体中文](runtime_dependencies.zh.md)

# Environments, dependencies and release verification

The project uses one controller environment and a separate Python environment for each node. The global environment can be Conda; the model environments use pyenv as described in each node README. No additional environment management service is needed.

## Installation order

For step-by-step instructions aimed at users, see the [installation guide](installation.md).

1. Start from a full source checkout and keep the Git submodule information; installing only the wheel does not bring the model sources, the weights or the host tools.
2. In the global environment, install with `python -m pip install -e '.[controller]'`. This environment handles Ray, input planning, storage and publishing; it does not install model dependencies.
3. In that environment, run `python scripts/setup_third_party.py`, then `python scripts/setup_third_party.py --check`. This step applies and verifies the official patches already in the repository.
4. Follow the README of each node you need to create a separate environment, and use that environment's interpreter to install the corresponding requirements and this project. Do not mix in the dependencies of other nodes or a `pip freeze` of the whole development machine.
5. Prepare the pinned model versions and the required licensed assets. In the environment YAML, fill in the interpreter path, the code directory, the required environment variables and the real `identity`.
6. Return to the global environment: check the environment first, then generate a small-sample plan, and request GPUs last.

```bash
# Global environment; replace with the actual configuration path.
python scripts/setup_third_party.py --check
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`check_environment.py` only checks the selected nodes: the actual sources and patches, the interpreter, imports of the required libraries, `pip check`, and the model and license file paths; for instance segmentation and silhouette-fitting calibration it also checks the separate SAM / VLM sub-environments. The report records the actual interpreter and dependency versions.

The planning stage validates the data selection and the source mapping; it is not a model validation. If you modify the execution code after generating the plan, you need to regenerate the plan.

## Node installation entry points

The README of each node is the concrete entry point for installing the environment and the model; this section only lists responsibilities, to avoid installing incompatible stacks into the same environment.

| Node | Python / installation entry point | Special dependencies |
| --- | --- | --- |
| Depth | 3.11; [README](../dap/annotations/depth/README.md) | Pinned DA3 sources, compatibility patches, DA3 weights, 12-bit libx265 |
| Normal | 3.10; [README](../dap/annotations/normal/README.md) | Pinned Torch/CUDA, Diffusers, FlashAttention with a matching ABI, FLUX / TransNormal weights |
| Edge | 3.10; [README](../dap/annotations/edge/README.md) | SAUGE sources and three weights; a separate Torch / CUDA stack |
| Optical Flow | 3.11; [README](../dap/annotations/optical_flow/README.md) | Pinned FreeFlow sources and a local model snapshot |
| DINOv2 / CLIP | Shared 3.11; [DINOv2](../dap/annotations/dinov2/README.md), [CLIP](../dap/annotations/clip/README.md) | Pinned ml-4m sources, the vision model and the VQ model; Hub cache location |
| Instance Segmentation | 3.12; [README](../dap/annotations/instance_segmentation/README.md) | Official SAM3 patches, SAM 3.1 / Qwen weights; `SAM3_PY` / `VLM_PY` specify the sub-environments |
| Keyframe | 3.12; [README](../dap/annotations/keyframe/README.md) | At least two GPUs, the complete pinned Flora runtime sources and models |
| Robot Camera Calibration | 3.12; [README](../dap/annotations/robot_camera_calibration/README.md) | Geometry environment, SAM sub-environment, nvdiffrast patch, assets of the robot model in use; `source_export` mode does not need SAM or fitting |

The host also needs Git, ffmpeg/ffprobe, the NVIDIA driver, and the tools required to compile native extensions. The Python requirements do not install drivers, video encoders, model weights or robot assets. The pip CUDA wheels, the driver and the encoder versions listed in the node READMEs must be verified separately.

## Source patches are explicit dependencies

`third_party/manifest.json` pins the upstream commit, the patch paths and the SHA-256, `patches/` stores the patches, and `setup_third_party.py` handles the reproducible installation and the read-only verification:

| Sources | Patches required by this project |
| --- | --- |
| DA3 | Checks that the xFormers extension matches the current Torch/Python/CUDA, to avoid importing an incompatible binary |
| SAM3 | Supports the grounding batch argument and the existing fixes to multiplex/tracking behavior |
| nvdiffrast | Uses the extension module returned by PyTorch, compatible with loaders that do not register the module name automatically |

After the official patches are applied, the working tree of the submodule shows modifications; this is different from unknown local modifications being mixed in. Do not remove these necessary modifications to make `git status` clean and then run directly. After you clean, reset or re-check out a submodule, you must run the preparation and the check again.

`dap run` verifies these sources for the selected nodes before starting Ray, when new inference is actually needed; the model subprocess verifies them again before importing the model. When a node parameter rewrites the source location (for example `sam3_root` for calibration), that location must likewise satisfy the pinned-version convention. A custom `ANNO_RESOURCE_ROOT` must point to a complete preparation directory that contains the version manifest and the patches.

## Which packages to keep

- Direct runtime dependencies: confirmed together by the node code, the upstream code that actually runs and the requirements.
- Indirect dependencies: even if this project does not import them directly, you cannot skip dependencies that the model library requires.
- Test and development tools: provided by `requirements-test.txt`; they do not go into the runtime requirements of a node.

DA3 needs a special distinction: the current upstream API imports part of the export functionality along with it at import time, for example `pycolmap`, MoviePy, trimesh and evo. They therefore cannot be removed outright just because this project only outputs depth videos.

The `deployment/*.txt` files are snapshots of observed environments; their headers already state that they are not hash locks or a clean-install certification. Do not call all the packages in the snapshots minimal dependencies, and do not call a passing `pip check` a passing real inference.

## Release acceptance

From a fresh global environment, install the controller / test dependencies and complete the CPU regression; then, following the node READMEs, check the dependencies and small-sample model execution in a separate environment. Keep at least the interpreter and package versions, the source/patch identity, the model revision, the bounded input selection, the commands and the observed results.

```bash
python -m pip install -e '.[controller,test]'
python -m pip check
python -m pytest -q tests
git diff --check
```

Test dependencies are installed only into the test environment. Ordinary CPU tests do not require a GPU, production data or model downloads; verification with real models and Ray integration is run separately and explicitly. When a model or hardware is missing, record what was not verified; failures and OOM must not be recorded as passing.
