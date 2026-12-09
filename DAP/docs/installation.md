[English](installation.md) | [简体中文](installation.zh.md)

# Installation guide

This page covers every step from a blank machine to being able to run `dap plan`: host requirements, getting the code, the controller environment, node environments, third-party sources and patches, model assets, and the final preflight check. If you only want to get a run working as soon as possible, go straight to [Quick Start](getting_started.md).

The DAP environment has two layers:

```text
Controller environment (one)                    Node environment (one per node type)
├─ dap command line, configuration parsing      ├─ Model dependencies of the node
│                                                  (Torch, Diffusers, Transformers ...)
├─ Reads data, generates the plan               ├─ Third-party model source code
├─ Ray scheduling, result acceptance            └─ Model weights (independent of the environment,
│  and publication                                 kept in a persistent directory)
└─ Imports no model backend
```

The controller environment installs only lightweight dependencies; the model dependencies of each node are installed in their own environment, and the interpreter path in the environment YAML tells DAP where that environment is. Do not install the dependencies of all nodes into one environment: their Torch, CUDA and Diffusers versions are not compatible.

## 1. Host requirements

| Item | Requirement |
| --- | --- |
| Operating system | Linux x86_64 |
| Python | 3.12 for the controller; for nodes, follow each node's README, see the table below |
| GPU and driver | NVIDIA GPU and driver; the specific CUDA runtime comes from the pip packages in the node environment, and the host is not required to have the full CUDA toolkit installed |
| Host tools | Git (with submodule support), ffmpeg and ffprobe, a C/C++ build toolchain (some nodes compile native extensions) |
| Disk | About 1 GB or less for the code; model weights range from several GB to hundreds of GB; local staging space for workers is also needed, see [Deployment Guide](deployment.md#capacity-planning) |

Check the video codecs. The depth node needs a libx265 with 12-bit support, and the optical flow and surface normal nodes need libx264:

```bash
ffmpeg -hide_banner -encoders | grep -E "libx264|libx265"
ffmpeg -hide_banner -pix_fmts | grep gray12le
```

The ffmpeg that comes with your distribution usually meets the requirements; if it does not, compile it yourself or use a static build that includes these encoders, and make sure `ffmpeg` and `ffprobe` are on `PATH`. DAP looks them up through `PATH`.

## 2. Get the code

Start from a full Git checkout. DAP depends on the submodules and patches in the repository; installing only the wheel or downloading an archive misses the model source code.

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DAP
git submodule status        # The submodules are not initialized yet and show as -: no action needed
```

Structure of the `DAP/` directory:

| Directory | Content |
| --- | --- |
| `dap/` | Source code: `cli.py`, `config.py`, `registry.py`, and the shared modules `execution/`, `storage/`, `outputs/`, `media/`, `runtime/` and others |
| `dap/annotations/<node>/` | Model loading, inference, output format and node README of each node |
| `configs/` | Commented templates for the four kinds of configuration, with one node template per node type |
| `scripts/` | Environment preparation tools: third-party sources, model asset download, environment preflight |
| `third_party/`, `patches/` | Pinned upstream sources (submodules) and the patches this project needs |
| `assets/assets.yaml` | Model asset manifest with SHA-256 |
| `docs/` | This documentation; `docs/deployment/` holds dependency version snapshots |
| `tests/` | pytest tests |

## 3. Controller environment

Any environment management tool works as long as it gives you an interpreter path at the end. The example below uses `venv`; `conda`, `pyenv-virtualenv` and `uv` work the same way.

```bash
python3.12 -m venv /opt/dap/controller
source /opt/dap/controller/bin/activate
cd data_annotation_pipeline
python -m pip install -e '.[controller]'
python -m dap.cli list
```

The `[controller]` extra contains Ray, PyArrow, NumPy, OpenCV, SciPy and boto3, as well as DAP's own PyYAML, loguru and filelock. After a successful installation the `dap` command is equivalent to `python -m dap.cli`:

```bash
dap list
# [{"name": "optical_flow", "schema_version": "1", "work_kind": "video_file"}, ...]
```

Then install the dependencies required by the environment preparation tools:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Record the absolute path of the controller interpreter (`which python`). Running tasks and querying progress are both done in this environment.

## 4. Third-party sources and patches

The model source code of some nodes is pinned as Git submodules in `third_party/manifest.json` and comes with the patches this project needs. Run in the controller environment:

```bash
python scripts/setup_third_party.py           # Initialize the submodules and apply the patches
python scripts/setup_third_party.py --check   # Read-only check: whether the commits and patches match
```

| Source | Nodes that use it | What the patch does |
| --- | --- | --- |
| Depth-Anything-3 | depth | Checks before import whether the xFormers extension matches the current Torch / Python / CUDA |
| sam3 | instance_segmentation, robot_camera_calibration | Grounding batch parameter support and a fix for multiplex tracking |
| nvdiffrast | robot_camera_calibration | Compatibility with the way PyTorch extension modules are loaded |
| simple-easyhec | robot_camera_calibration | No patch, only a pinned commit |

After the patches are applied, the working tree of the submodules shows modifications; this is the expected state, so do not revert them just to keep `git status` clean. After you reset or check out the submodules again, you must repeat this step. For more background, see [Environments and Dependencies](runtime_dependencies.md#source-patches-are-explicit-dependencies).

## 5. Node environments

One separate environment per node type. The "Environment and assets" section of each node README gives the exact installation commands for that node, including the Python version, dependency files and the source code that must be installed separately; the table below is an overview.

| Node | Python | Installation entry point | Model assets |
| --- | --- | --- | --- |
| depth | 3.11 | [README](../dap/annotations/depth/README.md#environment-and-assets): `docs/deployment/depth.txt` + Depth-Anything-3 source code | DA3 weights; `scripts/download_assets.py --pipeline depth` |
| optical_flow | 3.11 | [README](../dap/annotations/optical_flow/README.md#environment-and-assets): `docs/deployment/optical_flow.txt` + FreeFlow source code at a pinned commit | FreeFlow model snapshot |
| normal | 3.10 | [README](../dap/annotations/normal/README.md#environment-and-assets): `dap/annotations/normal/requirements.txt` | FLUX.2 base model + TransNormal-2 weights |
| edge | 3.10 | [README](../dap/annotations/edge/README.md#environment-and-assets): `scripts/install_edge_env.sh` | SAM ViT-B and the three SAUGE weights |
| dinov2, clip | 3.11 (shared) | [DINOv2 README](../dap/annotations/dinov2/README.md#environment-and-assets): `requirements-cu128.txt` + ml-4m source code at a pinned commit | Vision model and 4M VQ tokenizer |
| instance_segmentation | 3.12 | [README](../dap/annotations/instance_segmentation/README.md#environment-and-assets): `docs/deployment/sam_vlm.txt` + sam3 source code | SAM 3.1 and Qwen3-VL weights; `scripts/download_assets.py --pipeline instance_segmentation` |
| keyframe | 3.12 | [README](../dap/annotations/keyframe/README.md#environment-and-assets): Torch at a pinned version + `requirements-flora.txt` | Flora-TempSeg, Flora-Captioner and the Qwen3.5 base model; the corresponding access authorization is required |
| robot_camera_calibration | 3.12 | [README](../dap/annotations/robot_camera_calibration/README.md#environment-and-assets): `requirements.txt` + nvdiffrast source code | SAM 3.1 weights and the model assets of the robot in use |

Follow the same order when installing each node environment:

1. Create the environment and install the Torch / CUDA versions and dependency files that the node README specifies.
2. Install the third-party sources of that node as described in the README (usually in the repository's `third_party/` or in a separate clone at a pinned commit).
3. Run `python -m pip install -e <repository path>` in that environment so that the model process can import the shared `dap` modules.
4. Run `python -m pip check` and record the absolute path of the interpreter.
5. Go back to the controller environment before doing anything else.

Besides the node's own environment, some nodes also use sub-environments: the SAM and the VLM of instance segmentation can each use their own interpreter, and the SAM of the calibration node also uses a separate interpreter. In the environment YAML they are specified by `SAM3_PY`, `VLM_PY` and the node's `sam3_python` respectively.

### Model assets

How models are obtained differs from node to node; in every case the node README is authoritative:

- The assets of depth and instance_segmentation are recorded in `assets/assets.yaml`, with download URLs, pinned revisions, sizes and SHA-256; download and verify them with the tool:

  ```bash
  python scripts/download_assets.py --pipeline depth --list    # List the manifest only
  python scripts/download_assets.py --pipeline depth --check   # Verify existing files only
  python scripts/download_assets.py --pipeline depth            # Download and verify
  ```

  By default they are downloaded to `ckpt/` under the repository root; use `--root` to specify another location. An existing target file is replaced only after a complete download has passed the SHA-256 check.

- The weights of the other nodes are obtained from their respective model repositories and placed in any persistent directory; enter the path in the node YAML (for example `base_model`, `weights_dir`, `sam_ckpt`) or in an environment variable in the environment YAML.

- For models referenced by name from the Hugging Face Hub (for example DINOv2, CLIP and their VQ tokenizer), specify the cache location through `env.HF_HOME`. On offline machines, download them in advance and set `HF_HUB_OFFLINE: "1"`.

Model assets are not distributed with the code. Before use, confirm that you have the access authorization for the corresponding models, and keep their licenses and notices.

### Internal network or offline machines

DAP does not access the network at run time: models are loaded from local paths or the local cache. For an offline deployment, prepare the Python environments and the model directories on a machine that has network access and copy them to the target machine together, keeping the paths identical; in the environment YAML, set `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` to `"1"` for the relevant runtimes.

## 6. Environment preflight

Once the node environments and assets are in place and you have written a run YAML (see [Quick Start](getting_started.md#2-copy-the-configuration-templates)), run the read-only preflight check in the controller environment:

```bash
python scripts/check_environment.py my-deploy/run.example.yaml
```

It checks the third-party sources and patches of the selected nodes, the interpreters, the imports of the required libraries, `pip check`, and the paths of the model and authorization files, without loading weights or occupying a GPU. The report is JSON written to standard output; nodes whose `status` is `passed` can proceed to the next step, and nodes with `failed` should be handled according to the `error` message. Model initialization, CUDA compatibility and inference results still need to be confirmed through a small sample run.

## 7. Installation troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `python -m dap.cli` reports `No module named dap` | You are not running from the repository root, or `pip install -e .` was not run. Run from the repository root, or install in the controller environment |
| `Patch not applied: ...` | The submodules were reset or `setup_third_party.py` was not run; run it again and then `--check` |
| The preflight check reports `No module named pip` | The node environment has no pip, so `pip check` cannot run. Install pip in the node environment, or skip this step and check the dependencies manually in that environment |
| `ffmpeg` / `ffprobe` not found, or `libx265` is missing | The host tools are not installed or not on `PATH`; check the encoders as described in section 1 |
| The model process exits as soon as it starts, and the logs contain `undefined symbol` or a CUDA version mismatch | The Torch, CUDA runtime or compiled extensions of the node environment do not match the current environment; rebuild the environment strictly with the versions in the node README |

For more run-time problems, see [FAQ and Troubleshooting](troubleshooting.md).

## Next steps

- Complete your first run with one node: [Quick Start](getting_started.md).
- Walk through the whole process from data to results: [End-to-End Tutorial](tutorial.md).
- Multiple hosts or container environments: [Deployment Guide](deployment.md).
