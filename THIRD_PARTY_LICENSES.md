[English](THIRD_PARTY_LICENSES.md) | [简体中文](THIRD_PARTY_LICENSES.zh.md)

# Third-party components and licenses

The license of FACET's own code is in the `LICENSE` file at the repository root. This file lists the third-party components that FACET depends on, refers to, or fetches at installation time, together with their licenses. These components are not part of FACET and keep their own copyright and license terms; when you use, modify or redistribute them, you must comply with the license of each component.

**The "Commercial use" column** follows each component's own license text. For components marked "non-commercial only", the license grants research, evaluation or non-profit use only; before using them in a commercial product or service, obtain a separate license from the rights holder. FACET does not distribute any model weights with the repository: each node's installation script downloads them from the upstream source on the user's machine, and downloading them binds the user to the upstream license.

Every entry states how it was verified: "repository file" is a license file kept in the FACET repository; "model card" is the metadata of the upstream Hugging Face model repository; "package metadata" is the license declared by an installed package; "upstream repository" is the LICENSE file of the upstream code repository.

## 1. Third-party source code distributed with the repository

| Component | Location | License | Commercial use | Verified from |
| --- | --- | --- | --- | --- |
| SAUGE ViT-B inference source and the modified Segment Anything modules | `DAP/dap/annotations/edge/third_party/SAUGE/` | MIT (SAUGE, Copyright (c) 2024 STAR); Apache-2.0 (Meta's Segment Anything code) | Yes | `LICENSE`, `UPSTREAM.txt` in the repository |
| TransNormal-2 inference code | `DAP/dap/annotations/normal/third_party/transnormal2/` | CC BY-NC 4.0 | **Non-commercial only** | `LICENSE`, `NOTICE`, `licenses/` in the repository |

Both directories are distributed as package data of DAP with their license files kept intact. Keep the copyright notices and license texts when you modify them.

## 2. Git submodules (`DAP/third_party/`)

The submodules are referenced at pinned commits; their source is not part of the FACET repository. After cloning, `python scripts/setup_third_party.py` initializes them and applies the patches.

| Submodule | Used by | License | Commercial use | Verified from |
| --- | --- | --- | --- | --- |
| Depth-Anything-3 | depth node | Apache-2.0 | Yes | `LICENSE` in the submodule |
| sam3 (Meta) | instance_segmentation and robot_camera_calibration nodes | SAM License (Meta's custom license) | Per that license | `LICENSE` in the submodule |
| simple-easyhec | robot_camera_calibration node | BSD-3-Clause; its third-party list also covers PyTorch3D (BSD) | Yes | `LICENSE`, `LICENSE-3RD-PARTY` in the submodule |
| nvdiffrast (NVIDIA) | robot_camera_calibration node | NVIDIA Source Code License (1-Way Commercial) | **Non-commercial only** | `LICENSE.txt` in the submodule |

Key points of the SAM License: it grants the right to use, copy, distribute and create derivative works; redistribution must be under the same terms; publications of research using SAM must acknowledge the use of SAM Materials; export-control and other laws must be observed. The full terms are in the submodule's `LICENSE`.

Section 3.3 of the nvdiffrast license: the Work and any derivative works "only may be used or intended for use non-commercially", where non-commercially means "for research or evaluation purposes only and not for any direct or indirect monetary gain".

## 3. External source code and model weights fetched at installation time

Not distributed with the repository. Sources and pinned versions are recorded in `DAP/assets/assets.yaml`, the `README.md` of each node and `DAP/docs/installation.md`.

| Node | Component | License | Commercial use | Verified from |
| --- | --- | --- | --- | --- |
| depth | `depth-anything/DA3NESTED-GIANT-LARGE` weights | CC BY-NC 4.0 | **Non-commercial only** | Model card |
| normal | `black-forest-labs/FLUX.2-klein-base-9B` weights | FLUX Non-Commercial License | **Non-commercial only** | Model card |
| normal | `Longxiang-ai/TransNormal-2` weights | CC BY-NC 4.0 and FLUX Non-Commercial 2.1 | **Non-commercial only** | Model card |
| optical_flow | FreeFlow source (`msu-video-group/freeflow`) | CC BY-NC-SA 4.0 (inherited from CroCo; bundled components under Apache-2.0, MIT, BSD-3-Clause and CC BY-NC 4.0) | **Non-commercial only** | `LICENSE` in the upstream repository |
| optical_flow | FreeFlow weights (`a-yakovenko/optical-flow-FreeFlow-S-TaTSKH-HQ`) | CC BY-NC-SA 4.0 | **Non-commercial only** | Model card |
| dinov2, clip | 4M patch tokenizer weights (`EPFL-VILAB/4M_tokenizers_*`) | Sample Code License 1.1 (EPFL and Apple) | **Non-commercial only** | Model card and bundled `LICENSE` |
| dinov2, clip | 4M code (`apple/ml-4m`) | Apache-2.0 | Yes | `LICENSE` in the upstream repository |
| edge | Segment Anything ViT-B weights (`sam_vit_b_01ec64.pth`) | Apache-2.0 | Yes | Model card; the upstream repository states "The model is licensed under the Apache 2.0 license" |
| edge | SAUGE weights (`sauge_vitb.pth`, `sauge_matched_bsds.pth`) | Repository license is MIT; upstream does not state a separate license for the weights | Yes | Upstream repository |
| dinov2 | `facebook/dinov2-base` | Apache-2.0 | Yes | Model card |
| clip | `openai/clip-vit-base-patch16` | Code repository is MIT; the Hugging Face model card declares no license field | Yes | Upstream repository |
| instance_segmentation | `facebook/sam3.1` weights | SAM License | Per that license | Model card |
| instance_segmentation | `Qwen/Qwen3-VL-8B-Instruct` | Apache-2.0 | Yes | Model card |
| keyframe | `nvidia/Flora-TempSeg`, `nvidia/Flora-Captioner` (the revisions pinned by DAP) | NVIDIA OneWay Noncommercial License (22 March 2022) | **Non-commercial only** | `LICENSE.pdf` bundled with the pinned revisions, and the model card |
| keyframe | Base models `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B` | Apache-2.0 | Yes | Model card |
| robot_camera_calibration | YAM robot model (`amazon-far/abc`, i2rt robotics) | MIT | Yes | `DFP/assets/robots/yam/NOTICE.md` |
| DFP video-state consistency | SAM 3 weights (`facebook/sam3`, downloaded by the user) | SAM License | Per that license | Model card, `LICENSE` in the submodule |
| DFP instruction consistency | The user's own VLM service and model | Depends on the model used | Depends on the model used | Not applicable: FACET does not prescribe a model |

The two upstream Flora repositories changed their license to Apache-2.0 on 2026-11-26, but DAP pins earlier revisions that still carry the NVIDIA OneWay Noncommercial License. Until the pins move to the new revisions and the outputs are re-validated, treat the keyframe node as non-commercial.

### Summary by node

| Node | Commercial use | Reason |
| --- | --- | --- |
| depth | No | DA3 weights are CC BY-NC 4.0 |
| normal | No | TransNormal-2 code and weights are CC BY-NC 4.0; FLUX.2 weights are under the FLUX Non-Commercial License |
| optical_flow | No | FreeFlow is CC BY-NC-SA 4.0 |
| dinov2, clip | No | Sample Code License 1.1 of the 4M tokenizer weights is non-commercial only |
| edge | Yes | SAUGE is MIT, the SAM ViT-B weights are Apache-2.0 |
| instance_segmentation | Per the SAM License | Code and weights are both under Meta's SAM License |
| keyframe | No | The Flora weights are under NVIDIA's non-commercial license |
| robot_camera_calibration | No | Depends on nvdiffrast, research use only |
| Other DFP filters | Yes | All dependencies are permissively licensed pip packages |
| DFP video-state consistency | Per the SAM License | Uses Meta's SAM 3 weights |
| DFP instruction consistency | Depends on the model used | Calls the VLM service the user configures |

## 4. Python dependencies

Installed from PyPI or the official PyTorch index, not distributed with the repository; the table follows the package metadata.

| Package | Used by | License |
| --- | --- | --- |
| numpy | DAP, DFP | BSD-3-Clause |
| pyarrow | DAP, DFP | Apache-2.0 |
| scipy | DAP | BSD-3-Clause |
| pandas | DAP tests | BSD-3-Clause |
| boto3, botocore | DAP, DFP | Apache-2.0 |
| ray | DAP controller | Apache-2.0 |
| opencv-python-headless | DAP | Apache-2.0 |
| PyYAML | DAP | MIT |
| loguru | DAP | MIT |
| filelock | DAP | MIT |
| gdown | DAP | MIT |
| omegaconf | DFP | BSD-3-Clause |
| packaging | DFP | Apache-2.0 OR BSD-2-Clause |
| tqdm | DAP, DFP | MPL-2.0 |
| torch, torchvision | several nodes, DFP | BSD-3-Clause |
| transformers | several nodes, DFP | Apache-2.0 |
| diffusers, accelerate, peft | normal, keyframe | Apache-2.0 |
| huggingface-hub | several nodes, DFP | Apache-2.0 |
| safetensors, tokenizers | several nodes | Apache-2.0 |
| einops, triton, trimesh | several nodes, DFP | MIT |
| sentencepiece, ninja | normal, robot_camera_calibration | Apache-2.0 |
| protobuf | normal | BSD-3-Clause |
| mujoco | DAP tests, robot_camera_calibration, DFP | Apache-2.0 |
| av (PyAV) | DAP tests, DFP | BSD-3-Clause |
| Pillow | DAP, DFP | MIT-CMU |
| faiss-cpu | DFP | MIT |
| flash-attn (prebuilt wheel) | normal | BSD-3-Clause |
| pytest, black | tests and formatting | MIT |
| setuptools | DAP | MIT |
| mkdocs | documentation site | BSD-2-Clause |
| mkdocs-material, mkdocs-static-i18n, pymdown-extensions | documentation site | MIT |

The transitive dependencies of these packages are outside this table; the license files shipped with each package apply.

## 5. Documentation resources and data

| Resource | Location | License |
| --- | --- | --- |
| Space Grotesk font (Florian Karsten) | `DFP/docs/assets/fonts/` | SIL Open Font License 1.1 |
| JetBrains Mono font | `DFP/docs/assets/fonts/` | SIL Open Font License 1.1 |
| FK and visual derivatives of the YAM robot model | `DFP/assets/robots/yam/` | MIT (i2rt robotics); source and modifications in that directory's `NOTICE.md` |
| DFP sample dataset `lerobot/svla_so101_pickplace` | downloaded by the user, not distributed | Per the LeRobot dataset release page |

## 6. Checklist before commercial use

1. Use only the components whose "Commercial use" entry is "Yes": the DAP edge node and all DFP filters except video-state consistency and instruction consistency.
2. For the other nodes, obtain a commercial license from the respective rights holder first, or replace the model with one under a commercial license.
3. When using SAM Materials, follow the SAM License's terms on redistribution, acknowledgement and export control.
4. When redistributing FACET, keep this file and the copyright notices and license texts of each component.
