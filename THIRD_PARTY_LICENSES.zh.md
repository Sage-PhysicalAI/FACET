[English](THIRD_PARTY_LICENSES.md) | [简体中文](THIRD_PARTY_LICENSES.zh.md)

# 第三方组件与许可证

FACET 自身代码的许可证见仓库根目录的 `LICENSE` 文件。本文件列出 FACET 依赖、引用或在安装时获取的第三方组件及其许可证。这些组件不属于 FACET，各自保留自己的版权与许可条款；使用、修改或再分发它们时，你必须遵守对应组件的许可。

**"允许商用"一列**依据各组件自己的许可文本。标注"仅限非商用"的组件，其许可原文只授权研究、评估或非营利用途；把它们用于商业产品或服务之前，必须从权利人处取得单独授权。 FACET 不随仓库分发任何模型权重，权重由各节点的安装脚本在用户机器上从上游下载，下载即受上游许可约束。

每一项都注明了核实方式："仓库内文件"指 FACET 仓库中保留的许可文件；"模型卡"指上游 Hugging Face 模型仓库的元数据；"包元数据"指已安装包声明的许可证；"上游仓库"指上游代码仓库的 LICENSE 文件。

## 1. 随仓库分发的第三方源码

| 组件 | 位置 | 许可证 | 允许商用 | 核实方式 |
| --- | --- | --- | --- | --- |
| SAUGE ViT-B 推理源码与修改过的 Segment Anything 模块 | `DAP/dap/annotations/edge/third_party/SAUGE/` | MIT（SAUGE，Copyright (c) 2024 STAR）；Apache-2.0（Meta 的 Segment Anything 代码） | 是 | 仓库内 `LICENSE`、`UPSTREAM.txt` |
| TransNormal-2 推理代码 | `DAP/dap/annotations/normal/third_party/transnormal2/` | CC BY-NC 4.0 | **仅限非商用** | 仓库内 `LICENSE`、`NOTICE`、`licenses/` |

这两个目录作为 DAP 的包数据分发，许可文件原样保留。修改它们时必须保留版权声明和许可文本。

## 2. Git 子模块（`DAP/third_party/`）

子模块以固定提交引用，不把源码放进 FACET 仓库；克隆后由 `python scripts/setup_third_party.py` 初始化并打补丁。

| 子模块 | 用途 | 许可证 | 允许商用 | 核实方式 |
| --- | --- | --- | --- | --- |
| Depth-Anything-3 | depth 节点 | Apache-2.0 | 是 | 子模块内 `LICENSE` |
| sam3（Meta） | instance_segmentation、robot_camera_calibration 节点 | SAM License（Meta 自定义许可） | 按该许可 | 子模块内 `LICENSE` |
| simple-easyhec | robot_camera_calibration 节点 | BSD-3-Clause；其第三方清单另含 PyTorch3D（BSD） | 是 | 子模块内 `LICENSE`、`LICENSE-3RD-PARTY` |
| nvdiffrast（NVIDIA） | robot_camera_calibration 节点 | NVIDIA Source Code License (1-Way Commercial) | **仅限非商用** | 子模块内 `LICENSE.txt` |

SAM License 的要点：授予使用、复制、分发和创建衍生作品的权利；再分发须沿用同一许可条款；发表基于 SAM 的研究结果时须声明使用了 SAM Materials；须遵守出口管制等法律。完整条款见子模块内的 `LICENSE`。

nvdiffrast 许可第 3.3 节：The Work 及其衍生作品"only may be used or intended for use non-commercially"，其中 non-commercially 指"for research or evaluation purposes only and not for any direct or indirect monetary gain"。

## 3. 安装时获取的外部源码与模型权重

不随仓库分发。来源与固定版本记录在 `DAP/assets/assets.yaml`、各节点的 `README.md` 和 `DAP/docs/installation.md`。

| 节点 | 组件 | 许可证 | 允许商用 | 核实方式 |
| --- | --- | --- | --- | --- |
| depth | `depth-anything/DA3NESTED-GIANT-LARGE` 权重 | CC BY-NC 4.0 | **仅限非商用** | 模型卡 |
| normal | `black-forest-labs/FLUX.2-klein-base-9B` 权重 | FLUX Non-Commercial License | **仅限非商用** | 模型卡 |
| normal | `Longxiang-ai/TransNormal-2` 权重 | CC BY-NC 4.0 与 FLUX Non-Commercial 2.1 | **仅限非商用** | 模型卡 |
| optical_flow | FreeFlow 源码（`msu-video-group/freeflow`） | CC BY-NC-SA 4.0（继承自 CroCo；其捆绑组件另有 Apache-2.0、MIT、BSD-3-Clause、CC BY-NC 4.0） | **仅限非商用** | 上游仓库 `LICENSE` |
| optical_flow | FreeFlow 权重（`a-yakovenko/optical-flow-FreeFlow-S-TaTSKH-HQ`） | CC BY-NC-SA 4.0 | **仅限非商用** | 模型卡 |
| dinov2、clip | 4M patch tokenizer 权重（`EPFL-VILAB/4M_tokenizers_*`） | Sample Code License 1.1（EPFL 与 Apple） | **仅限非商用** | 模型卡与随附 `LICENSE` |
| dinov2、clip | 4M 代码（`apple/ml-4m`） | Apache-2.0 | 是 | 上游仓库 `LICENSE` |
| edge | Segment Anything ViT-B 权重（`sam_vit_b_01ec64.pth`） | Apache-2.0 | 是 | 模型卡；上游仓库声明 "The model is licensed under the Apache 2.0 license" |
| edge | SAUGE 权重（`sauge_vitb.pth`、`sauge_matched_bsds.pth`） | 仓库许可为 MIT；上游未单独声明权重许可 | 是 | 上游仓库 |
| dinov2 | `facebook/dinov2-base` | Apache-2.0 | 是 | 模型卡 |
| clip | `openai/clip-vit-base-patch16` | 代码仓库为 MIT；Hugging Face 模型卡未标注许可字段 | 是 | 上游仓库 |
| instance_segmentation | `facebook/sam3.1` 权重 | SAM License | 按该许可 | 模型卡 |
| instance_segmentation | `Qwen/Qwen3-VL-8B-Instruct` | Apache-2.0 | 是 | 模型卡 |
| keyframe | `nvidia/Flora-TempSeg`、`nvidia/Flora-Captioner`（DAP 固定的 revision） | NVIDIA OneWay Noncommercial License (22 March 2022) | **仅限非商用** | 固定 revision 随附的 `LICENSE.pdf` 与模型卡 |
| keyframe | 基座模型 `Qwen/Qwen3.5-9B`、`Qwen/Qwen3.5-27B` | Apache-2.0 | 是 | 模型卡 |
| robot_camera_calibration | YAM 机器人模型（`amazon-far/abc`，i2rt robotics） | MIT | 是 | `DFP/assets/robots/yam/NOTICE.md` |
| DFP video-state consistency | SAM 3 权重（`facebook/sam3`，用户下载到本地） | SAM License | 按该许可 | 模型卡、子模块内 `LICENSE` |
| DFP instruction consistency | 用户自己的 VLM 服务与模型 | 取决于所用模型 | 取决于所用模型 | 不适用：FACET 不指定模型 |

Flora 的两个上游仓库在 2026-11-26 把许可改成了 Apache-2.0，但 DAP 固定的是更早的 revision，其中随附的仍是 NVIDIA OneWay Noncommercial License。在把固定版本升级到新 revision 并重新验证输出之前，keyframe 节点按非商用处理。

### 按节点汇总

| 节点 | 能否商用 | 原因 |
| --- | --- | --- |
| depth | 否 | DA3 权重为 CC BY-NC 4.0 |
| normal | 否 | TransNormal-2 代码与权重 CC BY-NC 4.0；FLUX.2 权重为 FLUX Non-Commercial License |
| optical_flow | 否 | FreeFlow 为 CC BY-NC-SA 4.0 |
| dinov2、clip | 否 | 4M tokenizer 权重的 Sample Code License 1.1 仅限非商用 |
| edge | 是 | SAUGE 为 MIT，SAM ViT-B 权重为 Apache-2.0 |
| instance_segmentation | 按 SAM License | 代码与权重均适用 Meta 的 SAM License |
| keyframe | 否 | Flora 权重为 NVIDIA 非商用许可 |
| robot_camera_calibration | 否 | 依赖 nvdiffrast，仅限研究使用 |
| DFP 其余 Filter | 是 | 全部为宽松许可的 pip 依赖 |
| DFP video-state consistency | 按 SAM License | 使用 Meta SAM 3 权重 |
| DFP instruction consistency | 取决于所用模型 | 调用用户自己配置的 VLM 服务 |

## 4. Python 依赖

从 PyPI 或 PyTorch 官方索引安装，不随仓库分发；下表依据包元数据。

| 包 | 用于 | 许可证 |
| --- | --- | --- |
| numpy | DAP、DFP | BSD-3-Clause |
| pyarrow | DAP、DFP | Apache-2.0 |
| scipy | DAP | BSD-3-Clause |
| pandas | DAP 测试 | BSD-3-Clause |
| boto3、botocore | DAP、DFP | Apache-2.0 |
| ray | DAP 控制器 | Apache-2.0 |
| opencv-python-headless | DAP | Apache-2.0 |
| PyYAML | DAP | MIT |
| loguru | DAP | MIT |
| filelock | DAP | MIT |
| gdown | DAP | MIT |
| omegaconf | DFP | BSD-3-Clause |
| packaging | DFP | Apache-2.0 OR BSD-2-Clause |
| tqdm | DAP、DFP | MPL-2.0 |
| torch、torchvision | 多个节点、DFP | BSD-3-Clause |
| transformers | 多个节点、DFP | Apache-2.0 |
| diffusers、accelerate、peft | normal、keyframe | Apache-2.0 |
| huggingface-hub | 多个节点、DFP | Apache-2.0 |
| safetensors、tokenizers | 多个节点 | Apache-2.0 |
| einops、triton、trimesh | 多个节点、DFP | MIT |
| sentencepiece、ninja | normal、robot_camera_calibration | Apache-2.0 |
| protobuf | normal | BSD-3-Clause |
| mujoco | DAP 测试、robot_camera_calibration、DFP | Apache-2.0 |
| av（PyAV） | DAP 测试、DFP | BSD-3-Clause |
| Pillow | DAP、DFP | MIT-CMU |
| faiss-cpu | DFP | MIT |
| flash-attn（预编译 wheel） | normal | BSD-3-Clause |
| pytest、black | 测试与格式化 | MIT |
| setuptools | DAP | MIT |
| mkdocs | 文档站点 | BSD-2-Clause |
| mkdocs-material、mkdocs-static-i18n、pymdown-extensions | 文档站点 | MIT |

这些包各自的传递依赖不在上表范围内，以各包自带的许可文件为准。

## 5. 文档资源与数据

| 资源 | 位置 | 许可证 |
| --- | --- | --- |
| Space Grotesk 字体（Florian Karsten） | `DFP/docs/assets/fonts/` | SIL Open Font License 1.1 |
| JetBrains Mono 字体 | `DFP/docs/assets/fonts/` | SIL Open Font License 1.1 |
| YAM 机器人模型的 FK 与可视化衍生文件 | `DFP/assets/robots/yam/` | MIT（i2rt robotics），来源与修改记录见该目录的 `NOTICE.md` |
| DFP 样例数据集 `lerobot/svla_so101_pickplace` | 用户下载，不随仓库分发 | 以 LeRobot 数据集发布页为准 |

## 6. 商用前的检查清单

1. 只使用上表中"允许商用"为"是"的组件：DAP 的 edge 节点和 DFP 除 video-state consistency、instruction consistency 之外的全部 Filter。
2. 其余节点需要先从相应权利人取得商用授权，或者替换为商用许可的模型。
3. 使用 SAM Materials 时遵守 SAM License 的再分发、声明与出口管制条款。
4. 再分发 FACET 时保留本文件、各组件的版权声明和许可文本。
