[English](installation.md) | [简体中文](installation.zh.md)

# 安装指南

本页说明从一台空白机器到可以运行 `dap plan` 的全部步骤：主机要求、获取代码、控制器环境、节点环境、第三方源码与补丁、模型资产，以及最后的预检。只想尽快跑通一次，请直接看[快速开始](getting_started.zh.md)。

DAP 的环境分为两层：

```text
控制器环境（一个）              节点环境（每种节点一个）
├─ dap 命令行、配置解析          ├─ 该节点的模型依赖（Torch、Diffusers、Transformers …）
├─ 读取数据、生成计划            ├─ 第三方模型源码
├─ Ray 调度、结果验收与发布      └─ 模型权重（独立于环境，放在持久目录）
└─ 不导入任何模型后端
```

控制器环境只安装轻量依赖；每个节点的模型依赖装在自己的环境里，由 environment YAML 的解释器路径指给 DAP。不要把所有节点的依赖装进同一个环境，它们的 Torch、CUDA 和 Diffusers 版本并不兼容。

## 1. 主机要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux x86_64 |
| Python | 控制器 3.12；节点按各自 README，见下表 |
| GPU 与驱动 | NVIDIA GPU 与驱动；具体 CUDA 运行时由节点环境的 pip 包带来，不要求主机安装完整 CUDA 工具包 |
| 主机工具 | Git（含 submodule 支持）、ffmpeg 与 ffprobe、C/C++ 编译工具链（部分节点编译原生扩展） |
| 磁盘 | 代码约 1 GB 以内；模型权重从数 GB 到上百 GB 不等；另需 worker 本地暂存空间，见[部署指南](deployment.zh.md#资源规划) |

检查视频编解码器。深度节点需要支持 12-bit 的 libx265，光流、法线节点需要 libx264：

```bash
ffmpeg -hide_banner -encoders | grep -E "libx264|libx265"
ffmpeg -hide_banner -pix_fmts | grep gray12le
```

发行版自带的 ffmpeg 通常满足要求；不满足时请自行编译或使用带有这些编码器的静态构建，并确保 `ffmpeg`、`ffprobe` 在 `PATH` 中。DAP 通过 `PATH` 查找它们。

## 2. 获取代码

从完整的 Git 检出开始。DAP 依赖仓库中的子模块和补丁，仅安装 wheel 或下载压缩包会缺少模型源码。

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DAP
git submodule status        # 此时子模块尚未初始化，显示为 -: 无需处理
```

`DAP/` 目录的结构：

| 目录 | 内容 |
| --- | --- |
| `dap/` | 源码：`cli.py`、`config.py`、`registry.py`，以及 `execution/`、`storage/`、`outputs/`、`media/`、`runtime/` 等公共模块 |
| `dap/annotations/<节点>/` | 各节点的模型加载、推理、输出格式和节点 README |
| `configs/` | 四类配置的注释模板，每种节点一份节点模板 |
| `scripts/` | 环境准备工具：第三方源码、模型资产下载、环境预检 |
| `third_party/`、`patches/` | 固定版本的上游源码（子模块）与本项目所需补丁 |
| `assets/assets.yaml` | 模型资产清单与 SHA-256 |
| `docs/` | 本文档；`docs/deployment/` 为依赖版本快照 |
| `tests/` | pytest 测试 |

## 3. 控制器环境

任何环境管理工具都可以，只要最后能给出一个解释器路径。下面以 `venv` 为例，`conda`、`pyenv-virtualenv`、`uv` 同理。

```bash
python3.12 -m venv /opt/dap/controller
source /opt/dap/controller/bin/activate
cd data_annotation_pipeline
python -m pip install -e '.[controller]'
python -m dap.cli list
```

`[controller]` 额外依赖包含 Ray、PyArrow、NumPy、OpenCV、SciPy、boto3，以及 DAP 自身的 PyYAML、loguru、filelock。安装成功后 `dap` 命令与 `python -m dap.cli` 等价：

```bash
dap list
# [{"name": "optical_flow", "schema_version": "1", "work_kind": "video_file"}, ...]
```

再安装环境准备工具所需的依赖：

```bash
python -m pip install -r requirements.txt
python -m pip check
```

记录控制器解释器的绝对路径（`which python`）。运行任务、查询进度都在这个环境中执行。

## 4. 第三方源码与补丁

部分节点的模型源码以 Git 子模块的形式固定在 `third_party/manifest.json` 中，并带有本项目需要的补丁。在控制器环境中执行：

```bash
python scripts/setup_third_party.py           # 初始化子模块并应用补丁
python scripts/setup_third_party.py --check   # 只读核对：commit 与补丁是否匹配
```

| 源码 | 使用它的节点 | 补丁的作用 |
| --- | --- | --- |
| Depth-Anything-3 | depth | 导入前检查 xFormers 扩展是否匹配当前 Torch / Python / CUDA |
| sam3 | instance_segmentation、robot_camera_calibration | grounding batch 参数支持与 multiplex 跟踪修复 |
| nvdiffrast | robot_camera_calibration | 兼容 PyTorch 扩展模块的加载方式 |
| simple-easyhec | robot_camera_calibration | 无补丁，仅固定 commit |

应用补丁后，子模块的工作区会显示修改，这是预期状态；不要为了 `git status` 干净而还原它们。重置或重新检出子模块后必须重新执行本步骤。更多背景见[环境与依赖](runtime_dependencies.zh.md#源码补丁是明确的依赖)。

## 5. 节点环境

每种节点一个独立环境。各节点 README 的「环境与资产」一节给出了该节点的精确安装命令，包括 Python 版本、依赖文件和需要单独安装的源码；下表是总览。

| 节点 | Python | 安装入口 | 模型资产 |
| --- | --- | --- | --- |
| depth | 3.11 | [README](../dap/annotations/depth/README.zh.md#环境与资产)：`docs/deployment/depth.txt` + Depth-Anything-3 源码 | DA3 权重；`scripts/download_assets.py --pipeline depth` |
| optical_flow | 3.11 | [README](../dap/annotations/optical_flow/README.zh.md#环境与资产)：`docs/deployment/optical_flow.txt` + 固定 commit 的 FreeFlow 源码 | FreeFlow 模型 snapshot |
| normal | 3.10 | [README](../dap/annotations/normal/README.zh.md#环境与资产)：`dap/annotations/normal/requirements.txt` | FLUX.2 基座 + TransNormal-2 权重 |
| edge | 3.10 | [README](../dap/annotations/edge/README.zh.md#环境与资产)：`scripts/install_edge_env.sh` | SAM ViT-B 与 SAUGE 的三个权重 |
| dinov2、clip | 3.11（共用） | [DINOv2 README](../dap/annotations/dinov2/README.zh.md#环境与资产)：`requirements-cu128.txt` + 固定 commit 的 ml-4m 源码 | 视觉模型与 4M VQ tokenizer |
| instance_segmentation | 3.12 | [README](../dap/annotations/instance_segmentation/README.zh.md#环境与资产)：`docs/deployment/sam_vlm.txt` + sam3 源码 | SAM 3.1 与 Qwen3-VL 权重；`scripts/download_assets.py --pipeline instance_segmentation` |
| keyframe | 3.12 | [README](../dap/annotations/keyframe/README.zh.md#环境与资产)：固定版本 Torch + `requirements-flora.txt` | Flora-TempSeg、Flora-Captioner 与 Qwen3.5 基座，需要相应的访问授权 |
| robot_camera_calibration | 3.12 | [README](../dap/annotations/robot_camera_calibration/README.zh.md#环境与资产)：`requirements.txt` + nvdiffrast 源码 | SAM 3.1 权重与所用机器人的模型资产 |

安装每个节点环境时遵循同一顺序：

1. 创建环境，安装该节点 README 指定的 Torch / CUDA 版本与依赖文件。
2. 按 README 安装该节点的第三方源码（通常在仓库的 `third_party/` 或固定 commit 的独立克隆中）。
3. 在该环境中执行 `python -m pip install -e <仓库路径>`，让模型进程能导入 `dap` 的公共模块。
4. 执行 `python -m pip check`，记录解释器的绝对路径。
5. 回到控制器环境再做其他事。

部分节点在一个环境之外还使用子环境：实例分割的 SAM 与 VLM 可以各用一个解释器，标定节点的 SAM 也使用独立解释器。它们在 environment YAML 中分别由 `SAM3_PY`、`VLM_PY` 和节点的 `sam3_python` 指定。

### 模型资产

模型的获取方式因节点而异，均以节点 README 为准：

- depth 与 instance_segmentation 的资产记录在 `assets/assets.yaml` 中，含下载地址、固定 revision、大小与 SHA-256，用工具下载并校验：

  ```bash
  python scripts/download_assets.py --pipeline depth --list    # 只列出清单
  python scripts/download_assets.py --pipeline depth --check   # 只校验已有文件
  python scripts/download_assets.py --pipeline depth            # 下载并校验
  ```

  默认下载到仓库根目录下的 `ckpt/`；用 `--root` 指定其他位置。已存在的目标文件只在完整下载并通过 SHA-256 校验后才会被替换。

- 其他节点的权重从各自的模型仓库获取，放在任意持久目录，并把路径填写到节点 YAML（例如 `base_model`、`weights_dir`、`sam_ckpt`）或 environment YAML 的环境变量中。

- 从 Hugging Face Hub 按名字引用的模型（例如 DINOv2、CLIP 及其 VQ tokenizer）通过 `env.HF_HOME` 指定缓存位置。离线机器提前下载，并设置 `HF_HUB_OFFLINE: "1"`。

模型资产不随代码分发。使用前确认你拥有相应模型的访问授权，并保留其许可证与声明。

### 内网或离线机器

DAP 运行时不访问网络：模型从本地路径或本地缓存加载。离线部署时，在有网的机器上准备好 Python 环境与模型目录，一并复制到目标机器，保持路径一致；在 environment YAML 中为相关运行环境设置 `HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE` 为 `"1"`。

## 6. 环境预检

节点环境和资产就位、写好一份 run YAML 后（见[快速开始](getting_started.zh.md#2-复制配置模板)），在控制器环境中执行只读预检：

```bash
python scripts/check_environment.py my-deploy/run.example.yaml
```

它检查所选节点的第三方源码与补丁、解释器、必要库导入、`pip check` 以及模型和授权文件的路径，不加载权重、不占用 GPU。报告是 JSON，写到标准输出；`status` 为 `passed` 的节点可以进入下一步，`failed` 的节点按 `error` 提示处理。模型初始化、CUDA 兼容性和推理结果仍需通过一次小样本运行来确认。

## 7. 安装排错

| 现象 | 原因与处理 |
| --- | --- |
| `python -m dap.cli` 报 `No module named dap` | 没有在仓库根目录执行，或没有 `pip install -e .`。从仓库根执行，或在控制器环境中安装 |
| `Patch not applied: ...` | 子模块被重置或未执行 `setup_third_party.py`；重新执行并 `--check` |
| 预检报 `No module named pip` | 该节点环境中没有 pip，`pip check` 无法执行。在节点环境中安装 pip，或忽略这一步并在该环境中手工核对依赖 |
| `ffmpeg` / `ffprobe` 找不到，或缺少 `libx265` | 主机工具未安装或不在 `PATH`；按第 1 节检查编码器 |
| 模型进程启动即退出，日志里有 `undefined symbol` 或 CUDA 版本不匹配 | 节点环境的 Torch、CUDA 运行时或编译扩展与当前环境不一致；严格按节点 README 的版本重建环境 |

更多运行期问题见[常见问题与排错](troubleshooting.zh.md)。

## 下一步

- 用一个节点完成第一次运行：[快速开始](getting_started.zh.md)。
- 完整走一遍从数据到结果的过程：[端到端教程](tutorial.zh.md)。
- 多台主机或容器环境：[部署指南](deployment.zh.md)。
