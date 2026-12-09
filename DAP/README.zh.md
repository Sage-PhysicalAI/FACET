[English](README.md) | [简体中文](README.zh.md)

# Data Annotation Pipeline

面向 **LeRobot v3 机器人数据集**的自动标注工具。通过 YAML 描述数据位置、模型环境和运行策略，使用 Ray 在单机或多机上批量执行，生成与源数据逐帧对应的标注视频或 Parquet。

仓库不绑定任何数据集。所有与数据集和机器人有关的差异都写在配置里：数据集的列名与时钟映射、节点的算法参数、机器上的解释器与模型路径。公共层只负责读取数据、分配资源、跟踪进度和写出结果；各节点负责模型加载、推理及自己的输出格式。

- **独立模型环境**：每个节点使用自己的 Python 和模型依赖，主环境只做调度。
- **声明式的数据适配**：数值行与视频帧的对应关系、episode 级附加表、路径模板都在数据集 YAML 中声明。
- **保留数据对应关系**：依据 metadata 读取视频和数值数据，标注与源 episode、帧和文件一一对应。
- **中断恢复与结果补传**：已验收的结果单独保存，续跑只补缺失计算，结果齐备后汇总发布到本地目录或 S3。
- **单机或多机**：同一份配置在一张 GPU 上试跑，也可扩展到多台主机的 Ray 集群。

## 节点

| 节点 | 使用的模型 | 生成什么 |
| --- | --- | --- |
| [depth](dap/annotations/depth/README.zh.md) | Depth Anything 3 | 深度视频 |
| [optical_flow](dap/annotations/optical_flow/README.zh.md) | FreeFlow | 光流可视化视频 |
| [normal](dap/annotations/normal/README.zh.md) | TransNormal-2 + FLUX | 法线视频 |
| [edge](dap/annotations/edge/README.zh.md) | SAM + SAUGE | 边缘视频 |
| [dinov2](dap/annotations/dinov2/README.zh.md) | DINOv2 + 4M VQ | 图像特征与离散 token |
| [clip](dap/annotations/clip/README.zh.md) | CLIP + 4M VQ | 图像特征与离散 token |
| [instance_segmentation](dap/annotations/instance_segmentation/README.zh.md) | Qwen3-VL + SAM 3.1 | 物体分割、跟踪和可选 ReID |
| [keyframe](dap/annotations/keyframe/README.zh.md) | Flora-TempSeg + Flora-Captioner | 子任务分段与文字描述 |
| [robot_camera_calibration](dap/annotations/robot_camera_calibration/README.zh.md) | SAM 3.1 + 几何拟合 | 相机外参与末端投影 |

各节点的环境、参数和输出字段见其 README；资源与调度维度见[管线一览](docs/pipelines.zh.md)。

## 快速开始

在 Python 3.12 的独立环境中，从本目录（`DAP/`）安装主程序：

```bash
python -m pip install -e '.[controller]'
python -m dap.cli list
```

主环境负责调度；所需节点的模型环境按各节点 README 单独安装，模型源码与权重按[安装指南](docs/installation.zh.md)准备。访问 S3 默认读取 `DAP/` 目录下的 `.aws/credentials`，也可用 `AWS_SHARED_CREDENTIALS_FILE` 指定其他文件；YAML 只填写 profile 名称，凭据不提交到仓库。

从 `configs/` 的模板开始：复制 `dataset.example.yaml`、`environment.example.yaml`、`run.example.yaml` 和所需的 `nodes/*.yaml`，按注释填写后执行：

```bash
python scripts/check_environment.py my-deploy/run.example.yaml   # 只读预检
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json
python -m dap.cli progress --plan my-deploy/plan.json
```

`plan` 只读取 metadata、不运行模型；`run` 恢复已有结果并执行缺失任务；`progress` 查看计算与交付进度。完整流程见[快速开始](docs/getting_started.zh.md)与[端到端教程](docs/tutorial.zh.md)。

## 文档

用户文档从 [docs/README.md](docs/README.zh.md) 进入。文档以英文为默认版本，每页都有中文版（文件名带 `.zh`），页首可在两种语言之间切换。

| 文档 | 内容 |
| --- | --- |
| [快速开始](docs/getting_started.zh.md) | 用深度节点完成一次小样本运行 |
| [安装指南](docs/installation.zh.md) | 系统要求、控制器与节点环境、第三方源码、模型资产 |
| [端到端教程](docs/tutorial.zh.md) | 从数据到结果的完整流程，以及扩展到多卡、多节点 |
| [配置参考](docs/configuration.zh.md) | 四类 YAML 的字段、数据集适配声明 |
| [管线一览](docs/pipelines.zh.md) | 所有节点的模型、环境、资源和调度类型 |
| [系统设计](docs/architecture.zh.md) | 从输入规划到执行、汇总和断点恢复 |
| [命令行参考](docs/cli.zh.md) | `dap` 的命令、输出字段与退出码 |
| [输出契约](docs/output_contracts.zh.md) / [读取结果](docs/reading_outputs.zh.md) | 输出路径与格式总表；逐节点的读取方式与语义 |
| [部署指南](docs/deployment.zh.md) / [运维手册](docs/operations.zh.md) | 单机与多机部署、存储与资源规划；监控、续跑、升级与调优 |
| [常见问题与排错](docs/troubleshooting.zh.md) | 常见报错与疑问 |
| [环境与依赖](docs/runtime_dependencies.zh.md) | 第三方源码、补丁、模型资产与 release 验收 |
| [开发指南](docs/development.zh.md) | 开发环境、测试、新增节点 |

## 仓库结构

```text
dap/                     源码：公共控制层与 dap/annotations/<节点>/ 各节点
configs/                 四类配置的注释模板
scripts/                 第三方源码、模型资产、环境预检工具
third_party/ patches/    固定版本的上游源码与本项目补丁
assets/assets.yaml       模型资产清单与校验值
docs/                    用户文档；docs/deployment/ 为依赖版本快照
tests/                   pytest 测试
```

## 环境要求

Linux、NVIDIA GPU 与驱动、ffmpeg / ffprobe、Git。控制器为 Python 3.12；各节点的 Python 与依赖版本见其 README。安装步骤与离线部署见[安装指南](docs/installation.zh.md)，多机与容器环境见[部署指南](docs/deployment.zh.md)。

## 开发与测试

```bash
python -m pip install -e '.[controller,test]'
python -m pytest -q tests
```

普通测试不要求 GPU 或模型。代码约定、如何新增节点以及文档约束见[开发指南](docs/development.zh.md)；仓库级工程规则见 [AGENTS.md](AGENTS.md)。
