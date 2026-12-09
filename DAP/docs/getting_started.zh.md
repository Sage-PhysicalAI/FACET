[English](getting_started.md) | [简体中文](getting_started.zh.md)

# 快速开始

本页以深度节点为例，完成环境准备、配置和一次小样本运行。各节点环境的完整安装说明见[安装指南](installation.zh.md)；从数据到读取结果的完整流程见[端到端教程](tutorial.zh.md)。运行前需要 Linux、NVIDIA 驱动、ffmpeg / ffprobe，以及已初始化的 pyenv 和 pyenv-virtualenv。所有命令从仓库根执行，示例路径替换为实际位置。

## 1. 准备主环境和节点环境

主环境使用 Python 3.12，负责读取数据、调度和结果发布：

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-controller
pyenv activate dap-controller
python -m pip install -e '.[controller]'
python -m dap.cli list
```

已有环境直接 activate。`pyenv which python` 给出当前解释器的绝对路径。

**主环境安装完成后，还需要安装实际运行节点的模型环境。** 本例按 [Depth README 的安装步骤](../dap/annotations/depth/README.zh.md#环境与资产)准备 Python 3.11、节点依赖和 Depth Anything 3 权重；记录该环境的解释器路径，稍后写入 environment YAML。其他节点从[管线一览](pipelines.zh.md)进入各自 README。

部分节点依赖仓库中的第三方源码。首次使用时在主环境运行以下准备命令，再继续该节点的安装步骤：

```bash
python -m pip install -r requirements.txt
python scripts/setup_third_party.py
python scripts/setup_third_party.py --check
```

模型路径按节点 README 配置。任务自动用节点环境加载模型，无需手动启动模型服务。只安装本次需要的节点，不把所有依赖混装进主环境。

## 2. 复制配置模板

`configs/` 提供一套带注释的模板。把它们复制到自己的部署目录，保留 `nodes/` 子目录的相对位置：

| 模板 | 本例需要填写 |
| --- | --- |
| `dataset.example.yaml` | 数据位置、episode 和相机选择；引用 `nodes/depth.yaml` |
| `nodes/depth.yaml` | 资源；首次设置 `max_workers: 1` |
| `environment.example.yaml` | Ray 地址、`depth` 的解释器和工作目录、`DA3_*` 环境变量、存储 profile |
| `run.example.yaml` | 隔离的测试输出、持久 state；首次 `max_in_flight: 1` |

本机使用 `ray.address: auto` 时，去掉节点 runtime 的 `worker_capability`；有该配置时，Ray 主机必须声明对应资源。`working_dir` 填仓库路径，`python` 填节点环境的解释器路径。

S3 默认凭据文件是仓库根目录下 `.aws/credentials`；需要换位置时设置 `AWS_SHARED_CREDENTIALS_FILE`，不要把密钥放进 YAML。各字段的含义见[配置参考](configuration.zh.md)。

## 3. 生成执行计划

切回主环境，先检查环境，再在 CPU 上检查配置和数据选择：

```bash
pyenv activate dap-controller
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`plan.json` 记录本次处理哪些输入、使用哪些参数，以及哪些任务共同生成一个输出文件。这一步不执行模型。后续运行、进度查询和续跑都使用这份计划；修改 YAML 后需要重新生成计划。

深度按完整视频 × 相机调度。选择一个 episode 会包含它所在完整 MP4 内的其他 episode，首次运行前应核对计划范围。

## 4. 启动 Ray 并执行

在主环境启动本次任务专用的本机 Ray 服务，再运行计划：

```bash
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json
```

已有可用 Ray 集群时直接连接配置的地址，无需再启动本机服务。资源与并发的关系见[系统设计](architecture.zh.md#调度策略与并发配置)。

## 5. 查看进度和结果

在另一个主环境终端查看：

```bash
python -m dap.cli progress --plan my-deploy/plan.json
```

`accepted` 是已验收的计算结果，`published` 是已交付结果；差额可能在等待同组任务完成。正式文件写到 `output.root_uri`，按照[输出契约](output_contracts.zh.md)和节点 README 读取，无需额外 export。

## 6. 停止与续跑

前台 `run` 使用 **Ctrl+C** 停止。更细的恢复场景、清理与升级见[运维手册](operations.zh.md#续跑与补传)。本机专用 Ray 服务不再使用时执行 `ray stop`；不要在承载其他任务的共享节点上执行该命令。

保留计划与 `output.state_uri`。重新启动或连接 Ray 后，用同一份计划续跑：

```bash
python -m dap.cli run --plan my-deploy/plan.json
```

若计算已完成，只需继续汇总和发布：

```bash
python -m dap.cli publish --plan my-deploy/plan.json
```

只补发布不需要 Ray 或模型。失败任务、状态目录丢失及更换模型或参数时的处理见[断点恢复说明](architecture.zh.md#断点恢复与补传)。
