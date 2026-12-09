[English](deployment.md) | [简体中文](deployment.zh.md)

# 部署指南

DAP 的部署由四部分组成：代码、控制器环境、各节点环境及其模型资产、以及数据与输出的位置。本页说明它们在单机、多机和容器环境下如何摆放，以及存储、凭据和资源规划的注意事项。环境本身的安装见[安装指南](installation.zh.md)。

## 部署形态

| 形态 | 适用场景 | Ray | 需要额外准备 |
| --- | --- | --- | --- |
| 单机 | 试跑、小批量、单节点验证 | 本机 `ray start --head`，`ray.address: auto` | 无 |
| 多机 Ray 集群 | 大批量数据、多种节点并行 | 头节点加若干工作节点 | 各主机相同的路径、共享的状态目录、自定义资源 |
| 容器与调度系统 | 共享集群、按需申请 GPU | 容器内启动单机 Ray，或多容器组网 | 挂载、镜像、状态目录 |

三种形态使用同一套 YAML；差别只在 `ray.address`、`state_uri` 的位置和 `worker_capability` 的使用。

## 单机

1. 按[安装指南](installation.zh.md)准备控制器环境、所需节点的环境和模型。
2. 写好配置，`ray.address` 填 `auto`，不填写 `worker_capability`。
3. `python scripts/check_environment.py` 与 `dap plan` 通过后启动 Ray 并执行：

   ```bash
   ray start --head --num-cpus=16 --num-gpus=8 --include-dashboard=false
   dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
   ```

`--num-cpus`、`--num-gpus` 是 Ray 可分配的资源总量，不要超过机器实际拥有量；为控制器和系统预留少量 CPU。只运行本次任务的 Ray 服务不再使用时用 `ray stop` 停止，不要在承载其他任务的节点上执行该命令。

## 多机 Ray 集群

### 路径与环境

所有主机必须满足：

- 仓库检出位于**相同的绝对路径**，并且代码版本一致。`run` 会核对每项任务的代码版本与计划一致。
- 所用节点的环境位于相同路径，或按主机各自配置（见下文 `worker_capability`）。
- 模型资产对每个 worker 可读；从 Hub 引用的模型在各主机的 `HF_HOME` 中可用，或使用共享存储。
- `.aws/credentials`（或 `AWS_SHARED_CREDENTIALS_FILE` 指向的文件）在每个主机上存在，且只读。
- 主机之间时钟同步；Ray 的端口（默认 6379 及其动态端口范围）互通。

最简单的做法是把仓库、环境和模型放在所有主机共享的只读存储上，路径一致、版本一致。

### 启动集群

在头节点上启动 Ray，记下地址：

```bash
ray start --head --port=6379 --num-cpus=40 --num-gpus=8 --include-dashboard=false
# Ray 服务启动后打印 Node IP address 与地址，例如 10.0.0.1:6379
```

在其余主机上加入集群，并用 `--resources` 声明这台主机上安装了哪些节点的环境：

```bash
# 只安装了 depth 与 clip 环境的主机
ray start --address=10.0.0.1:6379 --num-cpus=40 --num-gpus=8 \
    --resources='{"runtime_depth": 1, "runtime_clip": 1}'
# 安装了全部节点环境的主机
ray start --address=10.0.0.1:6379 --num-cpus=40 --num-gpus=8 \
    --resources='{"runtime_depth": 1, "runtime_clip": 1, "runtime_dinov2": 1, "runtime_instance_segmentation": 1}'
```

资源名是任意标识，在 environment YAML 的 `runtimes.<name>.worker_capability` 中引用同一名字：

```yaml
ray:
  address: 10.0.0.1:6379
runtimes:
  depth:
    worker_capability: runtime_depth
    # ...
  clip:
    worker_capability: runtime_clip
    # ...
```

没有声明 `worker_capability` 的节点可以调度到任何满足 CPU 与 GPU 数量的主机上。因此**只有**全部主机都安装了某节点的环境时才省略它；否则 worker 落到缺少环境的机器上会在模型启动时失败。

### 状态目录

多机运行时 `output.state_uri` 必须位于所有主机都能看到的共享文件系统上。`run` 在申请 GPU 之前会在每台主机上核对状态目录内容一致，不一致时失败：

```text
Execution state is not shared on this Ray host: ...; configure output.state_uri on a shared filesystem
```

未填写 `state_uri` 时状态默认在 `scratch.directory` 下，那是机器本地目录，多机运行必须显式设置。

### 多机上的节点分配

一个 worker 的全部资源（CPU、GPU、`worker_capability`）必须由同一台主机满足，不能跨机凑卡。keyframe 节点的每个 worker 需要 2 个 GPU，只能落在至少有 2 张空闲卡的主机上。各节点的 GPU 需求见[管线一览](pipelines.zh.md)。

## 容器与调度系统

DAP 不依赖特定的调度系统。在容器中运行时需要满足以下条件：

| 项目 | 要求 |
| --- | --- |
| 镜像 | 包含节点环境所需的系统库；使用各节点 README 依赖快照对应的镜像最省事 |
| GPU | 容器可见的 GPU 数量与 `ray start --num-gpus` 一致；DAP 使用 Ray 分配的可见性，不要自行设置 `CUDA_VISIBLE_DEVICES` |
| 挂载 | 代码、节点环境、模型资产、数据、输出和状态目录；状态目录在容器重建后仍需存在 |
| 命令 | 在容器内启动 Ray，再执行 `dap run`；见下方示例 |
| 环境 | 用 `--no-env` 一类的选项避免继承提交端的环境变量；需要的变量写入 environment YAML 的 `env` |

单容器作业的入口脚本可以很短：

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
export PATH=/opt/dap/controller/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH=/opt/dap/data_annotation_pipeline PYTHONNOUSERSITE=1
cd /opt/dap/data_annotation_pipeline
ray stop >/dev/null 2>&1 || true
ray start --head --num-gpus="${GPUS:-2}" --num-cpus=14 --include-dashboard=false --disable-usage-stats
trap 'ray stop >/dev/null 2>&1 || true' EXIT
dap plan "$JOB_DIR/run.yaml" --output "$JOB_DIR/plan.json"
dap run --plan "$JOB_DIR/plan.json" > "$JOB_DIR/result.json" 2> "$JOB_DIR/run.log"
```

多容器组网时，由调度系统提供容器间的网络：第一个容器作为 Ray 头节点，其余容器加入后由其中一个执行 `dap run`。共享存储上的作业目录用于保存 `plan.json`、`result.json`、日志和状态，容器退出后仍可查看。

> **注意**
> 提交作业时不要把存储凭据写在命令行或提交日志中。凭据通过挂载的文件或调度系统的密钥机制提供，DAP 只读取 profile 名称。
>
> 调度系统日志里可能包含完整的作业规格（含挂载凭据）。保存或转发作业日志前先确认其中没有敏感信息。

## 存储与凭据

### 位置与分离

| 位置 | 可以是 | 要求 |
| --- | --- | --- |
| 数据源 `source.root_uri` | 本地目录、`file://`、`s3://bucket/prefix` | 只读使用 |
| 正式输出 `output.root_uri` | 本地目录或 `s3://` | 不得位于数据源内部 |
| 状态 `output.state_uri` | 本地或共享文件系统目录 | 不能是 S3；必须持久 |
| 暂存 `scratch.directory` | worker 本地目录 | 速度优先；可重建 |

数据根、输出根和状态根两两不得相同或相互包含，配置解析时会检查。只运行过部分 episode 的输出根可以继续追加其他 episode；改变模型、参数或扩大已有文件的选择范围时应使用新的输出位置。

### 本地路径的要求

`root_uri` 是本地目录时，源视频以「文件大小 + 修改时间」作为身份，任务结束时再核对一次。因此本地数据必须位于修改时间稳定的文件系统上。部分网络或 FUSE 挂载（某些对象存储网关、S3 FUSE）在读取文件时会改写存储端的时间戳，导致长时间任务在末尾校验时失败：

```text
Pinned source video changed while processing episode
```

遇到这种情况，改用对象存储地址访问数据，或先把所需文件复制到本地磁盘。

### S3 与兼容存储

在 environment YAML 中定义 profile，dataset 与 run 通过名字引用：

```yaml
storage_profiles:
  source:
    credential_profile: annotation-source     # ~/.aws/credentials 中的 profile 名
    region: us-east-1
    endpoint_url: https://s3.example.com      # S3 兼容存储需要；AWS 原生可省略
    addressing_style: path                    # 部分兼容存储只支持 path 风格
  output:
    credential_profile: annotation-output
    region: us-east-1
    endpoint_url: https://s3.example.com
    addressing_style: path
  public:
    anonymous: true                          # 公共只读桶：不使用凭据
```

凭据文件默认是仓库根目录下的 `.aws/credentials`，每台主机各自提供；用环境变量 `AWS_SHARED_CREDENTIALS_FILE` 指向其他位置。凭据不写进任何 YAML。

S3 上的源对象以 ETag、大小和版本 ID 作为身份，没有修改时间的问题。正式文件上传成功并保存回执后，本地副本随即删除；状态目录中只保留小型元数据和引用。

## 资源规划

### GPU 与 worker

`resources` 是每个 worker 的申请量，`max_workers` 是 worker 数上限：

| 节点 | GPU / worker | 典型 `max_workers`（8 卡机器） | 显存与说明 |
| --- | ---: | ---: | --- |
| depth | 1 | 8 | 模型加载前要求约 40 GiB 空闲显存 |
| optical_flow | 1 | 8 | |
| normal | 1 | 4–8 | FLUX.2 基座，首次运行有编译与自动调优开销 |
| edge | 1 | 8 | |
| dinov2、clip | 1 | 8 | 可与其他节点共用机器 |
| instance_segmentation | 1 | 4–8 | VLM 与 SAM 先后使用同一张卡 |
| keyframe | 2 | 1–4 | 第一张卡 TempSeg，其余卡 Captioner；2 卡时 Captioner 独占一张 80 GB 卡，峰值约 66 GiB |
| robot_camera_calibration | 1 | 8 | |

GPU 数量是配额申请，不保证显存足够或 GPU 满载。`gpus_per_worker` 由节点类型决定，配置解析时会拒绝不合法的取值（keyframe 至少 2，其余 0 或 1）。

### CPU、内存与磁盘

- **CPU**：每个 worker 预留 `num_cpus`（模板默认 4，keyframe 为 8）；另为控制器的汇总与发布预留 CPU。
- **内存**：加载大模型的节点需要充足的主机内存。keyframe 的 Captioner 权重约 106 GB（fp32 检查点，按 bf16 加载），主机内存建议不低于 128 GiB。
- **本地磁盘**：`scratch.directory` 需要容纳暂存的输入与未发布的输出；`scratch.max_task_bytes` 限制单个任务的输入上限。输出到 S3 时正式文件在交付后删除本地副本。

### 参考耗时

下表是一次实测的量级参考：单张 A100 80GB（keyframe 为 2 张）、一条 458 帧、640×480、3 个相机的 episode，含模型加载时间，输出到本地目录。实际耗时取决于分辨率、帧率、机器与存储，仅用于估算规模。

| 节点 | 整个运行 | 说明 |
| --- | ---: | --- |
| optical_flow | 约 1 分钟 | |
| clip | 约 0.5 分钟 | |
| dinov2 | 约 1 分钟 | 2 fps 采样 |
| edge | 约 2 分钟 | |
| depth | 约 4 分钟 | |
| robot_camera_calibration | 1–4 分钟 | 含 SAM 与几何拟合 |
| instance_segmentation | 约 10 分钟 | 2 个相机；VLM 清单与 SAM 跟踪 |
| normal | 约 13 分钟 | 含首次运行的编译与自动调优 |
| keyframe | 模型加载约 5 分钟，推理约 1 分钟 | 3 个视角；Captioner 从网络存储加载 109 GB |

GPU 上的推理与优化在重复运行之间可能产生细小的数值差异（例如深度量化码相差 1–2 级、位姿小数点后第三位），这是正常现象。DAP 目前不提供确定性开关；需要逐字节可比结果时，请在节点环境中自行评估模型与 CUDA 算子的确定性设置。

## 安全

- 凭据只存在于主机环境（凭据文件、环境变量或调度系统的密钥机制）；YAML、计划文件和日志中不出现密钥。
- 模型资产与环境目录对 worker 只读即可；数据源只读。
- 不要把 `state_uri` 或输出目录放到数据源内部，DAP 会在配置解析时拒绝。

## 下一步

- 日常监控、续跑与清理：[运维手册](operations.zh.md)。
- 资源与并发参数的关系：[系统设计](architecture.zh.md#调度策略与并发配置)。
