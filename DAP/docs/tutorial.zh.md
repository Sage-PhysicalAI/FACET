[English](tutorial.md) | [简体中文](tutorial.zh.md)

# 端到端教程

本页从一份数据出发，完成配置、计划、执行、读取结果和续跑，再说明如何扩展到多卡、多节点和多台主机。示例以深度节点为主，最后加入 DINOv2 特征节点。所有命令在仓库根目录、控制器环境中执行；`my-deploy/` 是存放本次配置的目录，示例路径请替换为自己的位置。

## 准备数据

DAP 读取 LeRobot v3 布局的数据集。一份最小的数据集如下：

```text
/path/to/datasets/my_task/schema=one/
├── meta/
│   ├── info.json                         # fps、feature 列表、data_path 与 video_path 模板
│   ├── episodes/chunk-000/file-000.parquet  # 每个 episode 的行数、数据分片与视频时间范围
│   └── tasks.parquet                     # 可选：任务文本
├── data/chunk-000/file-000.parquet       # 数值数据：状态、动作、时间戳与五个索引列
└── videos/
    └── observation.images.top_camera/chunk-000/file-000.mp4
```

`meta/info.json` 至少包含 `codebase_version: v3.0`、`fps`、`features`、`data_path` 与 `video_path`；RGB 视频的 feature key 形如 `observation.images.<相机名>`，其 `dtype` 为 `video`。数据 Parquet 保留 `timestamp`、`frame_index`、`episode_index`、`index`、`task_index` 五个索引列，输出用它们与源数据对齐。

开始之前确认三件事：

1. `meta/episodes` 中每条 episode 的 `length` 与它的视频帧数一致。视频被单独重采样过的数据集需要声明适配器，见[配置参考](configuration.zh.md#行与帧的对应关系)。
2. 需要任务文本的节点（DINOv2、CLIP）要有 `meta/tasks.parquet`。
3. 数据所在位置满足[部署指南](deployment.zh.md#本地路径的要求)中对修改时间的要求。

## 第 1 步：复制模板

`configs/` 提供一套带注释的模板。把它们复制到部署目录，并保留 `nodes/` 子目录的相对位置：

```bash
mkdir -p my-deploy/nodes
cp configs/dataset.example.yaml configs/environment.example.yaml configs/run.example.yaml my-deploy/
cp configs/nodes/depth.yaml configs/nodes/dinov2.yaml my-deploy/nodes/
```

四类文件各回答一个问题：

| 文件 | 回答的问题 |
| --- | --- |
| `dataset.yaml` | 数据在哪里，选择哪些 episode 和相机，运行哪些节点 |
| `nodes/<节点>.yaml` | 用什么模型、什么参数，每个 worker 占多少资源 |
| `environment.yaml` | 各节点用哪个 Python 环境，Ray 在哪里，存储凭据是什么 |
| `run.yaml` | 结果写到哪里，并发、重试和超时如何设置 |

引用关系是 `run → dataset → nodes`，`run → environment`。相对路径相对于所在文件解析。

## 第 2 步：填写 dataset

```yaml
schema_version: 1
name: my_task
format: lerobot_v3
source:
  root_uri: /path/to/datasets          # 数据根：本地目录或对象存储前缀
  scan_uri: /path/to/datasets/my_task  # 在其中查找数据集；必须位于 root_uri 内
  # storage: source                    # 使用 S3 时填写 environment 中的 profile 名
selection:
  episodes: [0, 1]                     # 先用两条 episode 试跑；省略表示全部
  cameras: all                         # 或 RGB feature key 列表
  shard_policy: strict
nodes:
  - id: depth
    config: nodes/depth.yaml
```

首次运行建议只选少量 episode 和一个相机，例如 `cameras: [observation.images.top_camera]`，确认流程无误后再放开。`episodes` 为空列表时不选择任何 episode；省略该键表示全部。

`root_uri` 下可以有多个数据集（数据根的子目录各含一份 `meta/info.json`），`scan_uri` 限定本次扫描的范围。输出路径中的 `dataset_key` 是数据集相对数据根的位置，例如 `my_task/schema=one`。

## 第 3 步：填写节点

`configs/nodes/depth.yaml` 的全部内容：

```yaml
schema_version: 1
type: depth                 # 节点类型，决定模型与调度方式
runtime: depth              # environment 中 runtimes 的名字
resources:
  num_cpus: 4               # 每个 worker 预留的 CPU
  num_gpus: 1               # 每个 worker 预留的 GPU
max_workers: 8              # 该节点最多创建的 worker 数
max_in_flight_per_worker: 1 # 一个 worker 同时接收的未完成任务数
video_task_granularity: file
params:
  model_revision: 8615eefb62f2db4f8d6ebaa59160086981672829   # DA3 固定权重的 revision
```

只有 `type`、`runtime` 和必填的 `params` 是必须的；其余参数取 `dap/registry.py` 中的默认值，写错参数名会在解析时被拒绝。首次运行把 `max_workers` 设为 1。每个参数的含义见节点 README 和模板注释。

本例还要运行 DINOv2。它的四个必填参数是模型与 VQ tokenizer 及各自的固定 revision：

```yaml
# my-deploy/nodes/dinov2.yaml（节选）
params:
  model: facebook/dinov2-base                    # Hub 仓库 id 或本地目录
  model_revision: <40 位 commit>
  patch_vq_model: EPFL-VILAB/4M_tokenizers_DINOv2-B14_8k_224-448
  patch_vq_revision: <40 位 commit>
  sample_fps: 2.0                                # 每秒采样多少帧
  input_size: 448
  max_workers: 1
```

把两个节点都列进 dataset：

```yaml
nodes:
  - id: depth
    config: nodes/depth.yaml
  - id: dinov2
    config: nodes/dinov2.yaml
```

同一数据集配置中每种节点只能出现一次；需要用不同参数运行同一节点时，使用另一份 dataset 和 run 配置，并指定不同的输出位置。

## 第 4 步：填写 environment

```yaml
schema_version: 1
ray:
  address: auto                       # 连接已启动的 Ray；单机时先 ray start
scratch:
  directory: /var/tmp/dap             # worker 本地暂存目录
  max_task_bytes: 107374182400
  cache_bytes: 0                      # 本地输入缓存上限；0 表示不缓存
storage_profiles: {}                  # 数据和输出都在本地目录时留空
runtimes:
  depth:
    python: /opt/dap/envs/depth/bin/python   # 节点环境的解释器
    working_dir: /path/to/data_annotation_pipeline
    identity: depth-da3-2026-10        # 环境身份：依赖或模型变化时必须更新
    env:
      DA3_REPO: /path/to/Depth-Anything-3    # 该节点需要的环境变量
      DA3_MODEL_DIR: /path/to/ckpt/da3
  dinov2:
    python: /opt/dap/envs/features/bin/python
    working_dir: /path/to/data_annotation_pipeline
    identity: features-cu128-2026-10
    env:
      HF_HOME: /path/to/hf-cache
      PYTHONPATH: /path/to/ml-4m               # 4M VQ tokenizer 的源码位置
```

要点：

- `python` 指向节点环境的解释器，`working_dir` 指向仓库路径。模型进程不继承控制器的 Python 和动态库路径，所有依赖都必须在节点环境中。
- `identity` 参与每项结果的身份。锁定的依赖或模型资产发生变化时更新它，否则旧结果会被当作同一计算复用。
- `env` 中写该节点 README 要求的环境变量。不能在这里覆盖 GPU 可见性（`CUDA_VISIBLE_DEVICES` 等）或 Python 路径设置，配置解析会拒绝。
- 数据或输出在 S3 上时，在 `storage_profiles` 中定义 profile，并在 dataset 的 `source.storage`、run 的 `output.storage` 中引用其名字；凭据本身不写进 YAML，见[部署指南](deployment.zh.md#存储与凭据)。

## 第 5 步：填写 run

```yaml
schema_version: 1
dataset: dataset.yaml
environment: environment.yaml
output:
  root_uri: /path/to/annotations/v1     # 正式结果；不得位于数据源内部
  state_uri: /path/to/annotations/v1_state   # 验收结果与恢复状态；多机时必须是共享挂载
  delivery_workers: 1
  publication_workers: 4
execution:
  max_parallel_nodes: 1                  # 首次运行逐类执行，便于定位问题
  node_order: [depth, dinov2]            # 列出本次运行的全部节点实例
  max_in_flight: 1                       # 首次运行只允许一项未完成任务
  max_attempts: 1                        # 失败即停止，不自动重试
  task_timeout_seconds: 86400
```

`run.yaml` 顶层的 `selection` 可覆盖 dataset 中的选择，适合在不改动 dataset 文件的情况下临时换一批 episode。未填写 `state_uri` 时状态位于 `scratch.directory` 下；该目录可能被清理，正式运行请显式设置持久位置。

## 第 6 步：预检与计划

```bash
python scripts/check_environment.py my-deploy/run.yaml
python -m dap.cli plan my-deploy/run.yaml --output my-deploy/plan.json
# {"plan_id": "...", "tasks": 3, "path": "my-deploy/plan.json"}
```

`plan` 只读取 metadata，不运行模型。它生成的计划是后续 `run`、`progress`、`publish` 的唯一依据：修改任何 YAML 后都要重新生成，`--output` 指向的文件已存在时会拒绝覆盖。

计划文件为了体积会把重复内容收进 `shared` 表，直接阅读不方便；用下面的脚本查看本次到底会处理什么：

```bash
python - <<'PY'
import json
from dap.execution.serialization import expand_plan

plan = expand_plan(json.load(open("my-deploy/plan.json")))
print("任务数:", len(plan["tasks"]))
for task in plan["tasks"]:
    episodes = [episode["episode_index"] for episode in task["episodes"]]
    print(f'{task["node"]:8s} {task["kind"]:14s} {task["camera"]:32s} episodes={episodes} '
          f'video={task.get("video_path")} selection={task.get("video_selection")}')
PY
```

输出类似：

```text
任务数: 3
depth    video_file     observation.images.top_camera  episodes=[0, 1] video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=full
dinov2   episode_camera observation.images.top_camera  episodes=[0]     video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=selected
dinov2   episode_camera observation.images.top_camera  episodes=[1]     video=videos/observation.images.top_camera/chunk-000/file-000.mp4 selection=selected
```

注意 depth 只有一个任务：它按完整物理视频调度，两条 episode 在同一个 MP4 里，选中任意一条都会处理整个文件。`video_selection: full` 表示输出覆盖完整视频，`selected` 表示只输出所选范围。实际任务划分见[管线一览](pipelines.zh.md#调度维度)。

常见问题在这一步就能发现：`Unknown episode selection`、`Unknown camera selection` 表示选择写错；`physical video length differs from the data rows` 表示 episode-indexed 节点遇到行与帧不一致的数据集，需要声明适配器。

## 第 7 步：启动 Ray 并执行

单机运行时先启动本次任务专用的 Ray：

```bash
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

`run` 的标准输出是结果 JSON，标准错误是日志，分开保存便于查看。模型开始推理前会有一段模型加载时间；之后日志中会持续出现 `Accepted node=... unit=...` 一类的行，表示又有任务通过验收。

运行结束后查看结果：

```bash
cat my-deploy/result.json
# {"computed": 3, "reused": 0, "failed": 0, "status": "complete", "total_episodes": 2, ...}
```

| 字段 | 含义 |
| --- | --- |
| `computed` | 本次新计算并通过验收的任务数 |
| `reused` | 复用已有结果的任务数 |
| `failed` | 失败的任务数 |
| `status` | `complete` 或 `partial` |
| `total_episodes`、`completed_episodes`、`pending_episodes` | 以 episode 计的进度 |
| `publications` | 每个节点 × 数据集的发布状态与 revision |

退出码：全部交付为 0，有失败或未完成时为 1。

## 第 8 步：查看进度

运行期间可在另一个终端查看：

```bash
python -m dap.cli progress --plan my-deploy/plan.json
python -m dap.cli progress --plan my-deploy/plan.json --episodes-output my-deploy/episodes.jsonl
```

```json
{"total": 3, "accepted": 3, "published": 3, "pending_inference": 0, "pending_publication": 0,
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0}
```

`accepted` 大于 `published` 说明结果已算出，但所需文件还在等待同组任务或汇总。`--episodes-output` 另存一份逐 episode 的完成明细（JSONL），文件必须不存在。字段含义见[命令行参考](cli.zh.md#progress)。

## 第 9 步：读取结果

正式文件位于 `output.root_uri` 下，按 `<节点>/<dataset_key>/...` 组织。深度是视频，DINOv2 是 Parquet：

```text
/path/to/annotations/v1/
├── depth/my_task/schema=one/
│   ├── videos/observation.depth.top_camera/chunk-000/file-000.mp4
│   ├── videos/observation.depth.top_camera/chunk-000/file-000.mp4.selection.json
│   ├── data/chunk-000/file-000.parquet
│   └── meta/info.json ...
└── dinov2/my_task/schema=one/
    ├── data/chunk-000/file-000.parquet
    └── meta/info.json
```

读取 DINOv2 特征：

```bash
python - <<'PY'
import pyarrow.parquet as pq

table = pq.read_table("/path/to/annotations/v1/dinov2/my_task/schema=one/data/chunk-000/file-000.parquet")
column = "observation.dinov2.top_camera"
print(table.num_rows, "行；有特征的行:", sum(bool(value) for value in table[column].to_pylist()))
record = table[column][0].as_py()[0]        # 有效行为单元素列表，未采到的行为空列表
print("全局特征维度:", len(record["global_feature"]), "| patch token 数:", len(record["patch_tokens"]))
PY
```

每个节点的读取方式、单位和空值含义见[读取结果](reading_outputs.zh.md)。

## 第 10 步：停止与续跑

前台运行用 Ctrl+C 停止；本机专用的 Ray 不再使用时执行 `ray stop`。保留 `plan.json` 和 `state_uri`，重新启动或连接 Ray 后用同一份计划续跑：

```bash
python -m dap.cli run --plan my-deploy/plan.json        # 只补缺失的计算和发布
python -m dap.cli publish --plan my-deploy/plan.json    # 推理已全部完成时，只补汇总和发布
```

续跑时 `result.json` 中 `reused` 等于已复用的任务数，`computed` 只统计新计算的部分。更细的恢复场景见[运维手册](operations.zh.md#续跑与补传)。

## 扩展到更多资源

流程确认无误后，按机器规模调整并发。以下是一台 8 卡机器上运行深度节点的典型设置：

```yaml
# nodes/depth.yaml
resources: {num_cpus: 4, num_gpus: 1}
max_workers: 8
max_in_flight_per_worker: 1
```

```yaml
# run.yaml
execution:
  max_parallel_nodes: 4          # 多种节点可以交错运行
  max_in_flight: 16              # 整个运行允许的未完成任务数
  max_attempts: 2
```

`resources` 是**每个 worker** 的申请量，`max_workers` 是 worker 数上限：8 个 worker、每个 1 卡，最多占用 8 卡。实际并发还受任务数、主机资源和全局 `max_in_flight` 限制。各参数的关系与示例见[系统设计](architecture.zh.md#调度策略与并发配置)。

同一条 episode 的输入准备和结果写出可以重叠、模型调用保持串行的节点，可通过 `max_in_flight_per_worker` 提高单卡利用率；视频节点要同时设置 `video_task_granularity: episode`。哪些节点支持、如何设置见[配置参考](configuration.zh.md#episode-重叠执行)。

多台主机时，所有主机加入同一个 Ray 集群，`ray.address` 填头节点地址，`state_uri` 放在共享挂载上。准备步骤见[部署指南](deployment.zh.md#多机-ray-集群)。

## 下一步

- 换用其他节点：从[管线一览](pipelines.zh.md)进入节点 README，复制对应的节点模板。
- 数据集的行与帧不一一对应：[配置参考](configuration.zh.md#行与帧的对应关系)。
- 结果的格式与语义：[读取结果](reading_outputs.zh.md)。
- 运行失败：[常见问题与排错](troubleshooting.zh.md)。
