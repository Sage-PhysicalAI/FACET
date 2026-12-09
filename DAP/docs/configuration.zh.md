[English](configuration.md) | [简体中文](configuration.zh.md)

# 配置参考

一次运行由四类 YAML 描述。`configs/` 下每种各有一份带注释的模板，复制后按需修改；路径相对于所在文件，URI 原样使用。字段名写错或取值非法会在解析配置时被拒绝。

| 文件 | 模板 | 回答的问题 |
| --- | --- | --- |
| dataset | `configs/dataset.example.yaml` | 数据在哪里，行与帧如何对应，运行哪些节点 |
| node | `configs/nodes/<type>.yaml` | 用什么模型、什么参数、每个 worker 占多少资源 |
| environment | `configs/environment.example.yaml` | 用哪些 Python 环境、什么机器、什么存储凭据 |
| run | `configs/run.example.yaml` | 结果写到哪里，并发、重试和超时如何设置 |

run 引用 dataset 和 environment，dataset 引用 node。run 中的 `selection` 与 dataset 中的合并，run 优先。

## Dataset：数据位置与适配

```yaml
schema_version: 1
name: my_dataset
format: lerobot_v3
source:
  root_uri: s3://your-bucket/datasets
  scan_uri: s3://your-bucket/datasets/my_dataset
  storage: source
selection:
  cameras: all
  shard_policy: strict
nodes:
  - id: depth
    config: nodes/depth.yaml
```

| 字段 | 含义 |
| --- | --- |
| `source.root_uri` | 数据根；本地目录或对象存储前缀 |
| `source.scan_uri` | 在其中查找数据集的位置，必须位于 `root_uri` 内；省略时等于 `root_uri` |
| `source.storage` | environment 中 `storage_profiles` 的名字；省略则匿名访问 |
| `source.row_mapping` | 可选，精确的行到帧投影，见下 |
| `source.time_policy` | 可选，宽容的时钟匹配，见下 |
| `source.episode_tables` | 可选，episode 级附加表，见下 |
| `selection.episodes` | 要标注的 episode；省略表示全部，空列表表示不选任何 episode |
| `selection.cameras` | `all` 或 RGB feature key 列表 |
| `selection.shard_policy` | `strict` 只保留所选 episode；`expand_to_full_video` 加入与所选视频相关的全部 episode |
| `nodes[].id` | 节点实例名，Python 标识符；每种节点只能有一个实例 |
| `nodes[].config` | 节点文件路径 |
| `node_overrides` | 可选，按实例名覆盖节点参数 |

输出路径中的 `dataset_key` 是数据集相对数据根的位置，例如 `my_dataset/task_7/schema=one`。数据集布局须为 LeRobot v3：`meta/info.json`、`meta/episodes/*.parquet`、`data/` 和 `videos/`。

`root_uri` 是本地目录时，视频以“文件大小 + 修改时间”作为身份，任务结束时再核对一次。本地目录须位于修改时间稳定的文件系统上。读取时会改写文件时间戳的挂载（例如部分 FUSE 或 S3 网关挂载）会让长时间任务在末尾校验时失败；这种情况下改用对象存储地址，或先把所需文件复制到本地磁盘。

### 行与帧的对应关系

默认要求数值行与视频帧一一对应：每行对应所在 episode 视频中的一帧，`frame_index` 从 0 起连续。视频被单独重采样、行有重复或缺失的数据集，按用途声明下面两种适配之一。两者的列名都由 YAML 指定，代码不认识任何特定数据集。

**`source.row_mapping`：精确投影。** 用于实例分割、DINOv2、CLIP 和轮廓拟合标定，把逐帧结果放回数值行。

| 字段 | 含义 |
| --- | --- |
| `version` | 适配版本。数据 Parquet 的 schema metadata `sync_version` 和每个视频侧车的 `version` 都必须等于它 |
| `row.timestamp` | 数据列：该行的整数源时间 |
| `row.frame_index` | 数据列：该行的源帧号 |
| `row.valid` | 数据列列表：全部为真时该行可用 |
| `sidecar.timestamp` | 侧车列：该物理帧的源时间 |
| `sidecar.frame_index` | 侧车列：帧在视频文件内的序号 |
| `sidecar.status` | 侧车列：条目的可信状态 |
| `sidecar.confirmed` | 使条目被采信的 `status` 取值 |
| `sidecar.fallback` | 可选：`{status, frame_index}`，只服务于至少一个 validity 为假的行 |

侧车是与视频同名的 `<video>.parquet`，每个物理帧一行，带 schema metadata `output_identity`（视频的 `etag` 与 `size`）。每行通过可信时间戳对应唯一的物理帧；对应缺失或不唯一时任务失败。

**`source.time_policy`：时钟匹配。** 只用于 keyframe 节点把标签发布到数值帧。每一行匹配时钟误差最小的可信侧车帧，误差小于 `tolerance_ns`（`inclusive: true` 时为不大于）才接受。

| 字段 | 含义 |
| --- | --- |
| `numeric_key` | 数据列，行的源时间；省略时只使用 `fallback_keys` |
| `video_key` | 侧车列，帧的源时间 |
| `unit` | `ns` 或 `s` |
| `tolerance_ns` | 接受匹配的最大时钟误差 |
| `statuses` | 采信的侧车 `mapping_status` 取值 |
| `fallback_keys` | `numeric_key` 缺失时使用的数据列，全部必须存在 |
| `inclusive` | 误差等于阈值时是否接受 |

未匹配到帧的数值行保持无标签；`keyframe.require_complete_coverage: true` 可把它变成失败。

**`source.episode_tables`：episode 级附加表。** 列出数据集内按 episode 分片的 Parquet 目录（如 `meta/provenance`），它们像 `meta/episodes` 一样带 `episode_index` 列并被固定到任务输入。表的列和 `meta/episodes` 的列一起成为节点路径模板的字段，例如标定的 `calibration_json: .../{episode_uuid}.json`。

常用场景的完整配置示例见[端到端教程](tutorial.zh.md)；多机、存储与资源规划见[部署指南](deployment.zh.md)。

## Node：算法与单 worker 资源

```yaml
schema_version: 1
type: depth
runtime: depth
resources: {num_cpus: 4, num_gpus: 1}
max_workers: 8
max_in_flight_per_worker: 1
video_task_granularity: file
params: {...}
```

| 字段 | 含义 |
| --- | --- |
| `type` | 节点类型，见[管线一览](pipelines.zh.md) |
| `runtime` | environment 中 `runtimes` 的名字 |
| `resources` | 每个 worker 预留的 CPU 与 GPU 数 |
| `max_workers` | 该节点的 worker 数上限 |
| `max_in_flight_per_worker` | 一个 worker 同时接收的未完成任务数，默认 1 |
| `video_task_granularity` | 仅视频节点：`file` 一个任务处理完整视频；`episode` 一个任务处理一条 episode |
| `params` | 模型参数与输出参数；可用名称见各节点 README 和 `dap/registry.py` |

每个 worker 必须落在一台主机上，不能跨机凑卡。keyframe 每个 worker 至少需要 2 个 GPU（第一块运行分割模型，其余运行描述模型），其他节点为 0 或 1 个。

### Episode 重叠执行

`max_in_flight_per_worker` 大于 1 时，多条 episode 在同一个 worker 内重叠：它们的输入准备和结果写出并行，模型调用串行。视频节点要使用它需同时设置 `video_task_granularity: episode`；文件任务要求上限为 1。

## Environment：机器与模型环境

```yaml
schema_version: 1
ray: {address: auto}
scratch: {directory: /var/tmp/dap, max_task_bytes: 107374182400, cache_bytes: 536870912000}
storage_profiles:
  source: {credential_profile: annotation-source, region: us-east-1}
runtimes:
  depth: {...}
```

| 字段 | 含义 |
| --- | --- |
| `ray.address` | Ray 集群地址 |
| `scratch.directory` | worker 本地的输入暂存与未发布输出；默认 `/tmp/dap` |
| `scratch.max_task_bytes` | 允许暂存的任务输入上限 |
| `scratch.cache_bytes` | 本地输入缓存上限；0 表示不缓存 |
| `storage_profiles` | 按名字列出凭据 profile 与 region，供 dataset 和 run 引用 |
| `runtimes.<name>.python` | 该节点模型进程的解释器 |
| `runtimes.<name>.working_dir` | 模型进程的工作目录 |
| `runtimes.<name>.identity` | 环境身份。锁定依赖或模型资产变化时必须更新，它参与每项结果的身份 |
| `runtimes.<name>.env` | 传给模型进程的环境变量；不能覆盖 GPU 可见性或 Python 路径设置 |
| `runtimes.<name>.worker_capability` | 可选的 Ray 自定义资源，只有声明了它的主机运行该节点的 worker |

模型进程不继承控制器的 Python 与动态库路径。凭据只写 profile 名称，不写进 YAML。

## Run：输出与本次执行策略

| 字段 | 含义 |
| --- | --- |
| `output.root_uri` | 正式结果位置；不得位于数据源内部 |
| `output.state_uri` | 验收结果与恢复状态的目录；多机运行时须是共享挂载 |
| `output.storage` | environment 中的存储 profile |
| `output.prefix_mapping` | 把选定的输出前缀改写到别处 |
| `output.delivery_workers` | 发布时的并行上传数，1 到 16 |
| `output.publication_workers` | 同时汇总的数据集数，1 到 8 |
| `execution.node_order` | 节点调度顺序；须列出全部节点实例 |
| `execution.max_parallel_nodes` | 同时运行的节点数上限 |
| `execution.max_in_flight` | 整个运行中未完成的计算任务上限 |
| `execution.max_attempts` | 单项任务的尝试次数，默认 2 |
| `execution.task_timeout_seconds` | 单项任务的时限 |
| `execution.progress_timeout_seconds` | 无进展的最长时间 |
| `execution.continue_on_error` | `true` 时某项任务失败后继续其余任务 |

未填写 `state_uri` 时状态位于 `scratch.directory` 下，多机运行应显式设置持久目录。改变模型、参数或选择范围后，应使用新的 `root_uri` 或新的子目录，不要把不同计算的结果混入同一位置。

## 命令参考

在主环境从仓库根执行；安装后的 `dap` 与 `python -m dap.cli` 是同一入口。各命令的输出字段、`--episodes-output` 明细与退出码见[命令行参考](cli.zh.md)。

| 命令 | 用途 |
| --- | --- |
| `list` | 列出已注册节点 |
| `plan CONFIG --output PLAN` | 读取配置和 metadata，生成计划，不运行模型 |
| `run --plan PLAN` | 恢复已有结果，执行缺失任务并发布 |
| `progress --plan PLAN` | 查看计算和交付进度 |
| `progress --plan PLAN --episodes-output FILE` | 另存 episode 完成明细 JSONL |
| `publish --plan PLAN` | 仅补汇总和发布，不启动 Ray 或模型 |
| `export CONFIG --node NODE --dataset KEY --destination DIR` | 把发布快照导出到新的本地目录 |

```bash
python -m dap.cli plan my/run.yaml --output my/plan.json
python -m dap.cli run --plan my/plan.json
python -m dap.cli progress --plan my/plan.json
```

计划记录解析后的配置、输入版本、计算任务，以及每个正式文件依赖哪些结果。它在运行期间保持不变；修改 YAML 或执行代码后重新生成计划。
