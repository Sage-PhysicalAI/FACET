[English](operations.md) | [简体中文](operations.zh.md)

# 运维手册

本页覆盖一次运行之外的工作：运行期间看什么、如何停止与续跑、失败后怎么处理、哪些东西可以清理、升级代码或模型时怎么做，以及性能和质量方面的注意事项。断点恢复的判定顺序在[系统设计](architecture.zh.md#断点恢复与补传)中说明，本页侧重操作。

## 一次运行的生命周期

```text
准备环境 → 写配置 → check_environment → plan → 启动 Ray → run →（中断？→ run / publish）→ progress → 读取结果
```

建议为每次「数据选择 × 节点参数 × 输出位置」的组合保留一个独立的目录，存放四类 YAML、`plan.json`、`result.json`、运行日志和进度输出。续跑和问题排查都以这份计划为入口。

## 监控

### 进度

```bash
dap progress --plan my-deploy/plan.json
```

| 现象 | 含义 | 处理 |
| --- | --- | --- |
| `pending_inference` 持续下降 | 任务在正常计算 | 无 |
| `accepted` 增长、`published` 不变 | 结果已算出，在等待同组任务或汇总 | 正常；长时间不变时看日志中的发布线程 |
| `pending_inference` 长时间不变 | 任务可能卡在模型加载、长视频推理或失败重试 | 看日志；`task_timeout_seconds` 到期后任务失败 |
| `pending_episodes` 大于 0 而 `pending_inference` 为 0 | 有 episode 的部分结果未交付 | 查看 `publications` 与失败记录 |

### 日志

`dap run` 的日志写在标准错误。关键行：

| 日志行 | 含义 |
| --- | --- |
| `Recovery selected_tasks=… accepted_receipts=…` | 恢复检查后，本次选中的任务数和可复用的验收结果数 |
| `Task staged node=… unit=… seconds=…` | 输入已暂存，模型即将推理（`DEBUG` 级别） |
| `Task inferred node=… unit=… seconds=… artifacts=…` | 推理完成，产出的产物数（`DEBUG`） |
| `Accepted node=… dataset=… unit=… persist_seconds=… total_seconds=…` | 结果通过验收，可复用 |
| `Incremental publication node=… status=published published_units=…` | 汇总发布完成 |
| `Retrying node=… unit=… attempt=…` | 任务失败，即将重试 |
| `Episode/task failed; continuing …` | 任务用尽尝试次数，因 `continue_on_error` 继续其余任务 |

Ray worker 的日志行以 `(Worker pid=…)` 开头；节点模型进程的日志也转发到这里。排查单个任务时按 `unit_id` 过滤。日志默认输出到终端，重定向时把结果 JSON 与日志分开：

```bash
dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

### 结果 JSON

运行结束后的 `result.json` 中 `status` 为 `complete` 或 `partial`，`failed` 为失败任务数，`publications` 列出每个节点 × 数据集的发布状态。字段含义见[命令行参考](cli.zh.md#run)。

## 停止

- 前台 `dap run` 用 **Ctrl+C** 停止。调度器会结束 worker，已验收的结果保留在状态目录中。
- 单机专用、不再使用的 Ray 用 `ray stop` 停止；不要在承载其他任务的节点上执行。
- 不要在运行期间删除 `scratch.directory` 或 `state_uri` 中的内容。

停止后先看进度，确认已完成的部分：

```bash
dap progress --plan my-deploy/plan.json
```

## 续跑与补传

保留原计划、状态目录、代码和模型环境。根据剩余工作选择命令：

| 情况 | 命令 | 是否需要 Ray 与 GPU |
| --- | --- | --- |
| 仍有任务需要计算 | `dap run --plan my-deploy/plan.json` | 是 |
| 推理全部完成，只差汇总或上传 | `dap publish --plan my-deploy/plan.json` | 否 |
| 只想看还剩什么 | `dap progress --plan my-deploy/plan.json` | 否 |

`run` 启动时自行做恢复检查，只计算缺失的任务；`result.json` 的 `reused` 是复用数、`computed` 是新计算数。若 `pending_inference` 为 0，用 `publish` 即可；`publish` 遇到缺少计算结果的任务会失败并提示改用 `run`。

恢复以「已验收结果」和「交付记录」为依据，不信任单纯存在的文件。正式文件和本地缓存同时缺失的任务会被重新计算，不计入可复用结果。

### 常见恢复场景

| 中断位置 | 处理 |
| --- | --- |
| 输入下载或解码中 | 直接 `run`，输入重新准备 |
| 推理中、结果未验收 | 直接 `run`，该任务重新计算 |
| 已验收、等待同组任务 | 直接 `run`，只补缺失任务后汇总 |
| 汇总或上传中 | `publish`，或直接 `run` |
| 状态目录丢失 | 已交付的正式文件仍有效；未交付的结果需要重算，`run` 会自行判定 |
| 代码或配置变了 | 重新 `plan`，并根据情况使用新的输出位置，见下文 |

## 失败处理

### 定位失败任务

日志中 `Annotation failed after N attempts: <unit_id>` 给出失败的任务；开启 `continue_on_error: true` 时，每个失败任务在状态目录的 `_failures/<plan_id>/<unit_id>.json` 留有记录，包含尝试次数、数据集、episode 和错误信息，运行结束不中断。`result.json` 的 `failure_report_prefix` 指向该目录。

### 常见原因

| 原因 | 表现 | 处理 |
| --- | --- | --- |
| 模型环境问题 | worker 启动后立即失败，日志有 `ImportError`、`undefined symbol` 或 CUDA 错误 | 回到节点 README 核对环境；用 `check_environment.py` |
| 显存不足 | 日志有 `out of memory` | 减少 `max_workers` 或同卡并发的任务；检查同机其他进程 |
| 输入问题 | 日志有 `Pinned source video changed`、帧数不符 | 见[常见问题](troubleshooting.zh.md) |
| 任务超时 | 日志有 `Ray work exceeded deadline` | 确认是否是长视频或首次编译；必要时调大 `task_timeout_seconds` |
| 发布失败 | 推理已 `Accepted`，之后出现异常栈 | 修复后用 `publish` 补发布，不需要重新推理 |

`max_attempts` 控制单项任务的尝试次数，默认 2。修复环境后直接 `run`，已验收的任务不会重算。

## 清理

| 位置 | 能否删除 | 说明 |
| --- | --- | --- |
| `scratch.directory` | 没有运行时可以 | 输入缓存与临时文件，丢失后重新准备 |
| `state_uri` 中的 `_units/`、视频片段检查点 | 由 DAP 自动管理 | 正式文件交付后 DAP 自动删除对应本地大文件 |
| `state_uri` 其余内容 | 需要续跑时不要删 | 验收回执、交付记录与恢复状态都在这里 |
| 输出目录中的 `_dap_delivery/` | 不要删 | 发布成功的唯一凭据 |
| `plan.json` | 需要续跑或查询进度时不要删 | `run`、`progress`、`publish` 都依赖它 |

一个数据集的所有结果已正式交付、确认不再续跑后，可以归档它的状态目录以释放空间；正式输出中的交付记录足以证明发布完成。

## 升级代码或更换模型

DAP 用两类身份保证结果不被错误复用：

- **代码版本**：`run` 核对当前代码与计划一致，修改执行代码后必须重新 `plan`。
- **计算签名**：由节点参数、runtime 的 `identity` 与环境变量等计算。改变模型、参数、依赖或模型资产后，新任务与旧任务签名不同，不会被当作同一计算。

操作建议：

1. 更新代码或环境后重新执行 `check_environment.py`。
2. 重新 `plan`。扩大已有文件的选择范围（例如追加同一视频的其他 episode）、改变模型或参数时，使用**新的输出位置**，不要把不同计算的结果混入同一目录。
3. 旧计划、旧状态保留到确认新结果无误为止。

## 性能调优

先确认 GPU 是否被有效利用，再调整参数。各参数的含义见[系统设计](architecture.zh.md#调度策略与并发配置)。

| 手段 | 参数 | 说明 |
| --- | --- | --- |
| 增加 worker | `max_workers` | 线性增加占用的 GPU 数；受机器 GPU 数限制 |
| 提高单卡利用率 | `max_in_flight_per_worker` | episode 节点的输入准备与模型调用重叠，模型调用保持串行；视频节点需同时设 `video_task_granularity: episode` |
| 放开全局上限 | `execution.max_in_flight` | 必须不小于各节点 `max_workers × max_in_flight_per_worker` 才不会成为瓶颈 |
| 多节点交错 | `execution.max_parallel_nodes` | 大于 1 时多种节点同时运行，共用集群资源预算 |
| 加快上传 | `output.delivery_workers` | 发布时的并行上传数，1–16 |
| 加快汇总 | `output.publication_workers` | 同时汇总的数据集数，1–8 |
| 减少重复读取 | `scratch.cache_bytes` | 本地输入缓存上限；多个相机任务读取同一视频时有效 |

其他经验：

- 模型加载时间按 worker 摊销。任务数少时不需要多个 worker；任务多时 worker 越多加载开销占比越小。
- 首次运行的编译、自动调优和模型下载会计入耗时（例如 normal 节点）；对比耗时应在预热后的稳定状态下进行。
- 视频节点按完整文件调度，一个长视频是一个任务，无法通过增加 worker 并行单个视频；选择 `video_task_granularity: episode` 可按 episode 拆分。
- 为控制器的解码、汇总和发布预留 CPU 与内存，不要把全部 CPU 分配给 worker。

## 质量检查

交付成功只说明文件按契约写出，不代表标注质量满足要求。各节点提供自己的质量或诊断信息，下游使用前应按需检查：

| 节点 | 质量信息 | 位置 |
| --- | --- | --- |
| depth | 覆盖帧区间、量化范围 | 每个视频的 `.selection.json`；`meta/info.json` 的深度范围 |
| optical_flow | 饱和像素比例；`flow_cap` 设置 | `meta/info.json` 的 `flow.*` 字段 |
| instance_segmentation | ReID 审计与校验结果 | `instance_segmentation_reid/<R>/meta/reid/`、`meta/reid_validation/` |
| keyframe | 原始事件、选取决策、描述耗时 | `keyframe/<R>/review/` |
| robot_camera_calibration | 每个 episode 的拟合质量与失败原因 | `meta/qa.json`、诊断树中的 `quality.json` |

进度中的 `completed_episodes` 只统计已交付的结果，不评价质量。建议首次处理一个新数据集时，先选少量 episode 运行、抽查可视化，再放开到全量。

### 可重复性

相同输入与参数下，各节点输出在结构上一致；GPU 上的推理与优化在重复运行之间可能有细小的数值差异（深度量化码 1–2 级、位姿小数点后第三位一类）。DAP 不提供确定性开关，比较两次运行时应允许这类差异，而不是要求逐字节一致。
