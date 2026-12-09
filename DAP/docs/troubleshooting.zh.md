[English](troubleshooting.md) | [简体中文](troubleshooting.zh.md)

# 常见问题与排错

本页按命令阶段组织常见报错：先看报错属于哪个阶段，再找对应的行。报错原文取自代码，便于搜索。

## 配置与计划阶段

`dap plan`（或 `scripts/check_environment.py`）在读取配置和 metadata 时失败，没有运行模型。

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `Duplicate or non-string YAML key` | YAML 中同一层级有重复键 | 去掉重复键；DAP 拒绝静默取其一 |
| `Expected mapping with schema_version: 1 in …` | 文件不是 YAML 映射，或缺少 `schema_version: 1` | 补上 `schema_version: 1`，检查缩进 |
| `<context>: unknown=[…], missing=[…]` | 配置里有未知字段或缺少必填字段 | 按报错中的字段名对照[配置参考](configuration.zh.md) |
| `Unknown annotation node '<name>'; available: …` | 节点 `type` 拼写错误 | 用 `dap list` 查看可用节点 |
| `Unknown runtime: <name>` | 节点的 `runtime` 在 environment 的 `runtimes` 中不存在 | 检查两处名字是否一致 |
| `Unknown storage profile: <name>` | `storage` 引用的 profile 未定义 | 在 `storage_profiles` 中定义 |
| `Source and output roots must be separate` 或 `Source, result and execution-state roots must be separate` | 数据、输出或状态目录相同或嵌套 | 为输出与状态选择数据源之外的位置 |
| `scan_uri must be inside source.root_uri` | 扫描范围不在数据根内 | 调整 `root_uri` 或 `scan_uri` |
| `A single dataset at source.root_uri needs an explicit dataset_key` | 数据根本身就是一个数据集 | 在 dataset 中填写 `dataset_key` |
| `No LeRobot datasets found` | 扫描范围内没有含 `meta/info.json` 的目录 | 检查路径；确认数据已转换为 LeRobot v3 |
| `Only lerobot_v3 is supported` | `format` 写错 | 改为 `lerobot_v3` |
| `Missing meta/episodes Parquet files` | 数据集缺少 episode metadata | 数据不完整，重新准备 |
| `Dataset has no RGB video cameras` | `features` 中没有 `observation.images.*` 的视频 feature | 检查 `meta/info.json` |
| `Unknown episode selection in <dataset_key>` / `Unknown camera selection` | 选择了不存在的 episode 或相机 | 对照 metadata 修改 `selection` |
| `Selection produced no annotation tasks` | 选择范围为空（例如 `episodes: []`）或没有可用相机 | 修正选择 |
| `<node>: physical video length differs from the data rows; declare source.<适配器> for unaligned datasets` | episode 行数与视频帧数不一致，且未声明适配器 | 数据集行有重复或缺失时声明 `row_mapping` 或 `time_policy`，见[配置参考](configuration.zh.md#行与帧的对应关系) |
| `<node> requires meta/tasks.parquet` | 该节点需要任务文本 | 数据集中补 `meta/tasks.parquet` |
| `<node> requires num_gpus >= N per worker` / `supports at most N GPUs per worker` | 节点的 GPU 数不合法 | keyframe 至少 2，其他节点 0 或 1 |
| `File tasks cannot enable max_in_flight_per_worker > 1; select episode tasks` | 视频节点按文件调度时设置了在途上限大于 1 | 设置 `video_task_granularity: episode` |
| `keyframe.primary_camera must be a full RGB feature key: observation.images.<camera>` | `primary_camera` 不是完整的 feature key | 写成 `observation.images.<相机名>` |
| `Episode metadata has no field '<name>' for the template …` | 路径模板引用了 episode metadata 中不存在的列 | 检查列名；附加表的列需在 `source.episode_tables` 中声明 |
| `Scene not found for episode …` / `calibration_json` 指向的文件不存在 | 标定的逐 episode 资产缺失 | 按[标定 README](../dap/annotations/robot_camera_calibration/README.zh.md)准备资产 |
| `One node instance per output namespace is required` | 同一 dataset 中同一节点出现多次 | 用另一份 dataset 与 run 配置运行第二组参数 |

## 环境与模型启动

`dap run` 已开始，但 worker 启动模型时失败。

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `Executable code changed since planning; build a new plan` | 生成计划后代码变了 | 重新 `dap plan` |
| `Model process code differs from controller checkout` | 模型进程的 `working_dir` 不是同一份代码 | 让所有 runtime 的 `working_dir` 指向同一个仓库 |
| `Patch not applied: …; run python scripts/setup_third_party.py in …` | 子模块补丁缺失 | 在 `working_dir`（或 `ANNO_RESOURCE_ROOT` 指向的目录）执行准备脚本 |
| `Missing pinned source manifest: …` | `working_dir` 下没有 `third_party/manifest.json`，常见于模型进程工作目录设错 | 把 `working_dir` 设为仓库根；自定义位置时设置 `ANNO_RESOURCE_ROOT` |
| 模型进程日志里有 `ModuleNotFoundError` | 节点环境缺少依赖，或 `working_dir`/`PYTHONPATH` 没有指向仓库 | 在该节点环境中按 README 安装；用 `check_environment.py` 定位 |
| `ImportError: libGL.so.1` / `libxcb.so.1: cannot open shared object file` | 使用了带 GUI 依赖的 OpenCV，而主机或容器没有相应系统库 | 控制器安装 `opencv-python-headless`（`.[controller]` 已包含）；节点环境按 README 使用 headless 版本 |
| `undefined symbol` 或 CUDA 版本不匹配 | 节点环境的 Torch、CUDA 运行时与编译扩展不一致 | 严格按节点 README 的版本重建环境 |
| `A runtime must inherit scheduler-assigned GPU masks` / `runtime cannot override scheduler device mask` | 在 environment 的 `env` 中设置了 `CUDA_VISIBLE_DEVICES` | 删除它；GPU 可见性由 Ray 分配 |
| `CUDA unavailable` | 节点进程看不到 GPU | 检查 Ray 是否启动了 GPU、节点 `resources.num_gpus` 是否大于 0 |
| `No cluster capacity matches node <id> and its runtime capability` | 集群中没有主机同时满足 CPU、GPU 与 `worker_capability` | 检查 `ray status`、自定义资源声明与资源申请量 |
| `Pending tasks cannot fit the cluster resource budget` | 运行中资源被占用，剩余任务无法分配 | 释放资源后 `dap run` 续跑 |
| `Native Flora requires at least two assigned GPUs per worker` | keyframe 的 `num_gpus` 小于 2 | 设为 2 或更多 |
| `Local Flora Captioner assets are missing or have a different revision` | `FLORA_MODEL_CACHE` 指向的资产与配置的 revision 不一致 | 按[keyframe README](../dap/annotations/keyframe/README.zh.md#环境与资产)准备资产并核对 revision |
| `out of memory` | 显存或主机内存不足 | 减少 `max_workers` 或同卡并发；确认主机内存满足模型加载需要 |

## 运行中

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `Pinned source video changed while processing episode` | 本地源文件的修改时间在任务期间变化，常见于会改写时间戳的网络挂载 | 改用对象存储地址，或把数据复制到本地磁盘，见[部署指南](deployment.zh.md#本地路径的要求) |
| `Physical video does not match the planned frame coverage/geometry/FPS` | 视频文件与计划时不一致 | 数据被替换后重新 `plan` |
| `ffmpeg is not available on PATH` | 缺少 ffmpeg | 安装并加入 `PATH` |
| `Model process exceeded its task timeout` / `Ray work exceeded deadline` | 任务超时 | 判断是否为长视频或首次编译；必要时调大 `task_timeout_seconds` |
| `Annotation failed after N attempts: <unit_id>` | 任务用尽尝试次数 | 按日志中该 `unit_id` 的错误定位；修复后 `dap run` 续跑 |
| `Worker model failed; replace this worker` | 共享模型进程失败 | worker 会被替换；再次出现时检查模型环境 |
| `Truncated video at frame …` / `Cannot decode video …` | 源视频损坏或不完整 | 修复源数据后重新 `plan` |

## 发布阶段

推理已 `Accepted`，在汇总或上传时失败。

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `Model/configuration differs from published results; select a new output version` | 输出位置已有不同计算的结果 | 使用新的输出位置 |
| `Delivery belongs to different computation; use a new output version` | 同上，交付记录的签名不同 | 同上 |
| `Incremental annotation would replace existing output: <path>` | 追加的结果会覆盖已发布的文件 | 使用新的输出位置，或核对是否扩大了选择范围 |
| `Output was modified: <key>` / `Output was removed: <key>` | 正式输出被外部改动 | 恢复文件，或使用新的输出位置重新发布 |
| `Unmanaged or modified native output: <key>` | 输出位置存在非 DAP 写入的同名文件 | 清理后重试 |
| `Execution state is not shared on this Ray host …` | 多机运行时状态目录不可见或不一致 | 把 `output.state_uri` 放到共享文件系统 |
| `Inference cache is incomplete; run the missing tasks before publication` | `dap publish` 时仍有任务未计算 | 改用 `dap run` |
| `Concurrent publication exceeded retry limit; accepted results remain reusable` | 多个发布者并发冲突 | 确认没有重复的 `run` 在跑；重新 `publish` |

修复后执行 `dap publish --plan …` 只补发布，不需要重新推理；见[运维手册](operations.zh.md#续跑与补传)。

## 常见疑问

### 为什么 `accepted` 比 `published` 多？

该任务的计算已验收，但它参与的正式文件需要同组其他任务的结果（例如同一个 Parquet 由多个 episode 组成）。等其余任务完成后自动发布；可用 `dap progress` 查看 `pending_publication`。

### 为什么只选了一条 episode，计划里却有多个 episode 或整段视频？

视频类节点按完整物理视频调度：一个 MP4 里有多条 episode 时，选中任意一条都会处理整个文件（`video_selection: full`），以保证输出视频完整。`shard_policy: expand_to_full_video` 会把与所选视频相关的 episode 一并加入。需要按 episode 裁剪输出时设置 `video_task_granularity: episode`。

### 为什么第一次运行比后续慢？

首次运行包含模型加载、Normal 节点的编译与自动调优、可能的模型下载和输入缓存填充。对比吞吐应在预热后进行。

### 两次运行的结果为什么不是逐字节一致？

GPU 上的推理与优化存在运行间的数值差异（深度量化码 1–2 级、位姿小数点后第三位一类）。DAP 不提供确定性开关；比较时允许这类差异。

### `max_workers`、`max_in_flight_per_worker` 与 `max_in_flight` 是什么关系？

前两者在节点上：`max_workers` 是 worker 数上限，`max_in_flight_per_worker` 是每个 worker 同时接收的任务数；`max_in_flight` 是整个运行的未完成任务上限。实际并发取三者的最小值，还受任务数与机器资源限制。详见[系统设计](architecture.zh.md#调度策略与并发配置)。

### 光流视频里大片区域是亮的，看不出方向差异？

位移超过了 `flow_cap`（默认 16 个源像素），亮度饱和。手腕等快速运动的相机建议调大 `flow_cap`（生产中常用 128）；该参数记录在输出的 `meta/info.json` 中。

### 一个 worker 能用两台机器的 GPU 吗？

不能。worker 的 CPU、GPU 与 `worker_capability` 必须由同一台主机满足。keyframe 需要的单 worker 2 卡只能落在至少有 2 张空闲卡的机器上。

### 数据在 S3 上，需要什么凭据？

在 environment 的 `storage_profiles` 中定义 profile（`credential_profile`、`region`，S3 兼容存储还需 `endpoint_url` 与 `addressing_style`），凭据文件默认为仓库根目录的 `.aws/credentials`，或用 `AWS_SHARED_CREDENTIALS_FILE` 指定。凭据不写进 YAML。

### 可以把多个节点放在一个环境里吗？

DINOv2 与 CLIP 可以共用一个环境（它们依赖相同）。其他节点的 Torch、CUDA、Diffusers 版本不同，不建议混装；每个节点 README 给出的环境是经过验证的组合。

### 如何为新机器人或新数据集添加支持？

不需要修改公共代码：数据集的行与帧对应、时钟匹配、附加表在 dataset YAML 中声明；标定节点的机器人模型与内参来源由节点参数选择。新增一种机器人模型需要按[标定 README](../dap/annotations/robot_camera_calibration/README.zh.md)添加适配器模块并登记。新增一种标注能力见[开发指南](development.zh.md#新增一个标注节点)。

### `tests` 相关：运行测试时报 `No module named 'tests.…'`

环境中安装了同名的 `tests` 包，遮住了仓库的测试目录。确认从仓库根目录执行，并保留 `tests/__init__.py`。
