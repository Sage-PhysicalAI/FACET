[English](file-queue.md) | [简体中文](file-queue.zh.md)

# 文件队列与断点恢复

`dfp run-files` 用一个动态文件队列执行**单个数据集**：每块 GPU（或 CPU 模式下的单个进程）
运行一个 worker 进程，所有 worker 从同一个队列领取任务。任务（work item）是一个
数据 Parquet 文件和其中的 episode，与 `dfp run` 相同；episode 与 group 的评估语义也完全相同。
区别只在两处：任务怎样分发，中间结果怎样落盘。

## 什么时候用 run-files

| 场景 | 命令 |
| --- | --- |
| 调参、小数据集，或需要最容易复现的执行方式 | [`dfp run`](running.zh.md#单机运行) |
| 多机或多进程分片，最后合并 | [`dfp run --work` 与 `dfp aggregate`](running.zh.md#多-shard) |
| 单机多 GPU，按文件动态均衡负载，中断后只重算未完成的文件 | `dfp run-files` |

`run-files` 的特点：

- **动态队列。** 任务按估算成本从大到小入队，空闲的 worker 立即领取下一个。估算只用
  episode 数、帧数和已配置的 stage 类型（视频状态一致性、FK 一致性、视频质量、指令
  一致性），表示相对成本，不是运行时间保证。
- **每个设备一个 worker。** worker 数等于 `--devices` 里的设备数。执行方式与 run YAML 的
  `partition.num_shards`、`executor.kind`、`executor.workers` 无关。
- **按文件落盘的检查点（checkpoint）。** 每个数据文件处理完就写入一个带校验和的 JSON 文件。
  进程被抢占、被 Ctrl-C 打断或节点故障之后，重新执行同一条命令只会重算没有有效检查点的文件。
- **恢复时可以改变 GPU 数。** 检查点的身份（identity）与设备数无关。

它只适用于单台机器：所有 worker 由同一个协调进程（运行 `dfp run-files` 的进程）在本机调度，
work 目录必须在本机或本机挂载的路径上。跨多台机器请用[分片模式](running.zh.md#多-shard)。

## 命令与参数

```bash
dfp run-files --config configs/runs/example_synth.yaml \
  --work /path/to/work/file-queue \
  --output /path/to/outputs \
  --devices 0,1,2,3
```

```text
dfp run-files --config CONFIG --work WORK --output OUT
              [--devices DEVICES] [--force] [OVERRIDES ...]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | run YAML，与 `dfp run` 相同 |
| `--work` | path | 必填 | work 目录（work root，工作根目录）。检查点写在 `WORK/<dataset>/` 下。与 `--output` 都必须给出，不是二选一 |
| `--output` | path | 必填 | 最终产物根目录，结果写到 `OUT/<dataset>/` |
| `--devices` | string | `cpu` | 逗号分隔的设备列表。每一项是一个物理 CUDA 设备编号（如 `0`）、以 `GPU-` 或 `MIG-` 开头的 UUID，或 `cpu`。`cpu` 只能单独出现；列表不能为空，也不能有重复项。worker 数等于列表长度 |
| `--force` | 开关 | 关 | 允许替换配置或数据集计数与本次不一致的已有 `--output` 目标，见[已有输出与覆盖](#已有输出与覆盖) |
| `OVERRIDES` | dotlist | 无 | dotlist 是命令行上的 `a.b.c=value` 覆盖，由 OmegaConf 解析，与 `dfp run` 相同，在所有 YAML 层之后应用 |

`run-files` 没有 `--shard-index`、`--executor`、`--workers` 和 `--progress`：并行度只由
`--devices` 决定，运行日志固定写到 stdout（见[输出与退出码](#输出与退出码)）。省略
`--devices` 时只用一个 CPU worker。参数在 [CLI 参考](reference/cli.zh.md#run-files) 中与
`dfp run` 的参数并列说明。

## 目录布局与路径约束

resolved config 指合并全部 YAML 层和 dotlist 之后得到的最终配置。两个根目录下各有这些文件：

| 路径 | 内容 |
| --- | --- |
| `WORK/<dataset>/job.json` | 本次作业的身份（identity，见[检查点与恢复](#检查点与恢复)）和 resolved config 快照 |
| `WORK/<dataset>/.coordinator.lock` | 协调进程持有的文件锁。同一个 work 目录同一时刻只有一个协调进程；后到的 `run-files` 在这把锁上等待，前者退出后再扫描检查点，因此通常直接复用全部结果 |
| `WORK/<dataset>/files/<task_id>.json` | 每个数据文件一个检查点。`<task_id>` 是文件相对路径与其 episode 行的 SHA-256 |
| `WORK/<dataset>/files/<task_id>.lock` | 每个任务一把互斥锁，避免恢复时重复计算同一个文件 |
| `OUT/<dataset>/` | 最终产物：`episodes.jsonl`、`events.jsonl`、`summary.json`、`manifest.json`，格式见[理解输出](outputs.zh.md) |

写任何文件之前，命令先检查三组路径约束，不满足就以退出码 1 结束：

- `WORK/<dataset>` 与 `OUT/<dataset>` 都不能与本地数据集根目录互相包含（数据集在 S3 上时
  不做这项检查）；
- `WORK/<dataset>` 与 `OUT/<dataset>` 不能互相包含；
- `WORK/<dataset>` 下已经有 `shards/` 或 `manifest.json` 时拒绝执行：文件队列的 work 目录
  不能同时是 `dfp run --work` 的 shard（分片）目录，也不能是一个已发布的产物目录。

## 检查点与恢复

### 检查点的内容与写入

每个检查点包含：

| 字段 | 内容 |
| --- | --- |
| `identity` | 检查点身份，与 `job.json` 中相同 |
| `task_id` | 任务标识 |
| `rows` | 该文件中每个 episode 的结果行，与最终 `episodes.jsonl` 的行同一格式，经过同样的非有限值清理与脱敏 |
| `events` | 该文件产生的 event |
| `telemetry.device` | 处理该文件的设备 |
| `telemetry.seconds` | 该文件的总耗时 |
| `telemetry.stages` | 每个 stage 的 `evaluate` 累计秒数 |
| `telemetry.cache` | 缓存计数器：`object_hits`、`object_misses`、`derived_hits`、`derived_misses`、`download_seconds`、`download_bytes`、`lock_wait_seconds` |
| `sha256` | 除本字段以外全部内容的校验和 |

写入顺序是：先写临时文件并 `flush`、`fsync`，再原子改名覆盖目标文件，最后对所在目录
`fsync`。任务运行期间不存在它的检查点，中途被打断的文件不会留下半成品。

### 重新执行时的行为

重新执行同一条命令即可恢复：

- 检查点有效（校验和、`identity`、`task_id`、episode 集合全部匹配）且其中没有 `failed`
  行的文件直接跳过；
- 检查点缺失、损坏，或含有一个或多个 `failed` episode 行的文件会整个重算。一个失败文件
  在每次重新执行时重试一次，同一次执行内不会重复重试；
- 被打断的文件没有检查点，同样整个重算；
- `--devices` 可以增减设备，检查点与设备数无关。

### 检查点身份

`identity` 是以下内容的 SHA-256 摘要，任何一项变化都会让已有的检查点失效：

- **resolved config 快照**：数据集定义（名称、`root_uri`、`review_video_key`、重复 episode
  策略、signals）、每个 stage 的 Filter 配置和 `min_slice_frames`。其中 `partition` 固定
  记为 `{num_shards: 1, strategy: file_queue}`；
- **输入快照**：数据集 `meta/` 与 `data/` 下每个对象的大小、ETag、版本号和修改时间；配置了
  `VideoQualityFilter`、`VideoStateConsistencyFilter` 或 `InstructionConsistencyFilter` 时，
  还包括 `videos/` 下的对象；
- **输出 schema 版本**；
- **已安装的 `dfp` 包源码**：对包内每个 `*.py` 文件求得的 `implementation_sha256`
  （不含 Python 解释器和第三方库）；
- **本地资源内容**：Filter 配置引用的 `camera_paths`、`model_path`、`sam3.model_path`、
  各机械臂的 `urdf_path` 及其引用的网格文件，求得 `resources_sha256`。

work 目录里已有 `job.json` 且身份与本次不同时，命令以退出码 1 结束，输出
`error: checkpoint input/config/implementation changed; use a new work directory`。它不做任何
重算，也没有跳过这项检查的开关：换一个 work 目录即可。各 Filter 配置里的 `cache_dir`
属于 resolved config，恢复期间同样要保持不变。

执行期间 `dfp` 包源码发生变化（例如运行中重新安装了这个包），命令在合并结果前报错退出，
不发布最终产物。

### worker 进程

- worker 以 `spawn` 方式启动（全新进程，不继承父进程的运行状态）。每个 worker 从设备队列
  领取一个设备，在初始化 Filter 之前设置 `CUDA_VISIBLE_DEVICES`，之后只初始化一次 Storage
  和 Filter，并复用已加载的模型。
- worker 每秒检查一次父进程；协调进程消失后 worker 自行退出。
- 协调进程收到 SIGTERM 时把它转成中断：先终止 worker 进程池再退出，已写出的检查点不受影响。
- worker 进程崩溃（例如被 OOM kill）时整个命令以退出码 1 结束，不发布最终产物；重新执行
  即可续跑。

## 已有输出与覆盖

最终产物在全部文件处理完之后才发布。发布之前，命令检查 `OUT/<dataset>/manifest.json`
是否已经存在：

| 情况 | 行为 |
| --- | --- |
| 目标不存在，或没有可读的 `manifest.json` | 正常写入 |
| 目标存在，`--force` 关闭，其 config 与数据集计数与本次一致 | 重新发布，`created_at` 更新 |
| 目标存在，`--force` 关闭，config 或数据集计数与本次不一致 | 报错 `output differs; use a new output directory or --force`，退出码 1，不覆盖 |
| 给了 `--force` | 直接覆盖 |

两点与 `dfp run` 的[跳过语义](outputs.zh.md#覆盖跳过与---force)不同：

- `run-files` 不会因为目标已存在且一致而跳过。它总是先按检查点计算，再重新发布一次结果。
- 这项检查发生在计算之后。没有 `--force` 而目标不一致时，错误在全部文件处理完之后才
  出现；此时检查点仍然有效，加上 `--force` 重新执行不会重算。

`--force` 只作用于最终产物目录，不能越过检查点身份校验。

## 输出与退出码

所有运行日志都写到 stdout，没有关闭开关：

| 行 | 含义 |
| --- | --- |
| `file queue: total=<M> reused=<R> pending=<P> workers=<W>` | 扫描检查点后的汇总：文件总数、可直接复用的、需要计算的、worker 数 |
| `file start: device=<D> path=<P> episodes=<N>` | 某个 worker 开始计算一个文件，由 worker 进程打印 |
| `file progress: completed=<C>/<M> active=<A>` | 连续 30 秒没有任何任务完成时打印一次 |
| `file progress: completed=<C>/<M> path=<P> {...}` | 一个任务完成。JSON 里是 `episodes`、`failed`、`device`、`seconds`、`stages`、`cache`；复用检查点时只有 `episodes` 和 `"reused": true` |
| `run complete: <OUT>/<dataset>` | 成功时的最后一行 |

退出码：

| code | 含义 |
| ---: | --- |
| `0` | 全部 episode 处理完成且没有 `failed` 行，最终产物已发布 |
| `1` | 有 `failed` episode：最终产物照常发布以便诊断，然后输出 `error: <N> failed episodes; results published for diagnosis, rerun to retry failed files` |
| `1` | 其他错误：设备列表非法、路径重叠、检查点身份变化、执行后仍有缺失或无效的检查点、worker 崩溃等。此时不发布最终产物 |
| `130` | Ctrl-C 或 SIGTERM 中断：先终止 worker 进程池，再输出 traceback 并退出。已写出的检查点保留 |
| `2` | 命令行用法错误 |

有 `failed` episode 时退出码是 1，但产物已经发布。先看 `summary.json` 的 `failed` 和
`episodes.jsonl` 里的 `error` 字段，再重新执行同一条命令重试失败的文件。

## 最终产物

全部任务完成后，命令把所有检查点的行合并：

- episode_index 必须与数据集元数据中的 episode 完全一致（不缺、不重），否则报错退出；
- 行按 `episode_index` 排序，event 按与 `dfp run` 相同的规则分配确定性的序号；
- 最终产物是固定的四个文件，格式与 `dfp run` 相同，见[理解输出](outputs.zh.md)。

`manifest.json` 把结果记为一个完整的逻辑分区（`partition` 为
`{num_shards: 1, completed_shards: 1, complete: true}`），GPU 数不影响分区。它与 `dfp run`
的 manifest 相比多两处：

- `execution`：`strategy`（固定为 `file_queue`）、`files`（文件数）、`devices`（本次执行的
  设备列表）和 `identity`；
- `config` 里多出 `implementation_sha256`、`resources_sha256` 和 `input_snapshot_sha256`。

`files/` 下的检查点只由 `run-files` 读取。`dfp run` 和 `dfp run --work` 不使用它们，在这两种
命令之间切换意味着重新计算。

## 媒体缓存

视频类 Filter（`VideoQualityFilter`、`VideoStateConsistencyFilter`、`InstructionConsistencyFilter`）
和统计命令通过缓存避免重复下载和解码。这套机制属于 Filter 层，`dfp run` 与 `dfp run-files`
行为相同；对 `run-files` 唯一的额外影响是 `cache_dir` 属于检查点身份。

**对象缓存。** 远程对象（通常是视频文件）第一次使用时下载到 `<cache_dir>/objects/`，
预算是 `cache_max_bytes`（默认 20 GiB）：

- 每个对象一把固定的锁；一个很短的全局锁保护 LRU（最近最少使用）淘汰、字节预留和原子
  发布，网络传输在全局锁之外进行；
- 同一个缓存目录最多同时下载 4 个不同的对象。这是 `ObjectCache` 的默认值，
  `compute-similarity` 会把它提高到 `max(4, workers)`；
- 正在读取的文件持有共享锁，不会被淘汰；
- 预留字节计入预算。属主已经消失的下载，其预留空间和临时文件在下次评估空间时回收；
- 预算容不下当前工作集时报错
  `cache budget exhausted by files in use or downloads; increase cache_max_bytes`，
  单个对象大于预算同样报错。出现这两种错误时调大 `cache_max_bytes`。

**派生缓存。** 解码得到的中间结果单独计费：

- 视频特征：`feature_cache_max_bytes`，默认 1 GiB，文件在 `<cache_dir>/features/`；
- VLM（视觉语言模型）判定：`verdict_cache_max_bytes`，默认 64 MiB。

两者都按键生成：同一个键由一把锁保证只生成一次，读取者持有共享锁；按 LRU 淘汰，被遗弃
的临时文件会被清理。预算只约束已发布的产物，每个正在生成的任务还可以各持有一个临时
文件。锁文件很小并永久保留，因为删除正在使用的锁文件会破坏互斥。

各 Filter 独立解码视频；被缓存的只有对象文件、视频特征和 VLM 判定。
