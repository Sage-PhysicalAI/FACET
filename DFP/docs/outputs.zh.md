[English](outputs.md) | [简体中文](outputs.zh.md)

# 理解输出

`OUT/<dataset>/` 是一次运行的最终产物：一个数据集一个目录，四个文件，没有哈希层级，
整个 `OUT` 可以直接打包分发给下游。`dfp run --output`、`dfp run-files --output` 和
`dfp aggregate --output` 写出的都是这同一种目录。`WORK/` 是工作目录，存放中间产物，不参与分发：
`dfp run --work` 存放分片（shard）结果，`dfp run-files --work` 存放文件队列的 checkpoint，两者布局不同：

```text
OUT/                                       ← 整个目录 = 一个版本，可直接分发
└── <dataset 相对路径>/
    ├── episodes.jsonl
    ├── events.jsonl
    ├── summary.json
    └── manifest.json

WORK/                                      ← dfp run --work：仅多机分片时存在，不分发
└── <dataset 相对路径>/
    └── shards/shard_0000/
        ├── episodes.jsonl
        ├── events.jsonl
        ├── config.json
        ├── _COMPLETE.json
        └── .publish.lock                  ← 发布锁，发布结束后保留

WORK/                                      ← dfp run-files --work：文件队列的 checkpoint，不分发
└── <dataset>/
    ├── job.json                           ← 作业身份 identity 与 config 快照
    ├── .coordinator.lock                  ← 协调器锁，保证同一作业只有一个协调进程
    └── files/
        ├── <task_id>.json                 ← 每个数据文件一份 checkpoint
        └── <task_id>.lock
```

`<task_id>` 是数据文件路径及其 episode 元数据的摘要。文件队列一次只处理一个数据集，所以它的 `WORK/` 下直接就是数据集名。

`<dataset 相对路径>` 单机直接运行时就是数据集名本身；经由 `dfp collection` 处理时，是
数据集在源集合中的相对路径（沿用发现阶段的镜像映射）。

四个文件先写临时文件再原子替换，文件权限是 `0600`（只有创建者可读写）；要让其他用户读取时自行调整
权限。两个 JSONL 文件每行一个对象，键按字典序排列、没有空格；`summary.json` 与 `manifest.json` 带
4 空格缩进，键同样排序。本页的 JSON 示例为了易读省略了部分字段，键的书写顺序也与文件里不同，不能逐字节对照。

`dfp diagnose-fk` 是运行之后的旁路诊断工具，输出到独立的 `--output` 目录，与 `OUT/`、`WORK/`
完全解耦，不写入其中任何一个。字段说明见
[FK 诊断视频](diagnostics/fk-video.zh.md#manifestjson)。同样独立于 `OUT/`、`WORK/` 的还有
`dfp collection discover` 写出的 worklist JSON：`discover` 用 `--output` 指定它的路径（已存在时
要加 `--force` 才会覆盖），随后的 `dfp collection process` 用 `--worklist` 读取它。worklist 的字段
与校验规则见[运行、分片与聚合](running.zh.md)。

## Episode row

`episodes.jsonl` 每行对应一个 episode：

```json
{
  "episode_index": 1,
  "status": "kept",
  "keep_segments": [[0, 40], [41, 80]],
  "source": {
    "data_path": "data/chunk-000/file-000.parquet",
    "dataset_from_index": 80,
    "dataset_to_index": 160,
    "frame_count": 80
  },
  "video_segments": [
    {
      "uri": "s3://your-bucket/prefix/videos/observation.images.top/chunk-000/file-000.mp4",
      "frame_range": [0, 80],
      "time_range": [2.666666667, 5.333333333]
    }
  ],
  "preprocess": {"signals": {}},
  "groups": [
    {"group": "quality", "status": "completed", "segments_after": [[0, 40], [41, 80]]}
  ],
  "stages": {
    "sudden_change": {
      "status": "pass",
      "slices": [
        {
          "segment": [0, 80],
          "status": "pass",
          "effective_status": "pass",
          "metrics": {}
        }
      ]
    }
  }
}
```

帧区间 `keep_segments`、slice 和 `video_segments.frame_range` 均为半开区间 `[start, end)`；事件视频时间范围的含尾语义见下文。

| 字段 | 含义 |
| --- | --- |
| `episode_index` | episode 在数据集中的编号，同一份产物内唯一 |
| `status` | `kept`、`filtered` 或 `failed` |
| `keep_segments` | 依次通过全部 group 后的最终帧区间 |
| `source` | 原始 Parquet 和全局行边界 |
| `video_segments` | 源视频定位，元素为 `uri`、`frame_range`、`time_range`，见「Episode 视频映射」。没有可用的复核视角、或视频元数据不足以定位时是空列表 `[]` |
| `video_error` | 仅当 `video_segments` 解析失败时存在的字符串，说明失败原因（如未配置复核视角、缺少 `to_timestamp`）。它不改变 Filter 判定 |
| `preprocess` | 姿态连续化、角色冲突等信号诊断；reader 层失败的 failed row 里是空对象 `{}` |
| `groups` | 每个声明 group 的状态和完成后的区间快照 |
| `stages` | 每个 Filter 聚合后的顶层状态（`pass`/`filter`/`failed`/`skipped`）与逐 slice audit；`effective_status` 只出现在各 slice 内 |
| `error` / `errors` | 仅 failed row 存在的脱敏错误信息。`errors` 数组元素有两种形状：stage 失败是 `{"group", "stage", "segment", "error"}`，reader/episode 级失败是 `{"scope", "error"}` |
| `nonfinite_fields` | 仅当行内出现过 NaN/Inf 时存在。这些值写盘前被置为 `null`，被置空的字段路径（如 `stages.quality.slices[0].metrics.score`）按字典序记录在这里 |

`keep_segments` 是 DFP 的最终区间契约。DFP 不保存训练样本起点，也不接收
prediction horizon、observation history 或采样 stride。训练仓库必须对每个
半开区间 `[start, end)`，结合自己的模型超参数计算可采样起点，并保证一个
样本所需的全部帧都落在同一个 kept segment 内。

### Group 与 slice audit

```json
{
  "groups": [
    {"group": "trim", "status": "completed", "segments_after": [[10, 50]]},
    {"group": "quality", "status": "filtered", "segments_after": []}
  ],
  "stages": {
    "motionless": {
      "status": "pass",
      "slices": [
        {
          "segment": [0, 80],
          "status": "pass",
          "effective_status": "pass",
          "metrics": {"preprocessing": {"interpolation": "none"}}
        }
      ]
    },
    "late_stage": {"status": "skipped", "reason": "upstream_filtered"}
  }
}
```

- `segment`、event 的 `frame_index` 和最终 `keep_segments` 都使用原始 episode 坐标。
- Slice 的 `status` 是 Filter 的原始判定，取值有五种：`pass`、`filter`、`not_applicable`、
  `failed`、`skipped_short_slice`；`effective_status` 是应用 not-applicable 策略之后的结果，
  只会是 `pass`/`filter`/`failed`。策略解析过的 slice 会在 `metrics` 里额外写入
  `na_resolved`，记录当时生效的策略（`keep` 或 `filter`）。
- `skipped_short_slice` 表示 slice 短于 `min_slice_frames`、Filter 未被调用，解析为 pass：
  frame 单位的 Filter 原样保留该区间；episode 单位的 Filter 只是跳过它，不贡献任何证据。
  这种 slice row 没有 `metrics` 键。
- 失败的 group 的 `segments_after` 为 `null`；成功做出过滤决定的 group 的 `segments_after`
  为 `[]`；被跳过的 group 同样是 `null`，并带 `reason`。
- 被跳过的 stage 记录只有 `status` 和 `reason` 两个键，没有 `slices`。后续 group 与 stage
  被跳过的原因只有 `upstream_failed` 和 `upstream_filtered` 两种。
- Filter 抛异常时，对应 slice row 会带脱敏后的 `error` 字符串，stage row 的 `error` 是各
  slice 错误用 `; ` 拼接的结果。

顶层 `preprocess` 始终描述 parent episode 的 canonical 构建（reader 层失败的 failed row 例外，此时为 `{}`）；Filter 的局部插值审计位于对应 slice 的 `metrics.preprocessing`，不会覆盖前者。

## Event row

`events.jsonl` 保存高粒度诊断。Filter 用事件（event）记录自己的判定依据：命中的帧、被裁剪的区间，
或"证据不足、无法判定"。所有 stage 的事件写进同一个文件，用 `stage` 区分。下面是一条事件的前缀字段：

```json
{
  "episode_index": 1,
  "frame_index": 40,
  "stage": "sudden_change",
  "signal": "state",
  "dim": 0,
  "event_type": "sudden_change_flag",
  "seq": 0
}
```

事件按 `(episode_index, frame_index, stage, signal, dim, event_type, seq)` 全序排列。多个内容相同前缀的事件通过 canonical body 排序后分配 `seq`。上例只展示了排序前缀：内置 Filter 写出的事件另外都带 `length` 和一组复核字段（`error_reason`、`video_key`、`video_time_range`），部分 stage 还带自己的字段，见下文「人工质检事件与证据」。

事件行与 episode row 一样会做非有限值清理：payload 里的 NaN/Inf 写盘前被置为 `null`，被置空的字段路径记录在该行的 `nonfinite_fields` 里（仅在出现过 NaN/Inf 时存在）。

## Summary

```json
{
  "total": 9,
  "kept": 6,
  "filtered": 3,
  "failed": 0,
  "kept_frames": 450,
  "per_stage": {
    "trend_alignment": {"pass": 6, "filter": 3}
  },
  "partition": {"num_shards": 4, "completed_shards": 4, "complete": true}
}
```

`kept_frames` 是所有 `keep_segments` 长度之和，不是可训练样本数量。`per_stage` 统计的是各
stage **顶层** status 的出现次数，桶键除了 `pass`/`filter` 还可能是 `failed` 和 `skipped`——
上例只是恰好没有失败或被跳过的 stage。`partition.complete` 为
`false` 时说明这是一次 `--allow-incomplete` 聚合的部分结果——见下节。

## manifest.json

`manifest.json` 是 `OUT/<dataset>/` 的完成标记：写入即代表这次运行/聚合成功结束，也是判断
重跑该怎么处理的依据。

```json
{
  "schema_version": 8,
  "dataset": {
    "name": "my_dataset",
    "root_uri": "/path/to/datasets/my_dataset",
    "episodes": 128,
    "frames": 45210,
    "meta_files": 6
  },
  "config": {"dataset": "...", "partition": "...", "groups": "...", "min_slice_frames": 1},
  "partition": {"num_shards": 1, "completed_shards": 1, "complete": true},
  "created_at": "2026-08-11T14:30:52Z"
}
```

| 字段 | 含义 |
| --- | --- |
| `schema_version` | `episodes.jsonl`/`events.jsonl` 的行 schema 版本；重跑/聚合时与当前 dfp 版本的 `OUTPUT_SCHEMA_VERSION` 比对，不一致视为过期 |
| `dataset.name` | 数据集名。经由 `dfp collection` 处理时是数据集的叶子目录名，**不等于** `OUT/` 下的相对路径 |
| `dataset.root_uri` | 数据集根 URI 的**脱敏副本**（凭据形状的内容已替换为 `<redacted>`），与 `config.dataset.root_uri` 逐字节一致 |
| `dataset.episodes` / `dataset.frames` | 数据集状态的可读指纹，重跑时用来判断数据集是否变化 |
| `dataset.meta_files` | `meta/` 下的文件数，仅供审计记录，**不参与**重跑比对（见下） |
| `config` | 完整 resolved config（脱敏后的快照）；`run` / `aggregate` 的重跑判定都基于逐字段明文比对它。`dfp run-files` 写出的 config 另含四个键：`partition.strategy`（固定为 `"file_queue"`）、`implementation_sha256`（已安装的 `dfp` 源码摘要）、`resources_sha256`（Filter 引用的本地模型、相机标定和 mesh 文件的内容摘要）、`input_snapshot_sha256`（输入对象快照的摘要） |
| `partition.complete` | 是否覆盖了全部 shard；`false` 只会出现在 `--allow-incomplete` 聚合的结果里 |
| `partition.completed_shards` | `dfp aggregate` 重跑判定还会比对它（见下一节）；`dfp run` 直出模式写入的值恒等于 `num_shards`，且直出模式的重跑判定不比对该字段 |
| `execution` | 只有 `dfp run-files` 写入：`{"strategy": "file_queue", "files": <数据文件数>, "devices": [...], "identity": "<作业身份摘要>"}`。`run` / `aggregate` 的 manifest 没有这个键 |
| `created_at` | 写入时间（UTC，`YYYY-MM-DDTHH:MM:SSZ`），仅供参考，不参与任何比对 |

`dataset.meta_files` 被有意排除在比对之外：`meta/` 下多出一个无关文件不应该逼一次重跑。

## _COMPLETE.json

`WORK/<dataset>/shards/shard_NNNN/_COMPLETE.json` 是 shard 的完成标记，扮演 shard 侧的
`manifest.json` 角色：

| 字段 | 含义 |
| --- | --- |
| `shard_index` / `num_shards` | 本 shard 的编号与分片总数。`aggregate` 会校验编号与目录名 `shard_NNNN` 对应且不重复，并按 `num_shards` 找出缺失 shard |
| `episode_count` | 本 shard `episodes.jsonl` 的行数。`aggregate` 合并时逐 shard 校验实际行数与它一致，不符直接报错 |
| `dataset` | 数据集计数（`episodes`/`frames`/`meta_files`）。`aggregate` 只要求各 shard 的 `episodes` 和 `frames` 一致，不比较 `meta_files`；最终 `manifest.json` 里的 `dataset` 取编号最小的已完成 shard 的记录 |
| `output_schema_version` | 行 schema 版本，与 `manifest.json` 的 `schema_version` 是**同一个数值、不同键名**；必须等于当前 dfp 的 `OUTPUT_SCHEMA_VERSION`，且跨 shard 一致 |
| `created_at` | 写入时间，仅供参考 |

shard 目录里还有一个 `.publish.lock`：只用于串行化并发发布，发布结束后**不删除**，不参与
聚合，也不算在结果文件里——按“目录内容恰好等于四个文件”做校验或清理的脚本需要把它排除。

## 覆盖、跳过与 --force

下表适用于 `dfp run` 与 `dfp aggregate`；`dfp run-files` 的规则不同，见本节末尾。「重复执行同一条
命令会怎样」由 `manifest.json`（shard 是 `_COMPLETE.json`）里的 config 与数据集计数决定，不涉及任何哈希：

| 情况 | 行为 | 退出码 |
| --- | --- | --- |
| 目标目录不存在 | 正常写入，成功后 stdout 打印 `run complete: <path>`（`aggregate` 是 `aggregate complete: <path>`） | 0 |
| 目标目录存在，但没有可读取的标记文件（上次执行中断，或标记文件不是合法的 JSON 对象） | 覆盖重写 | 0 |
| 目标目录存在、标记文件完整，config、数据集计数、schema 版本都一致 | 跳过：打印 `results already up to date, skipping: <path>`，随后照常打印完成行 | 0 |
| 目标目录存在、标记文件完整，config、数据集计数或 schema 版本不一致 | 向 stderr 打印 `error: ...`，指出具体哪个字段不一致，并提示换一个目标路径或加 `--force` | 1 |

第三行让重复执行同一条 `dfp run` / `dfp aggregate` 天然幂等；第四行保护已分发的产物不被
静默覆盖，报错信息会指出具体哪个字段不一致——数据集计数、`completed_shards`（见下）、
schema 版本这三类不一致都会被渲染成对应字段的新旧取值，只有 config 本身确实不同时才回退到
逐字段 config diff。

`dfp aggregate` 判断「跳过」时还多比一项：已存在的 `manifest.json` 的 `partition.completed_shards`
必须等于本次聚合看到的已完成 shard 数。一份 `--allow-incomplete` 生成的 60/64 部分结果，
即使 config 与数据集计数都不变，`completed_shards` 从 60 变成 64 时也不会被当作「已是最新」
而跳过——一份不完整的结果不能被误当成完整结果，即使这样做要求重跑时多一次 `--force`
（或干脆不带 `--allow-incomplete` 补齐 shard 后再聚合一次）。

`--force` 的语义是**跳过对目标产物目录的判定、覆盖重写**，对以上四种情况都成立——包括
第三行“配置没变但就是要重算一遍”的场景。它同时是“越过不一致保护”和“跳过幂等短路”两件
事的开关。但它只作用于目标目录：`dfp aggregate` 在看目标目录之前还有一层 **shard 一致性
校验**——shard 的 `output_schema_version` 与当前 dfp 的 `OUTPUT_SCHEMA_VERSION` 不一致、
shard 之间 config／数据集计数／`num_shards`／schema 版本不一致、shard 缺失（且未加
`--allow-incomplete`）——这些校验先于 `--force` 执行，加 `--force` 也越不过去，只能重跑对应 shard。

`WORK/<dataset>/shards/shard_NNNN/` 用同一套判据：已完成（有 `_COMPLETE.json`）且 config、
数据集计数、schema 版本都一致就跳过；不一致就报错，多半是同一个 work 目录被两次不同的作业
复用了，或残留了其它版本 dfp 写出的 shard；没有完成标记就正常执行并覆盖。shard 有
`_COMPLETE.json` 但 `config.json` 缺失或不是合法 JSON 时同样报错（提示
`has a completion marker but no config to compare against`），加 `--force` 可以覆盖。k8s Pod 被
抢占重启后重新执行同一条命令，会自动跳过已完成的 shard。

### 路径不能重叠

三处目录必须互不包含，重叠会在写任何东西之前直接报错：

- `--output`/`--work` 与数据集根（本地路径时）；
- `dfp aggregate` 的 `--output` 与 `--work`：`--work W --output W` 会把四个结果文件写到
  `W/<dataset>/`，也就是已经装着 `shards/` 的那个目录。产物目录随即变成同时装着 `shards/` 的目录，
  而不是「正好四个文件、可以原样发货」的那一份；而下一次聚合读到那份 `manifest.json` 又会判定
  「已是最新」跳过，这种混入永远不会被发现。`--work W --output W/final` 这类并列写法不受影响，仍然允许；
- `dfp run --work` 与已发布的产物目录：`WORK/<dataset>/` 下出现 `manifest.json` 即视为
  被指到了产物目录，拒绝在里面种一个 `shards/`。

`dfp run-files` 也检查 `--work`、`--output` 与数据集根（本地路径时）以及 `--work` 与 `--output`
之间互不包含。此外它要求 `WORK/<dataset>/` 下既没有 `shards/` 也没有 `manifest.json`，即文件队列
不能使用分片工作目录或已发布的产物目录，否则报错。

!!! note "重复聚合不校验产物字节"

    `manifest.json` 一致只保证 config 与数据集计数一致，`aggregate` 不会重新读取或校验
    **已发布的 `OUT/<dataset>/` 产物文件**（`episodes.jsonl` 等）的内容。shard 侧不同：
    合并时会读取每个 shard 的 `episodes.jsonl`，并校验行数等于 `_COMPLETE.json` 的
    `episode_count`。已发布产物的完整性依赖文件系统权限，而不是流水线自校验——一份被
    外部篡改或截断的产物，如果 `manifest.json` 仍完好，会被判定为“已是最新”而跳过，
    篡改不会被发现。

### `dfp run-files` 的重跑规则

`dfp run-files` 写出的产物目录与上表相同，但重跑规则不同：

- **从不跳过。** 目标目录已有 `manifest.json` 时，它只比对 config 快照与数据集计数：一致就重新
  发布一次（`created_at` 随之更新）；不一致则报错
  `output differs; use a new output directory or --force`，加 `--force` 即覆盖。它不比对
  `schema_version` 和 `completed_shards`。
- **checkpoint 身份。** `WORK/<dataset>/job.json` 记录作业身份 `identity`，它是下列内容的摘要：
  resolved config、`meta/` 与 `data/` 的对象快照（含视频 stage 时还有 `videos/`）、输出 schema 版本、
  已安装的 `dfp` 源码，以及 Filter 引用的本地模型、相机标定和 mesh 文件的内容。同一个工作目录里
  身份发生变化时报错
  `checkpoint input/config/implementation changed; use a new work directory`，
  `--force` 不能越过这一检查。
- **文件级复用。** 每个数据文件的 checkpoint 校验通过且不含 `failed` episode 时直接复用，其余重算。
  stdout 的 `file queue: total=N reused=R pending=P workers=W` 给出数量，之后每个文件打印
  `file start: ...` 和 `file progress: ...` 各一行。
- **失败的 episode。** 全部文件处理完后仍有 `failed` episode 时，结果照常发布以便诊断，然后命令以
  退出码 1 结束，报错 `<N> failed episodes; results published for diagnosis, rerun to retry failed files`。

执行模型、checkpoint 内容与恢复细节见[文件队列执行](file-queue.zh.md)。

## 消费建议

1. 读取 `episodes.jsonl`，只选择 `status == "kept"`；
2. 从 `source.data_path` 定位源数据；
3. 将 `keep_segments` 交给训练仓库的 sampler；
4. 让 sampler 按当前 prediction horizon/history/stride 计算起点；
5. 将使用的 `manifest.json` 与训练产物一起归档。

## 人工质检事件与证据

每条事件由三部分组成：用于排序的前缀字段（见 Event row 一节）、`length`，以及一组供人工复核的证据
字段。证据字段由框架在 Filter 返回结果之后统一补充或填充，不改变过滤阈值、保留区间或各 stage 的判定策略。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `length` | int | 事件涉及的数据帧数，从 `frame_index` 起算：单帧事件为 1，覆盖整个 slice 的事件等于 slice 长度。内置 Filter 的事件都带这个字段；自定义 Filter 省略时按 1 处理 |
| `error_reason` | string | 供人工阅读的判定依据，包含实际指标、阈值、策略或证据不足原因；不要解析该字符串做统计。Filter 没有给出时，框架填入 `<stage>: <event_type>` |
| `video_key` | string / null | 复核相机视角：dataset 配置的 `review_video_key`，或 Filter 自己指定的相机。没有可用的复核相机时为 `null` |
| `video_time_range` | `[number, number]` / null | 首末涉及数据帧在原视频中的时间戳，单位秒，含首尾；单帧两值相同。无法定位时为 `null`，此时 `error_reason` 末尾写明"视频定位不可用"及原因 |

原视频地址不在事件里，而在 `episodes.jsonl` 的 `video_segments[].uri`（见「Episode 视频映射」）。
框架在内存中为每条事件算出 `video_uri`，写盘前把它移除：同一 episode 的事件共享同一个视频文件，
地址只需要在 episode row 里保存一次。DFP 不生成临时签名链接。

前缀字段的语义：`stage` 归类过滤器，`event_type` 区分原因类型，`episode_index` 标识 episode，
`frame_index` 从 0 开始。`dim=-1` 表示不适用。帧索引属于原 episode，不是裁剪后片段或共享视频的帧号。

示例（键按文件中的字典序排列；数值仅用于说明格式）：

```json
{"dim":0,"episode_index":0,"error_reason":"ee_position[0]；alpha=0.1，q1=-1，q99=1，允许范围=[-1.2, 1.2]；起始帧65的值=2.4；最大超限帧80，值=3.1，超限幅度=1.9","event_type":"extreme_value_interval","frame_index":65,"length":16,"seq":0,"signal":"ee_position","stage":"extreme_value","video_key":"observation.images.top","video_time_range":[12.166666667,12.666666667]}
```

部分 stage 在事件上附加自己的字段：

| 字段 | 出现在 | 含义 |
| --- | --- | --- |
| `sample_status` | `VideoStateConsistencyFilter` | 被检查的采样帧的状态：`unavailable`（缺视频帧、关节状态无效或渲染面积不足）或 `anomaly`（渲染出的机械臂轮廓与分割结果不一致） |
| `representative_root` / `representative_episode_index` | `EpisodeSimilarityFilter` | 因轨迹相似被剔除时，作为代表保留下来的那条 episode 所在的数据集根 URI 与编号 |
| `distance` / `distance_threshold` | `EpisodeSimilarityFilter` | 归一化特征距离与判定阈值 |
| `statistics_sha256` | `EpisodeSimilarityFilter` | 相似度统计文件的摘要 |

### 各 filter 的证据

十个内置 Filter 都会写事件。下表列出每个 Filter 的事件类型和证据内容：

| Filter | `event_type` | 证据内容 |
| --- | --- | --- |
| `ExtremeValueFilter` | `extreme_value_interval` | 每个超限区间一条：alpha、q1/q99、上下界、区间起始值、最大超限值及帧号、非有限值数量；无效维度明确说明按策略处理 |
| `SuddenChangeFilter` | `sudden_change_flag` | 每个命中的帧和维度一条：该帧的残差、加速度、jerk 及各自阈值、组合判定关系；标明指标来自预处理信号 |
| `VideoQualityFilter` | `black`、`missing_or_undecodable`、`static_candidate` | 按相机分别给出黑帧、缺失或无法解码的区间、静止候选区间，说明亮度与差分阈值、持续时间、保护策略及 `report_only` |
| `InstructionConsistencyFilter` | `instruction_scene_misaligned`、`instruction_scene_uncertain` | 原始指令、模型结论和理由、参与视角；仅检查首帧场景与指令的矛盾。结论为 `uncertain` 的事件同样可以复核；请求失败记为执行失败，不产生质量事件 |
| `TrendAlignmentFilter` | `trend_alignment_review`、`trend_evaluation_unavailable` | 逐 comparison、逐维度给出 DA、阈值、lag、相关性和策略结果；范围代表参与统计的片段，不代表逐帧异常 |
| `FKConsistencyFilter` | `fk_consistency_review`、`fk_evaluation_unavailable` | 按机械臂给出统计量、位置与旋转误差及阈值、有效和无效采样数；范围代表参与统计的片段 |
| `MotionlessTrimFilter` | `motionless_trim_head`、`motionless_trim_tail`、`motionless_episode_filter`、`motionless_full_static_span` | 实际裁剪的头尾片段；导致整段被过滤的静止、长度策略及参数；`full_episode` 下（默认）还包括 episode 内部被删除的每个静止段 |
| `HumanMotionTrimFilter` | `human_motion_trim_head` | 依据双手位置与旋转找到的共同运动结束点，以及被裁掉的头部帧数和秒数 |
| `VideoStateConsistencyFilter` | `missing_video_frame`、`invalid_joint_state`、`insufficient_rendered_area`、`low_video_state_overlap` | 被检查的采样帧、IoU 与阈值；只评估了采样帧，未采样的帧不在结论内 |
| `EpisodeSimilarityFilter` | `episode_similarity_duplicate` | 整条 episode 因 state 轨迹相似被剔除：保留代表的根 URI 与 episode 编号、归一化特征距离与阈值 |

`evaluation_unavailable` 由框架生成：任何 Filter 对一个 slice 返回 `not_applicable` 且没有附带事件时，
框架补上一条，范围是整个 slice，`error_reason` 为"无法完成有效判定：`<na_reason>`；不是已确认的质量
异常。"。`trend_evaluation_unavailable` 和 `fk_evaluation_unavailable` 代表证据不足。静止候选、
`report_only` 的判定和趋势警告（`warn`，只写日志和 metrics，不写事件）都可能出现在最终保留的 episode
中。人工复核事件不等价于最终的丢弃结果。

### 视角选择与定位

视频质量事件使用命中的相机；指令事件使用配置里的第一个相机，理由中列出所有参与视角；其余事件使用
dataset 配置的复核相机：

```yaml
review_video_key: observation.images.top
```

未配置时，只有运行配置中恰好只有一个视频视角，或数据集只声明一个视频视角，才自动选取。多视角有歧义时
`video_key` 为 `null` 并说明原因，不随意猜相机。

定位复用 LeRobot 视频元数据：视频文件路径、episode 的 `from_timestamp` 和数据行的 `timestamp`（缺失时
按数据 fps 回退），不下载或额外解码视频。区间只携带首末时间，不包含完整的逐帧时间表；区间内部的精确
逐帧定位需要读取原数据的时间戳，不能假设视频帧率与数据 fps 相等。极值区间携带起始帧和最严重帧的值，
不展开每帧数值，避免事件体积膨胀。

### 视频索引列

事件和 episode 的视频定位都依赖 `meta/episodes/*.parquet` 里的视频索引。reader 按下面的列名查找，每个
数据集只需要其中一组：

| 列名形式 | 示例 |
| --- | --- |
| `videos/<video_key>/<列>` | `videos/observation.images.top/from_timestamp` |
| `video/<列>` | `video/from_timestamp` |
| 不带前缀的 `<列>` | `from_timestamp` |

`<列>` 是 `chunk_index`、`file_index`、`from_timestamp`、`to_timestamp` 之一。缺少 `chunk_index` 或
`file_index` 时按 `chunks_size` 推算，缺少 `from_timestamp` 时取 0；缺少 `to_timestamp` 时无法给出 episode
的完整时间边界，`video_segments` 为空列表并带 `video_error`（如
`ValueError: missing exclusive video to_timestamp`）。依赖视频内容的 Filter 仍按数据行的时间戳定位帧，
不受影响。

## Episode 视频映射

每个 episode row 都带 `video_segments`，元素为 `uri`、`frame_range`、`time_range`：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `uri` | string | 源视频地址，即数据集根 URI 与视频相对路径的拼接。本地数据集是文件路径；S3 数据集保持 `s3://your-bucket/prefix/videos/...` 的形式，带 section 时是 `mys3:s3://your-bucket/prefix/videos/...`。凭据形状的内容已被脱敏 |
| `frame_range` | `[int, int]` | `[0, episode 长度]`，相对原 episode，左闭右开 |
| `time_range` | `[number, number]` | 上述帧范围在源视频中的起止秒数，相对源视频，左闭右开：起点是该 episode 第一行的时间戳，终点是视频索引里的 `to_timestamp` |

当前 LeRobot 标量视频索引为每个 episode 给出一段，支持多个 episode 共享同一个视频文件。地址只用于定位，
不保证浏览器可以直接播放；私有对象存储需要自行接入鉴权或媒体服务。

媒体映射使用真实的行时间戳和视频元数据里的 `to_timestamp`；缺少结束时间，或边界不包含全部帧时，
`video_segments` 为空列表并带 `video_error`，不影响 Filter 判定。读取失败的 episode（`failed`）保留空
列表，没有 `video_error`。复核视角沿用 `dataset.review_video_key`。事件里的 `video_time_range` 是事件首末
帧的时间，包含末帧。

格式上使用列表是为多文件消费预留能力；当前 reader 不推测跨文件关系：同一个 episode 在视频索引里出现两次
会显式报错，而不是让后一个文件覆盖前一个。非标准的跨文件来源需要提供明确的片段索引后才能处理。

当前 `OUTPUT_SCHEMA_VERSION` 为 9。其它版本 dfp 写出的分片必须用当前版本重跑，不能混合聚合，`aggregate`
会直接拒绝。参考验证：`tests/unit/test_review_episode_media.py`。

人工复核工具同时读取同一次运行的 `episodes.jsonl` 与 `events.jsonl`，用 `episode_index` 关联两者。
