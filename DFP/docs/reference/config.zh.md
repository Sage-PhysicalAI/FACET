[English](config.md) | [简体中文](config.zh.md)

# 配置字段参考

本页是顶层字段速查。Filter 的详细参数与边界行为见各自页面。

## RunSchema

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `dataset` | string | 是 | dataset YAML 路径；相对路径按 run YAML 所在目录解析，也可以写绝对路径 |
| `output_root` | string | 是 | 必须是非空白字符串。它只被校验并复制进 resolved config 的 `execution` 快照（该快照不落盘）：不用于决定产物位置，产物目录以及"本地 dataset 与输出目录不能互相包含"的校验都只作用于 CLI 的 `--output`/`--work`；不写入 `manifest.json`，不参与重跑比对，也不出现在 `dfp inspect` 的输出里 |
| `partition.num_shards` | int ≥ 1 | 是 | 确定性 work-item 分片数；`dfp run --output` 要求它为 1 |
| `executor.kind` | `serial\|pool` | 是 | 默认 executor；`dfp run --executor` 可以覆盖 |
| `executor.workers` | int ≥ 1 | 是 | 默认 worker 数；`dfp run --workers` 可以覆盖 |
| `pipeline` | list[group] | 是 | 按声明顺序执行的 group 列表。省略 `pipeline` 或写成 dict 时报 `TypeError: pipeline must be list`；写成空列表时报 `ValueError: pipeline must contain at least one group`。必填性来自语义校验，而非 schema 的 MISSING 机制 |
| `min_slice_frames` | int ≥ 1 | 否 | 小于此长度的 slice 不调用 Filter，审计为 `skipped_short_slice`；frame 级 Filter 会原样保留该区间，episode 级 Filter 只是跳过、不产生任何证据；默认 1 |

Group declaration：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `group` | string | group 名称，必须匹配 `^[A-Za-z0-9_-]+$`，在一次 run 内唯一 |
| `stages` | mapping | 非空的 stage name → declaration；stage 名称必须匹配 `^[A-Za-z0-9_-]+$`，并跨 group 全局唯一 |

Stage declaration：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `type` | string | 注册的 Filter 类名。Filter YAML 可以带一个 `type` 字段，它必须与这里的值相同，否则报错 |
| `config` | string | Filter YAML 路径；相对路径按 run YAML 所在目录解析，也可以写绝对路径 |
| `overrides` | mapping | 本次运行专属的 Filter 覆盖，默认 `{}` |

```yaml
pipeline:
  - group: trim
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
  - group: quality
    stages:
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
min_slice_frames: 1
```

> Group 按声明顺序执行。同一 group 内的 stage 独立评估相同的输入 slices，帧级保留区间在 group 末尾求交。Group 与 stage 名称必须匹配 `[A-Za-z0-9_-]+`；两者在一次 run 内唯一，stage 名称还跨 group 全局唯一。Dotlist（命令行末尾的 `a.b=value` 形式参数）按前缀路由：`dataset.` 前缀进 dataset 层（如 `dataset.name=`、`dataset.root_uri=`），`pipeline.<stage>.<parameter>` 进对应 stage 的 Filter 层，其余键一律按 RunSchema 进 run 层——因此除 `min_slice_frames` 外，`output_root=`、`partition.num_shards=`、`executor.kind=`、`executor.workers=` 乃至 `dataset=`（重指 dataset YAML 路径）都可以覆盖。`pipeline.<stage>.<parameter>` 是受支持的 Filter 覆盖形式；通过 dotlist 改写 group 的顺序或成员不受支持。

> `pipeline` 必须是 list，dict 式写法会被拒绝。输出 schema 的版本号是 `dfp/io/results.py` 中的 `OUTPUT_SCHEMA_VERSION`；group 顺序、边界、名称和 `min_slice_frames` 都写入 resolved config，并参与重跑比对。

训练 horizon、history 和 stride 不属于 RunSchema。DFP 只输出
`keep_segments`，训练仓库负责从这些区间派生样本起点；run YAML 中不接受名为
`window` 的字段，严格 schema 会拒绝它。

## DatasetSchema

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | portable string | 是 | 作为输出路径组件的数据集名；也写入 resolved config，参与重跑比对 |
| `root_uri` | string | 是 | 本地目录或 `[section:]s3://bucket/prefix`；写法见[配置一个数据集](../configuration.zh.md#数据集路径) |
| `duplicate_episode_policy` | `error\|first\|last` | 否（默认 `error`） | 重复 episode 的解析策略 |
| `signals` | mapping | 是 | 命名 canonical signals。schema 层允许省略（默认 `{}`），但配置校验强制它非空，实际必填 |
| `review_video_key` | string / null | 否（默认 `null`） | 复核定位使用的视频 feature 键，例如 `observation.images.cam`；必须是 null 或非空白字符串。为 `null` 时先取所有 Filter 配置中唯一的 `video_keys`，再取数据集中唯一的视频 feature，都不唯一时不做复核定位。写入 resolved config，参与重跑比对 |
| `filter_overrides` | mapping | 否（默认 `{}`） | 数据集专属的 stage 参数覆盖；键必须是 pipeline 中声明的 stage 名的子集，出现未知键会直接报错 |

## SignalSpecSchema

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `source_key` | string | 必填 | LeRobot feature / Parquet 列名，不能为空 |
| `include_dims` | list[int] / null | null | 选择和重排原始维度；不允许重复，元素必须是非负 int（bool 不接受） |
| `scale` | list[float] / null | null | 逐维乘法；元素可写 int（bool 不接受），且必须有限 |
| `dim_names` | list[string] / null | null | 覆盖选择后的名称 |
| `roles` | list[string] / null | null | 覆盖 role 推断；只检查长度与类型，不校验取值 |
| `orientation` | list[object] | `[]` | 姿态 group 列表 |

Orientation group：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dims` | contiguous list[int] | `[]` | 选择后坐标系下的连续升序区间，长度必须等于 `representation` 的输入宽度（rpy/rotvec 为 3，quaternion 为 4）。默认值是空列表，但空列表在加载信号布局时被拒绝，实际必填 |
| `representation` | `rpy\|rotvec\|quaternion` | 必填 | |
| `unit` | `rad\|deg` | `rad` | |
| `quat_order` | `xyzw\|wxyz` | `xyzw` | |
| `output_name` | string / null | null | 为 null 时输出名依次回退：该组各维名的最长公共点分前缀 → `orient{k}`（k 为按 `dims[0]` 升序的组序号） |

## Filter schema

- [Sudden Change 参数](../filters/sudden-change.zh.md#sudden-change-config)
- [Motionless Trim 参数](../filters/motionless.zh.md#motionless-config)
- [Trend Alignment stage 与 comparison 参数](../filters/trend-alignment.zh.md#trend-stage-config)
- [FK Consistency 参数](../filters/fk-consistency.zh.md)
- [Extreme Value](../filters/extreme-value.zh.md)
- [Human Motion Trim](../filters/human-motion.zh.md)
- [Instruction Consistency](../filters/instruction-consistency.zh.md)
- [Video Quality](../filters/video-quality.zh.md)
- [Video-State Consistency](../filters/video-state-consistency.zh.md)
- [Episode Similarity](../filters/episode-similarity.zh.md)

相机 YAML（`configs/cameras/`）是 `dfp diagnose-fk` 专用的独立配置类型，不属于 run/dataset 配置；字段说明见 [FK 诊断视频](../diagnostics/fk-video.zh.md)。

## 全局安全约束

- 所有 YAML 和 dotlist 层都禁止 `${...}` interpolation；
- 任意深度出现名称包含 `access_key`、`api_key`、`secret`、`token`、`password`、`authorization`、`credential` 的字段都会拒绝。匹配不区分大小写，并且是子串匹配，因此 `max_tokens` 这类名称同样被拒绝；
- 名称字符集分三套规则：group 与 stage 名必须匹配 `^[A-Za-z0-9_-]+$`；dataset `name` 必须匹配 `^[A-Za-z0-9_.=-]+$`；signal、dimension 和 comparison 名必须匹配 `^[A-Za-z0-9_.-]+$`。dataset 与 signal 名还禁止取 `.` 或 `..`。其中维度名检查的是替换 orientation group 之后的 final 维名，在加载信号布局时执行；
- bool 不会被当作 int；数值阈值必须满足各 Filter 的有限范围；
- 输出和输入本地目录必须彼此独立。
