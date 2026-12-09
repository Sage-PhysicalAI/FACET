---
hide:
  - navigation
  - toc
---
[English](index.md) | [简体中文](index.zh.md)


<div class="hero" markdown>
<div class="hero__copy" markdown>

<span class="hero__eyebrow">Deterministic data quality pipeline</span>

# Trust the data before training on it.

DFP 是一个面向 **LeRobot V3** 数据集的过滤流水线，内置十种 Filter，覆盖轨迹、运动学、极值、指令与视频质量，输出可审计的 episode 决策、保留帧区间和人工复核证据。数值过滤可复现，外部 VLM 响应通过缓存复用。

<div class="hero__actions" markdown>
[5 分钟开始 :material-arrow-right:](getting-started.zh.md){ .md-button .md-button--primary }
[理解 Filters](filters/index.zh.md){ .md-button }
[端到端示例](tutorial.zh.md){ .md-button }
</div>

</div>
<div class="hero__image" markdown="span">

![DFP pipeline overview](assets/images/pipeline.svg)

</div>
</div>

## DFP 做什么

<div class="grid cards" markdown>

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } **识别轨迹异常**

    ---

    用稳健统计量检测孤立突变，保留异常前后的有效帧段，而不是只能整条删除。

-   :material-content-cut:{ .lg .middle } **裁掉无效静止区间**

    ---

    从实际有限值转换中估计运动强度，安全地裁剪 episode 头尾的等待帧，再删除中间较长的静止停顿。

-   :material-swap-horizontal:{ .lg .middle } **验证 state/action 对齐**

    ---

    同时检查相关性、最佳时延和运动方向一致率，发现动作记录滞后或语义不匹配。

-   :material-fingerprint:{ .lg .middle } **发布可复现结果**

    ---

    Resolved 配置与数据集计数写入产物目录（直出模式为 `manifest.json`，分片模式为
    `config.json` + `_COMPLETE.json`）；重复执行同一条命令会先比对配置、数据集计数与
    schema 版本，一致就跳过，不一致就报错。加 `--force` 可以跳过比对、无条件覆盖。

</div>

## Pipeline 分组

run YAML 用 `pipeline` 描述一次运行：它是一个 group 列表，每个 group 含若干 stage，每个 stage 对应一个 Filter（一种检查规则）及其配置。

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

> Group 按声明顺序执行。同一 group 内的 stage 独立评估相同的输入 slices（slice 是交给 Filter 评估的一段连续帧区间），帧级保留区间在 group 末尾求交。Group 与 stage 名称必须匹配 `[A-Za-z0-9_-]+`；两者在一次 run 内唯一，stage 名称还跨 group 全局唯一。Filter 参数覆盖仍写作 `pipeline.<stage>.<parameter>`。Dotlist（命令行末尾的 `a.b=value` 形式参数）可以设置顶层 `min_slice_frames`；通过 dotlist 改写 group 的顺序或成员不受支持。短于 `min_slice_frames` 的 slice 不会交给 Filter 评估，而是记为 `skipped_short_slice` 并按通过处理（frame 级 Filter 原样保留该区间）。

## 一次运行会得到什么

DFP 不修改原始 Parquet。它为每个 episode 输出：

- `kept`、`filtered` 或 `failed` 状态；
- 依次通过所有 group 的 `keep_segments`；
- 每个 Filter 的指标、阈值、跳过原因和诊断事件；
- 原始数据文件与全局行区间，便于回溯。

最终产物目录干净到可以直接打包分发，适合被训练任务、数据审查工具或下游索引直接消费。

`keep_segments` 是与训练 horizon 无关的半开帧区间。训练仓库结合自己的
prediction horizon、observation history 和 stride 计算样本起点，并确保一个
样本所需的全部帧都位于同一个 kept segment 内。

## 选择阅读路径

=== "第一次使用"

    从[安装与首次运行](getting-started.zh.md)开始，然后用 `dfp inspect` 检查真实数据集的信号布局；完整流程见[端到端示例](tutorial.zh.md)。

=== "调 Filter"

    先理解[Filter 如何组合](filters/index.zh.md)，再查看对应 Filter 的判断逻辑和参数建议。

=== "接入新规则"

    [实现新的 Filter](extending/new-filter.zh.md)给出了最小实现、配置 schema、注册和测试清单。

=== "部署文档"

    [Self-host 部署](self-hosting.zh.md)介绍本地预览、静态构建、Docker/Nginx 和反向代理子路径。

## 文档地图

站点包含以下页面。第一次使用 DFP 时，按上面的阅读路径走完"快速开始"即可；其余页面按需要查阅。

### 概览

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [首页](index.zh.md) | DFP 做什么、pipeline 分组规则、一次运行的产物，以及本页的文档地图 | 所有读者 |

### 快速开始

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [安装与首次运行](getting-started.zh.md) | 安装与各 Filter 的可选依赖、下载样例数据集、用 `dfp inspect` 检查配置、用 `dfp run` 跑出产物、退出码 | 第一次使用 DFP 的读者 |
| [配置一个数据集](configuration.zh.md) | 三层配置的合并顺序、run YAML 与 dataset YAML 的字段、本地与 S3 路径、重跑比对 | 要为自己的数据集写配置的读者 |
| [信号预处理](signals.zh.md) | 维度选择、缩放、姿态规范化（RPY / rotvec / quaternion）、role 推断与有效性判断 | 数据集的 feature 命名或姿态表示比较特殊的读者 |
| [端到端示例](tutorial.zh.md) | 从安装、准备数据集到运行与检查产物的完整流程 | 想照着一个完整例子操作的读者 |

### 使用指南

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [运行、分片与聚合](running.zh.md) | 单机运行、进度显示、多 shard 与 `dfp aggregate`、k8s Indexed Job、完成标记与重跑 | 要在多台机器上运行大数据集的读者 |
| [文件队列与断点恢复](file-queue.zh.md) | `dfp run-files`：多设备共用一个动态文件队列，以及可恢复的中间结果 | 要用多块 GPU 并行或断点续跑的读者 |
| [理解输出](outputs.zh.md) | `episodes.jsonl`、`events.jsonl`、`summary.json`、`manifest.json` 的字段与语义 | 要消费过滤结果的读者 |
| [示例结果](examples.zh.md) | 合成数据集上的逐 episode 判定，展示各 Filter 的效果 | 想直观了解各 Filter 输出的读者 |
| [全局分位数统计](statistics/quantile-statistics.zh.md) | `dfp compute-quantiles`，以及 Extreme Value Filter 依赖的 q1/q99 统计 | 使用 Extreme Value Filter 的读者 |
| [Episode 特征与去重](statistics/episode-similarity.zh.md) | `dfp compute-similarity`：256 维 episode 特征与全局去重决策 | 使用 Episode Similarity 的读者 |

### Filters

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [组合规则](filters/index.zh.md) | 内置 Filter 一览、group 串行执行、状态优先级、not applicable 与调参顺序 | 所有读者 |
| [Sudden Change](filters/sudden-change.zh.md) | 用稳健统计量检测轨迹中的孤立突变，保留异常前后的有效帧段 | 要裁掉轨迹突变的读者 |
| [Motionless Trim](filters/motionless.zh.md) | 从实际有限值转换估计运动强度，裁剪 episode 头尾的静止等待，并删除中间较长的静止段 | 要裁掉头尾等待帧和中间停顿的读者 |
| [Human Motion Trim](filters/human-motion.zh.md) | 仅凭双手状态识别 episode 开头的人体移动前缀并裁剪 | episode 开头带有人体移动干扰的读者 |
| [Trend Alignment](filters/trend-alignment.zh.md) | 检查 state 与 action 的相关性、最佳时延和运动方向一致率 | 要排查 action 与 state 不一致的读者 |
| [FK Consistency](filters/fk-consistency.zh.md) | 用 URDF 或 MJCF 模型做正向运动学，比对关节与末端位姿 | 有机器人模型、要校验运动学一致性的读者 |
| [Extreme Value](filters/extreme-value.zh.md) | 按数据集全局 q1/q99 检查每一帧是否越界 | 要筛出异常极值的读者 |
| [Instruction Consistency](filters/instruction-consistency.zh.md) | 用 VLM 判断首帧画面与指令是否冲突 | 有指令标注、可访问 VLM 服务的读者 |
| [Video Quality](filters/video-quality.zh.md) | 解码视频，检测黑帧、缺帧与静止候选 | 数据集带视频的读者 |
| [Video-State Consistency](filters/video-state-consistency.zh.md) | 比对机器人投影轮廓与 SAM3 掩码的重叠 | 数据集带视频、且有机器人模型的读者 |
| [Episode Similarity](filters/episode-similarity.zh.md) | 按 `dfp compute-similarity` 的全局去重决策剔除相似 episode | 要做数据去重的读者 |

### 诊断

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [FK 诊断视频](diagnostics/fk-video.zh.md) | `dfp diagnose-fk`：为已完成的结果渲染叠加 FK 的诊断视频，以及相机 YAML 的字段 | 要排查 FK Consistency 判定的读者 |

### 扩展

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [实现新的 Filter](extending/new-filter.zh.md) | 新 Filter 的 schema、校验、`evaluate()` 契约、注册与测试清单 | 要给 DFP 添加 Filter 的开发者 |
| [开发与测试](extending/development.zh.md) | 开发环境、测试布局、输出 schema 版本约束与文档站点维护 | 要向仓库贡献代码的读者 |

### 参考

| 页面 | 内容 | 建议读者 |
| --- | --- | --- |
| [CLI](reference/cli.zh.md) | `dfp` 的全部子命令、参数与输出约定 | 所有读者 |
| [配置字段](reference/config.zh.md) | RunSchema、DatasetSchema、SignalSpecSchema 的字段速查与全局安全约束 | 要查字段类型、默认值与约束的读者 |
| [Self-host 部署](self-hosting.zh.md) | 本地预览、静态构建、Docker + Nginx 与反向代理 | 要自建文档站的读者 |

!!! info "设计边界"

    DFP 只读取 LeRobot V3 数据集，不修改原始 Parquet。Video Quality、Instruction Consistency 与 Video-State Consistency 三个 Filter 需要数据集的视频文件和 `diagnostics` 可选依赖（Video-State 另需 `video-state`）；其余 Filter 只读取 `meta/` 与 `data/`。
