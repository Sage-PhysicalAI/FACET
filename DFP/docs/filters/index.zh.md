[English](index.md) | [简体中文](index.zh.md)

# Filters 如何组合

十个内置 Filter 解决不同层次的问题。“单位”是 Filter 做出决定的粒度：frame 级 Filter 输出要保留的帧区间（`keep_segments`），episode 级 Filter 对整条 episode 给出 `pass` 或 `filter`。

| Filter | 单位 | 判断对象 | 主要输出 |
| --- | --- | --- | --- |
| [Sudden Change](sudden-change.zh.md) | frame | spike、断点、非有限样本 | 多个保留帧段 + events |
| [Motionless Trim](motionless.zh.md) | frame | 先裁掉 episode 头尾的静止等待，再删除保留帧里每一段较长的静止段 | 每个运动区间一个保留帧段 + events |
| [Human Motion Trim](human-motion.zh.md) | frame | 仅凭双手状态识别疑似人体走动前缀 | 一个保守裁剪后的帧段 + events |
| [Trend Alignment](trend-alignment.zh.md) | episode | state/action 方向与时延 | 整条 pass/filter |
| [FK Consistency](fk-consistency.zh.md) | episode | joint FK 与 logged EE pose | 可选的整条 pass/filter |
| [Extreme Value](extreme-value.zh.md) | frame | 全局 q1/q99 外的极值 | 保留帧段 + 超限证据 |
| [Instruction Consistency](instruction-consistency.zh.md) | episode | 首帧场景与指令的明显冲突 | VLM 结论与理由，默认只报告 |
| [Video Quality](video-quality.zh.md) | frame | 黑帧、缺帧与静止候选 | 异常区间，默认只报告 |
| [Video-State Consistency](video-state-consistency.zh.md) | episode | URDF 机器人投影与 SAM3 掩码重叠 | 多视角 IoU、坏帧证据，默认只报告 |
| [Episode 相似过滤](episode-similarity.zh.md) | episode | 与全局去重决策的匹配 | 整条 pass/filter，重复 episode 被剔除 |

--8<-- "docs/assets/images/filter-effects.svg"

## 串行 Group、组内独立评估

run YAML 的 `pipeline` 是一个 group 列表，每个 group 包含若干 stage，每个 stage 声明一个 Filter（`type` 加一份 filter YAML）。Group 按声明顺序执行。进入一个 group 时，当前每个保留区间都被切成一个 slice（episode 的只读片段）；同一 group 内的全部 stage 接收相同的 slices、彼此独立评估，frame 级 stage 的 `keep_segments` 在 group 末尾与输入区间求交，交集作为下一个 group 的输入：

```text
raw episode → Group 1（same slices，结果求交）
            → 从保留区间的 raw matrix 重建 slices
            → Group 2（same rebuilt slices，结果求交）
```

因此 group 顺序会改变行为，同一 group 内 stage mapping 的书写顺序不会——框架总是按 stage 名称排序执行。下游 stage 产生的 segment 和 event frame index 都会映射回原 episode 坐标。

## 命名与参数覆盖

- group 名与 stage 名只能使用 `A-Za-z0-9_-`，且不能为空；
- group 名在同一条 pipeline 内唯一；stage 名在整个 pipeline 内唯一（跨 group 也不能重名，因为结果中的 stage 记录和 event 的 `stage` 字段都按 stage 名索引）；
- `pipeline` 至少包含一个 group，每个 group 至少包含一个 stage。

Filter 参数可以在四个地方设置，后者覆盖前者：filter YAML、dataset YAML 的 `filter_overrides.<stage>`、run YAML 中该 stage 的 `overrides`，以及命令行 dotlist `pipeline.<stage>.<parameter>`。dotlist 支持的覆盖形式是按 stage 名改写 Filter 参数；通过 dotlist 改写 group 的顺序或成员不受支持。细节见[配置一个数据集](../configuration.zh.md)。

## 状态优先级

一个 group 会运行其全部 stage，然后按以下优先级合并：

1. 任一 stage 为 `failed` → group 与 episode 为 `failed`；
2. 否则任一 episode stage 为 `filter` → group 与 episode 为 `filtered`；
3. 否则把当前输入区间与全部 frame stage 的 `keep_segments` 求交；
4. 交集为空 → `filtered`；非空则交给下一个 group。

一旦 group failed 或 filtered，后续的 group 与 stage 都不会被调用，并分别记录 `upstream_failed` 或 `upstream_filtered`。

`min_slice_frames` 是 run YAML 的顶层参数（默认 `1`，必须为 `>= 1` 的整数）。短于它的 slice 不调用 Filter，并在 slice audit 中记录 `status: "skipped_short_slice"`、`effective_status: "pass"`：对 frame 级 Filter 该区间被完整保留，对 episode 级 Filter 它只是被跳过、不贡献任何证据。

Frame Filter 的 `PASS` 必须带至少一个合法半开区间；Episode Filter 的 `keep_segments` 必须是 `null`。框架会严格校验第三方 Filter 的返回值。Filter 在 `evaluate` 中抛出异常，或返回值没有通过校验时，该 stage 记为 `failed`（进而使 group 与 episode `failed`）：异常信息写作 `类型: 消息`，进入 slice 与 stage 的 `error` 字段以及 episode row 的 `error` / `errors` 字段，该 slice 已经产生的 event 不写入结果。

## Filter 需要实现什么

内置 Filter 与第三方 Filter 走同一套契约，完整步骤见[实现新的 Filter](../extending/new-filter.zh.md)：

- 类属性 `unit` 声明单位：`"frame"` 或 `"episode"`；
- `evaluate(episode)` 返回一个 `StageResult(status, keep_segments, metrics, error, events)`；证据不足时用 `StageResult.na(reason, length)` 返回 `NOT_APPLICABLE`；
- 模块级变量 `FILTER_DEFINITION = FilterDefinition(...)` 把 Filter 类、配置 schema 与可选钩子（`resolve_config`、`validate_config`、`validate_runtime`、`bind_dataset`）登记到 `dfp/filters/registry.py`。

## Not applicable

Filter 缺少证据时返回 `NOT_APPLICABLE`（下称 NA），例如 episode 太短、全静止、没有有效维度或相关性无法计算。对没有自带 event 的 NA slice，框架先追加一条 `evaluation_unavailable` 复核事件（覆盖整个 slice，`error_reason` 里写明 `na_reason`），再按 stage 的 `not_applicable_policy` 转换：

| policy | effective result |
| --- | --- |
| `keep` | `PASS`，保留 Filter 原本覆盖的完整区间 |
| `filter` | `FILTER` |

两种 policy 下 slice metrics 都会多出 `na_resolved`，记录当时生效的策略（`keep` 或 `filter`）。

建议按风险选择：数据清洗中的异常检测通常用 `keep` 避免误删；作为质量门槛的时序验证通常用 `filter`，要求存在正面证据才能通过。

例外：[Trend Alignment](trend-alignment.zh.md) 在每个 comparison **内部**按 policy 解析 NA，`evaluate` 从不向框架返回 stage 级 `NOT_APPLICABLE`，因此该 stage 的 slice `status` 不会出现 `not_applicable`；[Episode 相似过滤](episode-similarity.zh.md)与 [Video Quality](video-quality.zh.md) 同样不返回 stage 级 `NOT_APPLICABLE`（前者遇到无法评估的 slice 直接报错，见该页）；其他 filter 走上述框架转换。

## 调参顺序

推荐按以下顺序迭代：

1. 用 `dfp inspect --episode N` 验证最终信号维度、role 和有效性；
2. 先跑宽松阈值，查看 `events.jsonl` 和 stage metrics；
3. 调整 Sudden Change 的 role/尺度配置；
4. 调整 Motionless 的 activity contrast 与裁剪缓冲；
5. 根据机器人控制频率和控制语义校准 Trend Alignment；
6. 对已验证 URDF/frame/TCP 映射的数据集启用 FK；
7. 每次变更比较 `summary.json`，并抽查 filtered episode 的原始轨迹。

不要只优化总体 kept 比例。Filter 的目标是让具体原因可解释，并使相同输入永久得到相同输出。

完整的配置与执行步骤见[端到端示例](../tutorial.zh.md)。VLM 是外部服务，相同输入的首次响应未必确定；响应缓存避免相同请求重复调用，不保证跨模型部署版本的数值可复现性。
