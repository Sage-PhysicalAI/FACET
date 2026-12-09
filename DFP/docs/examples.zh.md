[English](examples.md) | [简体中文](examples.zh.md)

# 示例结果

测试中的 frozen dataset 包含 9 个 episode，覆盖正常轨迹、孤立 spike、静止头尾、动作错位、完全静止、整维 NaN、过短轨迹，以及内部缺口和边界缺失。

<div class="metric-row">
  <div class="metric"><strong>9</strong> episodes</div>
  <div class="metric"><strong>6</strong> kept</div>
  <div class="metric"><strong>3</strong> filtered</div>
  <div class="metric"><strong>450</strong> kept frames</div>
</div>

这些结果使用以下 ordered-group 配置：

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

> Group 按声明顺序执行。同一 group 内的 stage 独立评估相同的输入 slices，帧级保留区间在 group 末尾求交。Group 与 stage 名称必须匹配 `[A-Za-z0-9_-]+`；两者在一次 run 内唯一，stage 名称还跨 group 全局唯一。Filter 参数覆盖仍写作 `pipeline.<stage>.<parameter>`。Dotlist 可以设置顶层 `min_slice_frames`；通过 dotlist 改写 group 的顺序或成员不受支持，它们只在 YAML 里声明。

--8<-- "docs/assets/images/filter-effects.svg"

## 孤立 spike：只删除一帧

Episode 1 的 `state[40, 0]` 被人工加入一个大 spike。Sudden Change 生成一条事件，下面是 `events.jsonl` 中的这一行（键已按字典序排列）：

```json
{"dim":0,"episode_index":1,"error_reason":"state[0] 帧40突变；残差=4.98599931（阈值0.08），加速度差分=9.97042339（阈值0.16），jerk差分=14.956961（阈值0.25）；判定：残差超限且加速度差分或jerk差分超限；指标基于本过滤器插值和平滑处理。 视频定位不可用：未配置复核视角或未提供媒体上下文。","event_type":"sudden_change_flag","frame_index":40,"length":1,"seq":0,"signal":"state","stage":"sudden_change","video_key":null,"video_time_range":null}
```

`episode_index`、`frame_index`、`stage`、`signal`、`dim`、`event_type` 六个键加上 `seq` 构成排序前缀；`length` 是涉及的帧数，`error_reason` 是供人阅读的判定依据。这个测试数据集没有配置复核相机，所以 `video_key` 和 `video_time_range` 是 `null`，原因附在 `error_reason` 末尾。各字段的完整说明见[理解输出](outputs.zh.md)。

最终不是删除整个 episode，而是得到：

```json
{
  "status": "kept",
  "keep_segments": [[0, 40], [41, 80]]
}
```

无论模型采用什么 prediction horizon，下游采样都不能跨过第 40 帧。训练仓库
应根据自己的 horizon、history 和 stride，分别在两个 kept segment 内计算起点。

## 静止头尾：保留运动主体

Episode 2 的前 20 帧和后 20 帧保持静止。Motionless Trim 检出活动转换并应用 2 帧 pre/post roll。
下面前四个字段取自 `stages.motionless.slices[0].metrics`，`keep_segments` 是 episode 顶层字段，
这里并排展示以便对照（`episodes.jsonl` 里不存在这样一个混合对象）：

```json
{
  "first_active": 20,
  "last_active": 78,
  "trimmed_head": 18,
  "trimmed_tail": 18,
  "keep_segments": [[18, 82]]
}
```

头部端点 18 = `first_active`(20) − `pre_roll`(2)。尾部端点 82 = `last_active`(78) + 2 +
`post_roll`(2)：`active[t]` 描述 `t → t+1` 的转移，半开区间要把 `t+1` 也包进来，因此在
post roll 之外还有固定的 +2 修正。

## Action 错位：整条 episode 拒绝

Episode 3 的 action 被循环平移。各关节最佳 lag 为 `-5..-7`，表示 state 看起来先于 action 变化，违反 `leads_state` 语义。下面是单个维度的诊断记录，取自
`stages.trend_alignment.slices[0].metrics.comparisons.<comparison 名>.dims."0"`：

```json
{
  "lag": -5,
  "corr": 0.9985,
  "da": 0.8919,
  "reason": "state_leads",
  "status": "fail"
}
```

这里相关性很高仍然会失败：相关性用于定位 lag，真正的通过条件还包括时序方向和 directional agreement。

## 完全静止与过短轨迹

这两类通常返回 `not_applicable`，最终结果由 Filter 的 `not_applicable_policy` 决定：

- Sudden Change 和 Motionless 默认 `keep`；
- Trend Alignment 默认 `filter`，因为没有足够证据证明 state/action 对齐。

因此“不适用”不是一个隐含 pass。每个 Filter 或 comparison 都必须显式选择保守还是宽松策略。
注意 `not_applicable` 只会出现在 slice 的 `status` 里：写盘前策略已把它解析为
`effective_status` 中的 `pass` 或 `filter`——见[理解输出](outputs.zh.md#group-与-slice-audit)。

有一个例外值得单独配置：单臂任务中静止的那条臂。当某个 comparison 的所有
mandatory 维都因 `low_motion` 被跳过（`na_reason` 为
`mandatory_dims_low_motion`）时，state 与 action 双方都静止，这本身就是对齐一致的
证据。此时结果由 comparison 的 `low_motion_policy` 决定，设为 `keep` 即可避免右臂
正常、左臂静止的 episode 被整条过滤。
