[English](trend-alignment.md) | [简体中文](trend-alignment.zh.md)

# Trend Alignment Filter

`TrendAlignmentFilter` 是 episode 级质量门：它判断 action 是否与 state 的运动方向一致，并且 action 是否在合理时间上领先或同步于 state。

> Trend Alignment builds an evaluate-local filled view for each referenced signal. Motion, adjacency, lag overlap and directional agreement remain gated by the original masks, so interpolation cannot create evidence across a missing gap.

--8<-- "docs/assets/images/trend-lag.svg"

## 每维判断流程

每个 comparison 可以比较不同的 state/action signal 和维度映射。对一个可分析维度：

1. 根据 `action_semantics` 构造可比较序列；
2. 依次做 rolling median 和 rolling mean 平滑；
3. 检查运动范围与差分稳健尺度；
4. 在 `[-max_lag, +max_lag]` 搜索 Pearson 相关性最高的 lag；
5. 在最佳 lag 下计算 active transitions 的方向一致率 DA；
6. 根据 lag 和 DA 得出 pass/fail。

```text
DA = mean(sign(Δstate) == sign(Δaction))
```

接近静止的差分不会参与 DA。一个转移只要 state 差分或 action 差分**任一侧**超过各自的活动门槛（OR 语义）就算 active；门槛由各序列差分的 robust scale 与 `eps_frac` 决定，并至少为 `1e-8`。

## Action semantics

| 值 | 适用情况 | 比较方式 |
| --- | --- | --- |
| `absolute` | action 是目标位置/绝对命令 | 平滑后的 state 与 action 直接比较 |
| `delta` + `integrate` | action 是逐步增量 | 从初始 state 累加 action，再与 state 比较 |
| `delta` + `state_delta` | action 是状态变化量 | `diff(state)` 与 action 对齐比较 |
| `state_mirror` | action 实际是 state 镜像/诊断列 | 与 absolute 类似，但 `state_leads` 只记 warning |

`delta` 不能引用 orientation 输出维度（state 侧和 action 侧都不行），因为旋转向量增量不能安全地按普通标量逐维累加。

`delta` + `integrate` 模式下，积分序列的有效性是**前缀累积**的：某帧的积分值只有在初始 state 有限、且此前每一个 action 增量都有限时才有效。一次缺失会使其后所有积分样本失效，这些样本不参与 lag 和 DA 计算。

## Lag 语义

正 lag 使用 `state[lag:]` 对齐 `action[:-lag]`，表示 action 先发生，符合 `action_timing: leads_state`。

最佳 lag 的选择是确定性的：先取相关性最高的 lag；相关性并列时优先绝对值更小的 lag，仍并列时正 lag 优先于负 lag。

若最佳 lag 小于 `-allow_negative_lag`，维度失败，原因是 `state_leads`。相关性再高也不会覆盖这个时序失败。

`lag_corr_tolerance > 0` 时，如果负 lag 只比某个非负 lag 略好，Filter 可以在容差范围内选择非负候选，减少噪声导致的符号抖动。

## Comparison 配置

stage 的 `comparisons` 是一个列表，每组 comparison 可以比较不同的 signal 和维度映射：

```yaml
comparisons:
  - name: joint_abs
    state_signal: state
    action_signal: action
    dims: [0, 1, 2, 3, 4, 5]
    dim_map: null
    action_semantics: absolute
    action_timing: leads_state
    delta_compare_mode: integrate
    mandatory_dims: [0, 1, 2, 3, 4]
    optional_dims: [5]
    skip_dims: []
    gripper_dims: [5]
    threshold: null
    gripper_threshold: null
    not_applicable_policy: null
    low_motion_policy: null
```

`mandatory_dims`、`optional_dims` 和 `skip_dims` 必须互斥，且并集必须恰好等于 `dims`。comparison `name` 在 stage 内必须唯一，且只能使用可移植字符集（`A-Za-z0-9_.-`）。`gripper_dims` 必须是 `dims` 的子集。

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `name` | str | 必填 | comparison 名称 |
| `state_signal` / `action_signal` | str | 必填 | 参与比较的 signal 名，必须在 dataset YAML 中声明 |
| `dims` | list[int] | `[]`（校验要求非空） | 参与比较的 state 维度索引，非负整数、不得重复 |
| `dim_map` | map[int, int] / `null` | `null` | state dim → action dim；`null` 表示同索引。显式提供时，键集必须恰好等于全部 `dims`（含 `skip_dims`），值为非负整数且不得重复 |
| `action_semantics` | str | `absolute` | `absolute` / `delta` / `state_mirror`，见上表 |
| `action_timing` | str | `leads_state` | 目前唯一合法取值是 `leads_state`，填写其他值会直接报错 |
| `delta_compare_mode` | str | `integrate` | `delta` 语义下的比较方式：`integrate` / `state_delta` |
| `mandatory_dims` | list[int] | `[]` | 必须有分析证据的核心维度 |
| `optional_dims` | list[int] | `[]` | `state_leads` 或 `low_da` 降级为 warning 的维度 |
| `skip_dims` | list[int] | `[]` | 配置上明确跳过；仍属于 `dims`，显式 `dim_map` 也必须为它们提供条目，只是 evaluate 阶段不读取 |
| `gripper_dims` | list[int] | `[]` | 使用独立 `gripper_threshold` 的 state dims，必须是 `dims` 的子集 |
| `threshold` | float / `null` | `null` | 普通维度 DA 阈值，范围 `[0,1]`；null 继承 stage 默认值 |
| `gripper_threshold` | float / `null` | `null` | gripper 维度 DA 阈值，范围 `[0,1]`；null 时先取 stage 级 `gripper_threshold`，stage 也为 null 时回落到该 comparison 的 `threshold` |
| `not_applicable_policy` | `keep` / `filter` / `null` | `null` | comparison 无证据时 keep/filter；null 继承 stage |
| `low_motion_policy` | `keep` / `filter` / `null` | `null` | mandatory dims 全部低运动时 keep/filter；null 时先取 stage 级 `low_motion_policy`，stage 也为 null 时回落到该 comparison 的 `not_applicable_policy` |

如果所有可分析 mandatory dims 最终都没有产出分析结论，comparison 返回 NA，而不是无条件通过。NA 按原因分两支解析：

- 全部 mandatory dims 都因**低运动**被跳过 → `na_reason="mandatory_dims_low_motion"`，由 `low_motion_policy` 解析。低运动取的是 state 与 action 运动范围的最大值，两侧都静止本身就是一种一致性证据，因此单臂任务通常为它单独配置 `keep`；
- 其余情况（无相关性、DA 点不足、维度无效等）→ `na_reason="no_analyzed_mandatory_dims"`，由 `not_applicable_policy` 解析。

`mandatory_dims` 为空的 comparison 不做“必须有分析结论”的检查：即使全部维度都被跳过，它也按 `pass` 处理（`failed_dims` 为 0）。

## Stage 配置 { #trend-stage-config }

```yaml
type: TrendAlignmentFilter
not_applicable_policy: filter
low_motion_policy: null
# comparisons: 必填，至少一组，字段见上一节
threshold: 0.65
gripper_threshold: null
max_lag: 10
allow_negative_lag: 0
lag_corr_tolerance: 0.0
median_window: 5
mean_window: 7
min_length: 24
min_overlap: 16
min_da_points: 8
eps_frac: 0.02
max_bad_dims: 0
min_motion_range: 0.01
min_motion_diff_scale: 0.0
```

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `comparisons` | list | `[]`（校验要求至少一组） | comparison 列表，字段见上一节 |
| `not_applicable_policy` | `keep` / `filter` | `filter` | comparison 无证据时的默认解析策略 |
| `low_motion_policy` | `keep` / `filter` / `null` | `null` | mandatory dims 全部低运动时的默认解析策略；null 时回落到各 comparison 的 `not_applicable_policy` |
| `threshold` | float | `0.65` | 默认 directional agreement 阈值，范围 `[0,1]` |
| `gripper_threshold` | float / `null` | `null` | 默认 gripper 阈值；null 时等于普通 threshold |
| `max_lag` | int | `10` | 双向搜索的最大帧数，`>= 0` |
| `allow_negative_lag` | int | `0` | 可接受的轻微负 lag 帧数，`>= 0` |
| `lag_corr_tolerance` | float | `0.0` | 负 lag 与非负候选的相关性容差，`>= 0` |
| `median_window` | int | `5` | 第一级平滑窗口，`>= 1` |
| `mean_window` | int | `7` | 第二级平滑窗口，`>= 1` |
| `min_length` | int | `24` | comparison 所需最短 episode 长度，`>= 1` |
| `min_overlap` | int | `16` | 一个 lag 候选所需最短对齐长度，`>= 1`；此外该候选还需至少 3 个有效配对样本 |
| `min_da_points` | int | `8` | DA 判断所需最少活动点数，`>= 1` |
| `eps_frac` | float | `0.02` | 排除近静止差分的尺度比例，`>= 0` |
| `max_bad_dims` | int | `0` | comparison 允许的失败维度数，`>= 0` |
| `min_motion_range` | float | `0.01` | state/action 平滑序列的最低动态范围，`>= 0` |
| `min_motion_diff_scale` | float | `0.0` | 差分 robust scale 的最低值，`>= 0` |

参数在配置解析阶段做严格校验：stage 与 comparison 的 `threshold` / `gripper_threshold` 必须在 `[0,1]`；`max_lag`、`allow_negative_lag`、`max_bad_dims` 必须是 `>= 0` 的整数；`median_window`、`mean_window`、`min_length`、`min_overlap`、`min_da_points` 必须是 `>= 1` 的整数；`lag_corr_tolerance`、`eps_frac`、`min_motion_range`、`min_motion_diff_scale` 必须 `>= 0`。运行期（读取数据集元数据后）还会检查 `dims` 与 `dim_map` 的取值不超出对应 signal 的最终维度数。

仓库模板 `configs/filters/trend_alignment.yaml` 不含 `comparisons`：`comparisons` 要在 filter YAML 中给出，或通过 dataset YAML 的 `filter_overrides`、run YAML 的 `overrides`、命令行 dotlist 覆盖（例如 `configs/datasets/example_synth.yaml` 中的 `filter_overrides.trend_alignment.comparisons`）。覆盖方式的说明见[配置一个数据集](../configuration.zh.md)。

## 输出指标

Stage metrics 的顶层是 `preprocessing`（插值审计）和 `comparisons`，后者按 comparison 名收录各组结果：

| 键 | 含义 |
| --- | --- |
| `raw_status` | comparison 的原始判定：`pass` / `filter` / `not_applicable` / `failed` |
| `effective_status` | NA 经 policy 解析后的最终判定：`pass` / `filter` / `failed` |
| `na_reason` | 仅 NA 时存在：`too_short`、`no_analyzable_dims`、`no_analyzable_mandatory_dims`、`mandatory_dims_low_motion`、`no_analyzed_mandatory_dims` |
| `failed_dims` / `warned_dims` | 失败与降级为 warning 的维度计数 |
| `mirror_only` | 仅 `action_semantics: state_mirror` 时为 `true`，提示 lag 违规只是 warning |
| `error` | 仅该 comparison 抛异常时存在；异常被隔离，其余 comparison 仍产出诊断 |
| `dims` | 按 state dim（字符串键）收录逐维结果 |

逐维条目的 `status` 取 `pass` / `fail` / `warn` / `skip`。完成分析的维度还带 `dim_name`、`lag`、`corr`、`corr_at_lag0`、`da`、`points`、`threshold`、`motion_range`、`motion_diff_scale`。`reason` 的全集：

| reason | status | 含义 |
| --- | --- | --- |
| `configured_skip` | skip | 在 `skip_dims` 中显式跳过 |
| `invalid_dimension/state` | skip | state 侧维度无有效样本 |
| `invalid_dimension/action` | skip | action 侧维度无有效样本 |
| `low_motion` | skip | 运动范围或差分尺度低于门槛 |
| `no_valid_correlation` | skip | 没有任何 lag 候选产出有效相关性 |
| `insufficient_da_points` | skip | active 转移数不足 `min_da_points` |
| `state_leads` | fail/warn | 最佳 lag 低于 `-allow_negative_lag` |
| `low_da` | fail/warn | DA 低于该维度的阈值 |

注意 TrendAlignment 的 `evaluate` 从不向框架返回 stage 级 `NOT_APPLICABLE`：NA 在每个 comparison 内部按上述 policy 解析成 `effective_status`。因此 `episodes.jsonl` 里该 stage 的 slice `status` 只会是 `pass` / `filter` / `failed`。

## 多 Comparison

Stage 可同时配置多组 comparison，例如关节位置和 gripper 使用不同 signal。每组异常会被隔离并保留其他组诊断。

最终优先级：

```text
任一 comparison failed  → stage FAILED
否则任一 comparison filter → stage FILTER
否则 → stage PASS
```

## 调参建议

- 先根据 FPS 和控制周期设置 `max_lag`，它的单位是帧；
- 若最佳 lag 在 0 附近随机变号，可小幅增加 `lag_corr_tolerance` 或 `allow_negative_lag`；
- 高相关但 `low_da`：检查 action semantics、dim_map 和平滑窗口；
- 大量 `low_motion`：确认 signal scale，再调整 `min_motion_range`；
- 大量 `insufficient_da_points`：降低 `min_da_points` 前先确认 episode 确实包含足够运动；
- Gripper 的开闭轨迹通常稀疏，可设为 optional 并单独配置 threshold。

## 复核事件

趋势维度的 `status: warn` 只保留在 `episodes.jsonl` 的指标中（含 `warned_dims`），
每个 warning 维度打印一条 WARNING 日志，包含 episode、节点、输入片段范围、comparison、
维度和判定指标；不写入 `events.jsonl`。即使其他维度导致 comparison 过滤，也不把这些 warning 写入 events。
`status: fail` 的维度输出 `trend_alignment_review` 事件（`signal` 为 comparison 名，`dim` 为
state 维度，覆盖整个 slice）；comparison 为 NA 时输出 `trend_evaluation_unavailable` 事件。
事件范围表示参与整体统计的输入片段，不是逐帧异常定位。
失败维度可能被 `max_bad_dims` 容忍，因此最终去留仍以 episode 的判定为准。
结果文件写入后不会自动更新；修改配置后需要重新运行。
