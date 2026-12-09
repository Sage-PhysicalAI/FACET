[English](motionless.md) | [简体中文](motionless.zh.md)

# Motionless Trim Filter

`MotionlessTrimFilter` 是 frame 级 Filter，用于去掉静止帧。默认分两道工序：先像以前一样裁掉 episode 开头和结尾的静止等待，再在保留下来的帧里删除每一段较长的静止段。因此一条 episode 可能被保留成多个帧段，每个运动区间一段。`scope: head_tail` 下只跑第一道工序，即早期版本的行为。

> Motionless does not interpolate. A transition contributes motion evidence only when both adjacent original samples are finite.

## 头尾裁剪

第一道工序找到 episode 中第一个和最后一个持续运动区间，并裁掉之前与之后的静止帧。怎么区分运动和静止由 `score_mode` 决定。

### Activity score

默认模式 `score_mode: relative_quantile` 下，Filter 对 `inputs.score` 中所有有效维度计算真实相邻有限样本的绝对差分：

```text
transition[t, d] = abs(x[t + 1, d] - x[t, d])
scale[d] = max(q95(valid transitions[:, d]), abs_floor)
normalized[t, d] = transition[t, d] / scale[d]
score[t] = q80(normalized[t, valid dims at t])
```

阈值根据当前 episode 的 score 分布自适应：

```text
threshold = clip(
    q20(score) + frac × (q90(score) - q20(score)),
    floor,
    ceiling
)
```

只有同时满足下列条件才尝试裁剪：

```text
q90 - q10 >= min_range
q90 >= min_high
```

随后找到长度至少为 `min_active_run` 的活动转换段，取首尾活动位置，加上 `pre_roll` / `post_roll`，并应用最小裁剪长度与最小保留长度保护。

### 为什么使用 finite mask

Canonical signal 保留缺失值。Motionless 只用两端原始样本都有限的 adjacent transition 计算 score，并要求每个有效维度至少有 `max(2, min(8, T-1))` 个真实 transition 才参与评分；它不会跨缺口构造运动证据。

### 物理窗口模式

`score_mode: physical_window` 不再用按 episode 归一化的评分，而是用固定的物理量判断运动，安静 episode 里的传感器噪声不会被放大成运动。它以 `physical_window_seconds` 长的时间窗口（而不是单个转换）为评分单位，并需要 episode 的 FPS。容差见[物理容差](#物理容差)：只要窗口内有一组维度的偏移达到自己的容差，这个窗口就算运动：

```text
lag       = max(1, round(physical_window_seconds × fps))     # 一个窗口覆盖 lag + 1 帧
active[t] = 窗口 [t, t + lag] 内任意一组的偏移量 >= 1
```

只有窗口覆盖的帧全部有限时才评估该窗口，不会跨无效缺口做差。长度不足 `min_active_run` 的活动窗口段会被忽略。窗口本身会向前看到 `lag` 帧，所以第一个活动窗口最多比运动早开始 `lag` 帧；保留区间始终包含最后一个活动窗口的全部帧。

裁剪步骤与默认模式相同：第一个活动窗口之前保留 `pre_roll` 帧，最后一个活动窗口之后保留 `post_roll` 帧，再经过 `min_trim_frames` 与 `min_kept_frames` 保护。与默认模式不同的地方：

- `drop_all_static` 与 `drop_too_short_after_trim` 不生效。没有持续活动窗口段的 episode 返回 `NOT_APPLICABLE`（`na_reason=no_sustained_physical_activity`）；裁剪后太短的候选段整条保留（`too_short_after_trim_kept: true`）。
- `static_abs_floor`、`abs_floor`、`frac`、`floor`、`ceiling`、`min_range`、`min_high` 不参与计算，`inputs.diagnostic` 也不会评估。
- score signal 的布局必须可以被评分（见[物理容差](#物理容差)）。run 配置校验时会检查，布局不符会在读取任何 episode 之前终止运行；episode 没有有限正 FPS 时抛出 `ValueError`。

## 静止段删除

第二道工序（`scope: full_episode`，默认）在第一道工序保留的帧里，删除每一段“连续 `min_static_seconds` 以上没有任何运动”的区间。一段算不算静止只按固定的物理量判断，所以头尾那道工序用哪种评分模式都可以。在保留区间内部，它的做法和再接一个 Motionless stage 完全一样：它给出的帧号都会映射回整条 episode。

每一段静止按三步处理：

1. 持续至少 `min_static_seconds` 才成为候选。`N` 帧的持续时间按 `(N - 1) / fps` 计，所以 30 fps 下 2.0 秒需要 61 帧。
2. 只要有任何一组维度在整个候选段上的累计偏移量达到自己的容差，这一段就保留。缓慢但真实的运动（例如夹爪用几秒钟闭合）在单个窗口内从不超过容差；这样的段会连同各 signal 的偏移量一起记入 `protected_candidates`。
3. 否则在候选段两侧各保留 `boundary_keep_seconds` 秒的帧。保护边距只加在位于 episode 内部、且紧邻有效帧的那一侧。剩下的帧数不少于 `min_trim_frames` 才删除，否则这一段原样保留。

只有当所有 score signal 在某一帧都有效、且该帧被验收过的窗口覆盖时，这一帧才会被删除，因此不会跨无效缺口删除任何帧。

该工序不读取 `pre_roll`、`post_roll`、`min_active_run`、`drop_too_short_after_trim`、`relative_quantile` 的各阈值和 `inputs.diagnostic`。`drop_all_static` 对本工序生效，在头尾裁剪使用默认评分模式（`relative_quantile`）时同样生效。

### 物理容差

容差表示在一个窗口内、或在一个候选段上，最多允许动多少才算静止。`physical_window` 模式和静止段删除共用同一组容差，单位**与 signal 的单位一致**：位置用米，角度用弧度，夹爪用夹爪 signal 自己的单位。

| 容差 | 默认值 | 作用的维度（按 role） |
| --- | --- | --- |
| `physical_joint_rad` | 0.5 度 | `joint`，每个维度单独计算 |
| `physical_position_m` | 2 mm | `ee_pos`，每连续三个维度作为一个点 |
| `physical_rotation_rad` | 0.5 度 | `ee_rot`，每连续三个维度作为一个朝向 |
| `physical_gripper` | 0.01 | `gripper`，每个维度单独计算 |

因此由 role 决定一个 signal 怎么读，而且一个 signal 里可以混着几种 role：六个关节加一个夹爪的 state 向量，会逐个关节、再按夹爪开度分别评分；位置、朝向加夹爪的末端 state，会按一个点、一个朝向和一个开度评分。连续三个 `ee_pos` 按窗口内各帧到窗口第一帧的距离比较，连续三个 `ee_rot` 按到窗口第一帧的旋转角比较，所以短暂离开又回到原位的运动同样算数。夹爪开度按窗口内最大值减最小值比较。

role 不在上述范围内的维度，或者连续 `ee_pos` / `ee_rot` 的个数不是 3，都无法评分。检查在 run 配置校验时进行并指出是哪个 signal，所以运行会在读取任何 episode 之前终止。四元数要在 dataset 配置里声明为 orientation group，才会变成三个 `ee_rot` 维度（见 [Signal preprocessing](../signals.zh.md)）。

> 默认的 `physical_gripper` 是按归一化到 `[0, 1]` 的夹爪开度设的，0.01 即行程的 1%。如果夹爪宽度用的是米，0.01 就是 1 cm；这时请把它设为夹爪行程的 1% 左右。

### 两道工序如何组合

| 头尾裁剪 | 静止段删除 | 结果 |
| --- | --- | --- |
| `FILTER` | 不运行 | 头尾裁剪的结果 |
| `NOT_APPLICABLE` 且 `not_applicable_policy: filter` | 不运行 | 头尾裁剪的结果 |
| 其他结果 | 没有删除任何段 | 头尾裁剪的结果，附上静止段的指标 |
| 其他结果 | 删除了静止段 | `PASS`，每个运动区间一个保留帧段 |
| 其他结果 | 全部静止且 `drop_all_static: true` | `FILTER`，`filter_reason=all_static` |
| 其他结果 | 全部静止且 `drop_all_static: false` | `NOT_APPLICABLE`（`all_static_kept_by_policy`），保留区间不变 |
| 其他结果 | 无法判断保留区间 | `NOT_APPLICABLE`（`too_short` / `too_short_for_physical_window`），保留区间不变 |

头尾裁剪返回 `NOT_APPLICABLE` 而第二道工序删除了静止段时，结果为 `PASS`，原因记在指标的 `head_tail_na_reason` 里。自适应阈值找不到对比度、或六维位姿里只有一个维度在动时，较长的等待仍然会被这样删掉。

## 配置 { #motionless-config }

```yaml
type: MotionlessTrimFilter
not_applicable_policy: keep
scope: full_episode
score_mode: relative_quantile
inputs:
  score: [state]
  diagnostic: [action]
static_abs_floor: 1.0e-8
abs_floor: 1.0e-6
frac: 0.15
floor: 0.03
ceiling: 0.30
min_range: 0.12
min_high: 0.20
min_active_run: 3
pre_roll: 2
post_roll: 2
min_trim_frames: 8
min_kept_frames: 33
drop_all_static: false
drop_too_short_after_trim: false
min_static_seconds: 2.0
boundary_keep_seconds: 0.1
physical_window_seconds: 0.4
physical_joint_rad: 0.008726646259971648
physical_position_m: 0.002
physical_rotation_rad: 0.008726646259971648
physical_gripper: 0.01
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `inputs.score` | list[str] | `[]`（校验要求非空） | 真正参与裁剪判断的 signal 名 |
| `inputs.diagnostic` | list[str] | `[]` | 只计算 q50/q90 指标、不影响裁剪的 signal 名 |
| `scope` | str | `full_episode` | `full_episode`：头尾裁剪，再删除静止段；`head_tail`：只做头尾裁剪 |
| `score_mode` | str | `relative_quantile` | 头尾裁剪的评分方式：`relative_quantile`（自适应阈值）或 `physical_window`（固定的物理量） |
| `static_abs_floor` | float | `1e-8` | 所有真实差分都低于此值时视为完全静止 |
| `abs_floor` | float | `1e-6` | 每维归一化尺度下限，避免除以极小数 |
| `frac` | float | `0.15` | q20 到 q90 之间的阈值位置，范围 `[0,1]` |
| `floor` | float | `0.03` | activity threshold 的下限 |
| `ceiling` | float | `0.30` | activity threshold 的上限（要求 `floor <= ceiling`） |
| `min_range` | float | `0.12` | score q90−q10 的最小运动对比度 |
| `min_high` | float | `0.20` | score q90 的最小强度 |
| `min_active_run` | int | `3` | 持续活动转换段的最短长度（`physical_window` 模式下为活动窗口段），`>= 1` |
| `pre_roll` | int | `2` | 活动区间之前额外保留的帧数，`>= 0` |
| `post_roll` | int | `2` | 活动区间之后额外保留的帧数，`>= 0` |
| `min_trim_frames` | int | `8` | 头尾：候选裁剪量少于此值时不裁该端，头尾**分别独立**判定。静止段：扣除保护边距后要删除的帧数少于此值时，该段原样保留，`>= 0` |
| `min_kept_frames` | int | `33` | 输入的最小有用长度；默认评分模式下也是裁剪后输出的最小长度，`>= 1` |
| `drop_all_static` | bool | `false` | 完全静止时整条过滤，否则 NA |
| `drop_too_short_after_trim` | bool | `false` | 头尾裁剪后太短时整条过滤，否则保留原 episode（仅默认评分模式） |
| `min_static_seconds` | float | `2.0` | 第二道工序删除的静止段的最短持续时间（秒），`> 0` |
| `boundary_keep_seconds` | float | `0.1` | 删除静止段时在两侧保留的边距（秒），`>= 0` |
| `physical_window_seconds` | float | `0.4` | 评分窗口的时间长度（秒），`> 0` |
| `physical_joint_rad` | float | `0.008726646259971648` | 窗口内算作运动的关节变化量（弧度，即 0.5 度），`> 0` |
| `physical_position_m` | float | `0.002` | 窗口内算作运动的位置偏移量（米），`> 0` |
| `physical_rotation_rad` | float | `0.008726646259971648` | 窗口内算作运动的旋转角度（弧度，即 0.5 度），`> 0` |
| `physical_gripper` | float | `0.01` | 窗口内算作运动的夹爪开度变化量，单位与夹爪 signal 一致，`> 0` |
| `not_applicable_policy` | `keep` / `filter` | `keep` | NA 时保留还是过滤 |

配置校验：`floor <= ceiling`；`frac` 必须在 `[0,1]`；`static_abs_floor`、`abs_floor`、`floor`、`ceiling`、`min_range`、`min_high` 必须 `>= 0`；`min_active_run` 与 `min_kept_frames` 必须是 `>= 1` 的整数，`pre_roll`、`post_roll`、`min_trim_frames` 必须是 `>= 0` 的整数；`score_mode` 必须是 `relative_quantile` 或 `physical_window`，`scope` 必须是 `head_tail` 或 `full_episode`；只要 `physical_window` 模式或静止段删除会用到，四个 `physical_*` 容差和 `physical_window_seconds` 就必须有限且 `> 0`；`min_static_seconds` 必须有限且 `> 0`，`boundary_keep_seconds` 必须有限且 `>= 0`；`inputs.score` 非空，score/diagnostic 内部不得重复，且引用的 signal 必须已在 dataset YAML 中声明。

在 `scope` 出现之前写的 filter YAML 会解析成 `scope: full_episode`，因为这个键由 schema 默认值补上。需要保持早期行为的 run 请显式设置 `scope: head_tail`。

仓库模板 `configs/filters/motionless.yaml` 不含 `inputs`：`inputs` 要在 filter YAML 中给出，或通过 dataset YAML 的 `filter_overrides`、run YAML 的 `overrides`、命令行 dotlist 覆盖（例如 `configs/datasets/example_synth.yaml` 中的 `filter_overrides.motionless.inputs`）。覆盖方式的说明见[配置一个数据集](../configuration.zh.md)。

## 边界行为

### 输入太短

`T < min_kept_frames` 时，头尾裁剪直接返回 `NOT_APPLICABLE`（`na_reason=too_short`），不做任何评分。`physical_window` 模式下输入还必须覆盖一个完整窗口。保留区间不足一个完整窗口时，静止段删除记为 `na_reason=too_short_for_physical_window`。

### 完全静止

默认评分模式下，所有真实转换小于 `static_abs_floor` 时：

- `drop_all_static: false` → `NOT_APPLICABLE`（`na_reason=all_static`）；
- `drop_all_static: true` → `FILTER`，`filter_reason=all_static`。

`scope: full_episode` 且 `drop_all_static: false` 时，按物理容差判定为完全静止的 episode 返回 `NOT_APPLICABLE`（`na_reason=all_static_kept_by_policy`），否则返回 `FILTER`（`filter_reason=all_static`）。自适应评分把传感器噪声放大成活动的那种 episode 也会被这样识别出来，因为没有任何关节超出容差。

### 低运动对比度

默认评分模式下，若 score 分布没有明显的高低运动区分，头尾裁剪返回 `NOT_APPLICABLE`（`na_reason=low_motion_contrast`），不会凭一个不稳定阈值裁剪。静止段删除仍然会在整条 episode 上进行，所以开头、结尾和中间持续 `min_static_seconds` 以上的等待都会被删掉。

没有长度达到 `min_active_run` 的活动段时同样返回 `NOT_APPLICABLE`：默认模式为 `na_reason=no_sustained_activity`，`physical_window` 模式为 `na_reason=no_sustained_physical_activity`。

### 候选段太短

默认评分模式下，若头尾裁剪后的长度小于 `min_kept_frames`：

- `drop_too_short_after_trim: false` → 显式 `PASS` 并保留 `[0,T)`；
- `true` → 整条 `FILTER`，`filter_reason=too_short_after_trim`，此时 `trimmed_head` / `trimmed_tail` 为 `null`。

注意第一种是 pass，不是 NA，因为算法已经获得足够证据并做出“不要裁剪”的决定；此时 metrics 记 `too_short_after_trim_kept: true`，`trimmed_head`/`trimmed_tail` 为 0。

`physical_window` 模式下只有第一种情况：无论 `drop_too_short_after_trim` 设为多少，episode 都整条保留，并记 `too_short_after_trim_kept: true`。

### NA reason 全集

| `na_reason` | 触发条件 |
| --- | --- |
| `too_short` | 输入短于 `min_kept_frames`；头尾裁剪使用 `physical_window` 时还包括短于一个窗口 |
| `too_short_for_physical_window` | 静止段删除：保留区间不足一个完整窗口 |
| `invalid_dimensions` | 没有维度满足真实 transition 要求 |
| `all_static` | 全部真实差分低于 `static_abs_floor`，且 `drop_all_static: false` |
| `all_static_kept_by_policy` | 静止段删除：保留区间内每一帧都静止，且 `drop_all_static: false` |
| `low_motion_contrast` | score 分布不满足 `min_range` / `min_high` |
| `no_sustained_activity` | 没有长度达到 `min_active_run` 的活动段 |
| `no_sustained_physical_activity` | 头尾裁剪的 `physical_window` 模式：没有长度达到 `min_active_run` 的活动窗口段 |

## 输出指标

头尾裁剪的指标：

- `threshold`：本条 episode 自适应算出的 activity threshold（评分完成后写入，因此 `low_motion_contrast`、`no_sustained_activity` 两种 NA 以及 pass/filter 结果中都存在）；`physical_window` 模式下固定为 `1.0`；
- `diagnostic.<signal>.score_q50` / `score_q90`：`inputs.diagnostic` 各 signal 的 score 分位数；该 signal 太短或无有效维度时记 `{"skipped": "too_short"}` 或 `{"skipped": "no_valid_dims"}`（`physical_window` 模式下不评估）；
- `first_active` / `last_active`：找到首尾活动段时的首尾活动转换位置，`physical_window` 模式下为首尾活动窗口的起点；`candidate_trimmed_head` / `candidate_trimmed_tail`：应用最小裁剪保护后的候选裁剪量；
- `score_mode`、`window_frames`、`position_threshold_m`、`rotation_threshold_rad`、`gripper_threshold`：仅 `physical_window` 模式存在，即所用的模式、窗口帧数（`lag + 1`）和该模式的三个容差；
- `assessed_windows`：仅 `physical_window` 模式存在，即各帧全部有限的窗口数量；
- `filter_reason`：仅 `FILTER` 时存在（`all_static` 或 `too_short_after_trim`）；
- `preprocessing`：由框架统一注入，Motionless 不插值，因此恒为 `{"interpolation": "none"}`。

`scope: full_episode` 下 metrics 还包含：

- `scope`：`full_episode`；
- `head_tail_na_reason`：头尾裁剪返回了 `NOT_APPLICABLE`、且它的原因与结果的 `na_reason` 不同时存在；
- `static_spans`：第二道工序的指标，帧号均为整条 episode 的帧号：
  - `interval`：该工序查看的帧 `[start, end)`，即头尾裁剪之后的保留区间；
  - `window_frames`、`min_static_seconds`、`boundary_keep_seconds`、`boundary_keep_frames`、`joint_threshold_rad`、`position_threshold_m`、`rotation_threshold_rad`、`gripper_threshold`：运行时所用的参数；`boundary_keep_frames` 是保护边距向上取整后的帧数；
  - `static_candidates`：每个被删除的静止段一条，含 `start_frame` / `end_frame`（静止窗口段覆盖的帧）、`seconds`、`rejected_start` / `rejected_end`（扣除边距后实际删除的帧），以及 `signals` 下每个 signal 在这段内的最大偏移量（以其容差为单位，`ratio`）；
  - `protected_candidates`：因某个 signal 的累计偏移量达到容差而保留的段，字段相同，另带一个 `reason`；
  - `rejected_frames`、`rejected_segments`、`evaluated_segments`：被删除的帧数、被删除的帧区间、能够判定的帧区间。

## 事件

| `event_type` | 触发条件 | 覆盖范围 |
| --- | --- | --- |
| `motionless_trim_head` | 头尾裁剪裁掉了开头的帧 | `[0, trimmed_head)` |
| `motionless_trim_tail` | 头尾裁剪裁掉了结尾的帧 | `[T - trimmed_tail, T)` |
| `motionless_episode_filter` | 头尾裁剪把整条 episode 过滤（`filter_reason` 为 `all_static` 或 `too_short_after_trim`） | `[0, T)` |
| `motionless_full_static_span` | 静止段删除删掉了一段，或过滤了完全静止的 episode | 被删除的帧 `[rejected_start, rejected_end)` |

一个结果里的事件合起来恰好覆盖所有没有被保留的帧。前两种事件的 reason 末尾附带评分模式的参数；静止段事件的 reason 写明各容差。返回 NA 时由框架追加 `evaluation_unavailable` 事件（见[组合规则](index.zh.md)）。

## 示例

100 帧 episode 的前后各有 20 帧静止，首次活动转换为 20、末次为 78，且 pre/post roll 都是 2。只做头尾裁剪时：

```json
{
  "first_active": 20,
  "last_active": 78,
  "candidate_trimmed_head": 18,
  "candidate_trimmed_tail": 18,
  "trimmed_head": 18,
  "trimmed_tail": 18
}
```

`keep_segments=[[18,82]]`。活动转换 `t` 表示 frame `t → t+1`，所以末端计算会包含 `last_active + 1` 对应的帧。

`score_mode: physical_window`、30 fps 时窗口覆盖 13 帧。一条 160 帧的 episode 中，末端从第 40 帧到第 119 帧每帧移动 0.02 m，其余时间静止；容差取 8 mm 和 3 度时，第一个活动窗口起点为 28、最后一个为 118：

```json
{
  "score_mode": "physical_window",
  "window_frames": 13,
  "first_active": 28,
  "last_active": 118,
  "candidate_trimmed_head": 26,
  "candidate_trimmed_tail": 27,
  "trimmed_head": 26,
  "trimmed_tail": 27
}
```

`keep_segments=[[26,133]]`：保留区间在最后一个活动窗口（`118 + 13`）之后再加上 2 帧 post-roll 结束。

使用默认值时，一条 420 帧、30 fps 的 episode 依次为：静止 80 帧、运动 80 帧、静止 120 帧、运动 60 帧、静止 80 帧。头尾裁剪保留 `[77,342)`；静止段删除在其中找到那段 4 秒的停顿：

```json
{
  "trimmed_head": 77,
  "trimmed_tail": 78,
  "scope": "full_episode",
  "static_spans": {
    "interval": [77, 342],
    "window_frames": 13,
    "boundary_keep_frames": 3,
    "static_candidates": [
      {
        "start_frame": 159,
        "end_frame": 280,
        "seconds": 4.0,
        "rejected_start": 162,
        "rejected_end": 277,
        "signals": {"ee": {"excursion_m": 0.0, "excursion_rad": 0.0, "ratio": 0.0}}
      }
    ],
    "protected_candidates": [],
    "rejected_frames": 115,
    "rejected_segments": [[162, 277]],
    "evaluated_segments": [[77, 342]]
  }
}
```

最终 `keep_segments=[[77,162],[277,342]]`，事件为 `[0,77)` 上的 `motionless_trim_head`、`[342,420)` 上的 `motionless_trim_tail` 和 `[162,277)` 上的 `motionless_full_static_span`。静止窗口段从最后一个运动帧开始、到停顿之后的第一个运动帧结束，所以中间那段覆盖第 159 到 279 帧；它的两侧各保留 3 帧。
