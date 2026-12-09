[English](human-motion.md) | [简体中文](human-motion.zh.md)

# Human Motion Trim Filter

`HumanMotionTrimFilter`（人体运动裁剪）是 frame 级 Filter：只读取双手位置、旋转和有效性标记，在原始 episode 的开头搜索一段时间（默认 0～6 秒），选取最后一段持续水平共同移动的结束转折作为裁剪点，裁掉它之前的帧。若该段一直延续到搜索上限，就裁到上限。没有合格移动段时保留整条 episode，不裁尾部，不读视频、任务文字、action 或夹爪角度。

## 判断过程

1. 位置经过 `smoothing_seconds`（默认 0.12 秒）局部中值平滑，计算间隔 `lag_seconds`（默认 0.2 秒）的双手位移。以 `window_seconds`（默认 0.4 秒）为窗口、`step_seconds`（默认 0.04 秒）为步长检查整个搜索区间；初始站立或转视角不要求属于移动段。
2. 合格窗口要求：双手共同水平速度中位数至少 `min_common_speed`（默认 0.05 m/s）、水平分量平方占比中位数至少 `min_horizontal_fraction`（默认 80%）、双手水平位移方向余弦中位数至少 `min_direction_cosine`（默认 0.8）；两手距离范围不超过 `max_distance_span`（默认 4 cm），各手竖直位置范围不超过 `max_vertical_span`（默认 6 cm）。另外，窗口内双手相对朝向相对窗口起点的最大变化不得超过 `max_relative_rotation_deg`（默认 10°）。世界坐标下单只手的旋转角不受限制，避免把两手随身体一起转动排除；也不设整段累计距离约束。
3. 合并短暂的内部中断（两侧合格窗口中心的间隔不超过 `max_gap_seconds`，默认 0.2 秒），只保留窗口支持范围至少 `min_motion_seconds`（默认 0.8 秒）的移动段，因此孤立短动作不会被当作持续移动。
4. 选择最后一个合格移动段。普通结束点取最后合格窗口与下一不合格窗口中心之间的中点，向前取整到帧；它是水平共同运动转为停顿、竖直运动、双手分离等状态的估计转折点，并非任意位置变化的峰值。
5. 最后合格窗口延伸到搜索上限，且最后一段 lag 位移本身仍满足速度、水平占比、方向条件时，直接裁到上限，裁剪点不额外提前。裁剪量至少 `min_trim_seconds`（默认 0.6 秒），裁剪后至少保留 `min_kept_frames`（默认 33 帧），否则返回 `NOT_APPLICABLE`。

例如：0～3 秒不动，3～5 秒走近，5 秒开始操作，则初始静止不影响后面的移动段识别；裁剪参考约 5 秒的最后移动结束点。存在多个移动段时选最后一段，不在第一个变化处提前返回。

全部判断和中值平滑都限定在搜索区间内，不使用上限之后的数据。短 episode 的检查范围到实际结尾，仍需通过最小保留长度保护。所有秒数依据 episode 的实际 FPS 转帧。

## 输入与坐标约定

| 输入 | 约定 |
| --- | --- |
| `inputs.right_pose` / `inputs.left_pose` | 每侧一个原始 9 维 signal：xyz（前 3 列，位置单位米）+ rot6d（旋转矩阵前两行）。signal 的最终 layout 必须恰好 9 个维度，且不包含 orientation group |
| `inputs.right_gripper` / `inputs.left_gripper` | 可选绑定，本 Filter 不读取 |
| `inputs.validity` | 有效性 signal 列表；搜索范围内必须全部为有限的 1 |

双手必须位于共同坐标系；`vertical_axis`（默认 `2`，即 z）应可近似表示竖直方向，由调用方确认，不自动估计重力。

示例配置 `configs/filters/human_motion.yaml` 把 `right_pose` / `left_pose` 绑定到两个 9 维 pose signal，并把两个有效性 signal 列入 `validity`。搜索范围内的位置无效、或有效性标记缺失时，整条 episode 保留（`NOT_APPLICABLE`），不插值，不跨缺口建立移动证据；位置只做中值平滑，平滑可抑制短暂数值噪声。旋转采用 Gram–Schmidt 解码为正交矩阵；缺失、非有限或退化旋转（某一行向量模长小于 `1e-6`）同样导致保留，不能用单位矩阵代替缺失旋转。夹爪不直接进入计算；列入 `validity` 的 signal 若把整帧标为无效，同样导致保留。

旋转角使用 SO(3) 测地角：`acos((trace(R0.T @ Rt)-1)/2)`，双手相对旋转为 `R_right.T @ R_left`。两只手共同转动时，任意时变的共同世界旋转在相对旋转中抵消。单只手转动或两手转动不一致会改变相对朝向，超限的窗口不计为平移。两只手腕完全同步转动同样会被抵消，这种情况与身体带动双手整体转动无法区分。相对旋转超限的窗口直接判为不合格，没有单独的持续时间参数。

## 配置与输出

### 配置参数

完整参数在 `configs/filters/human_motion.yaml`。`max_trim_seconds` 可以缩小搜索范围，但不允许超过 6 秒。默认从第 0 秒开始检查整个前缀，不要求移动必须出现在开头。

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `keep` | 证据不足（NA）时保留还是过滤 |
| `inputs.right_pose` | str | `""`（必填） | 右手 9 维 pose signal 名 |
| `inputs.left_pose` | str | `""`（必填） | 左手 9 维 pose signal 名，须与 `right_pose` 不同 |
| `inputs.right_gripper` | str | `""` | 可选绑定，不读取 |
| `inputs.left_gripper` | str | `""` | 可选绑定，不读取 |
| `inputs.validity` | list[str] | `[]` | 有效性 signal 名，不得重复，且不得与 pose signal 重名 |
| `max_trim_seconds` | float | `6.0` | 搜索区间长度（秒），范围 `(0, 6]` |
| `vertical_axis` | int | `2` | 竖直轴索引，`0` / `1` / `2` |
| `smoothing_seconds` | float | `0.12` | 位置中值平滑的窗口（秒） |
| `lag_seconds` | float | `0.2` | 计算双手位移的间隔（秒），须 `> 0` 且小于 `window_seconds` |
| `window_seconds` | float | `0.4` | 检查窗口长度（秒），须 `> 0` 且 `<= min_motion_seconds` |
| `step_seconds` | float | `0.04` | 窗口滑动步长（秒），须 `> 0` 且 `<= window_seconds` |
| `min_motion_seconds` | float | `0.8` | 移动段的最短窗口支持范围（秒），须 `> 0` 且 `<= max_trim_seconds` |
| `max_gap_seconds` | float | `0.2` | 可合并的内部中断上限（秒），须 `< min_motion_seconds` |
| `min_common_speed` | float | `0.05` | 双手共同水平速度中位数的下限（m/s） |
| `min_direction_cosine` | float | `0.8` | 双手水平位移方向余弦中位数的下限，范围 `(0, 1]` |
| `min_horizontal_fraction` | float | `0.8` | 水平分量平方占比中位数的下限，范围 `(0, 1]` |
| `max_distance_span` | float | `0.04` | 窗口内两手距离的最大变化（米） |
| `max_vertical_span` | float | `0.06` | 窗口内各手竖直位置的最大变化（米） |
| `max_relative_rotation_deg` | float | `10.0` | 窗口内双手相对朝向相对窗口起点的最大变化（度），`<= 180` |
| `min_trim_seconds` | float | `0.6` | 最小裁剪量（秒），须 `<= max_trim_seconds`；不足时返回 NA |
| `min_kept_frames` | int | `33` | 输入与裁剪后的最小帧数，`>= 1` |

除上表的单字段约束外，所有秒数与尺度参数必须有限且 `>= 0`；`right_pose` / `left_pose` 与 `validity` 引用的 signal 必须已在 dataset YAML 中声明。

### 运行示例

把 Filter 声明为第一个 group（它要求 slice 从 episode 开头起）。示例 run YAML 放在 `configs/runs/` 下，`dataset` 指向按[配置一个数据集](../configuration.zh.md)编写的 dataset YAML：

```yaml
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs/my_dataset_human_motion
partition: {num_shards: 1}
executor: {kind: pool, workers: 4}
pipeline:
  - group: prefix_trim
    stages:
      human_motion:
        type: HumanMotionTrimFilter
        config: ../filters/human_motion.yaml
min_slice_frames: 1
```

```bash
dfp run \
  --config configs/runs/human_motion.yaml \
  --output /path/to/outputs/my_dataset_human_motion \
  --progress log
```

结果文件（`episodes.jsonl`、`events.jsonl`、`summary.json`、`manifest.json`）的格式见[理解输出](../outputs.zh.md)，保留区间引用原始数据。

### 指标与事件

成功时返回 `[cut, T)`（`T` 为 episode 帧数），并产生一条 `human_motion_trim_head` 事件，覆盖 `[0, cut)`。

| metrics 字段 | 含义 |
| --- | --- |
| `strategy` | 固定为 `last_horizontal_motion_relative_rotation_v5` |
| `trimmed_head` / `trimmed_tail` | 实际裁剪的帧数；本 Filter 只裁头部，`trimmed_tail` 为 0，NA 时两者为 0 |
| `evidence_start_frame` / `searched_until_frame` | 搜索区间的首尾帧：0 与 `min(T - 1, max_trim_seconds × fps 向下取整)` |
| `vertical_axis` | 生效的竖直轴 |
| `motion_runs` | 全部合格移动段，每项含 `start_frame`、`end_frame`、`support_end_frame`、`duration_seconds`、`reaches_cap` |
| `motion_run_count` | 合格移动段的数量 |
| `common_motion_start_frame` / `common_motion_end_frame` / `transition_frame` | 最后选定段的起点与结束点（结束点即裁剪点） |
| `candidate_trimmed_head` | 候选裁剪帧数，等于 `transition_frame` |
| `trigger` | `last_motion_end`（在搜索上限前结束）或 `moving_at_cap`（延伸到搜索上限） |
| `rotation_rejected_windows` / `relative_rotation_rejected_windows` | 因双手相对旋转超限而被排除的位置合格窗口数，两者取值相同 |
| `max_relative_rotation_deg` | 生效的相对旋转阈值 |

### NA reason 全集

| `na_reason` | 触发条件 |
| --- | --- |
| `not_original_prefix` | slice 的 `frame_offset` 不为 0（不是原始 episode 的开头），避免把轨迹中段再次当作开头 |
| `invalid_fps` | episode FPS 非有限或 `<= 0` |
| `too_short` | episode 短于 `min_kept_frames` |
| `too_short_prefix` | 搜索区间放不下一个窗口 |
| `invalid_dimensions` | pose signal 不是 9 维 |
| `invalid_prefix_samples` | 搜索范围内的位置非有限、维度无效，或有效性 signal 不全为有限的 1 |
| `invalid_rotation` | rot6d 缺失、非有限或退化 |
| `no_sustained_horizontal_motion` | 没有合格移动段 |
| `candidate_too_early` | 裁剪点早于 `min_trim_seconds` |
| `too_short_after_trim` | 裁剪后剩余帧数不足 `min_kept_frames` |

证据不足时返回 `NOT_APPLICABLE` 并保留，应保持 `not_applicable_policy: keep`。NA 时 metrics 只包含到那一步已经写入的字段（至少有 `trimmed_head`、`trimmed_tail`、`strategy`），并带 `na_reason`；框架追加 `evaluation_unavailable` 事件（见[组合规则](index.zh.md)）。本 Filter 从不返回 `FILTER`。

## 限制

最后的水平共同移动不一定属于走路，双手搬运、拉动、伸手等操作可能被当作最后一段并造成误裁。两手距离稳定也不能证明空手。竖直方向较大的人体运动、两手姿态差异、跟踪噪声则可能使走动段断裂或漏检。双手相对旋转约束可排除两手朝向关系明显变化的窗口，但不能证明全部操作均已排除。这是统一数值规则的候选裁剪，不保证任务语义，需要通过视频核验；参数为 stage 级，同一 stage 对所有 episode 使用相同的参数。
