[English](sudden-change.md) | [简体中文](sudden-change.zh.md)

# Sudden Change Filter

`SuddenChangeFilter` 在帧级识别不符合局部趋势的突变。命中的帧被移出保留区间，并记录到 `events.jsonl`；episode 其余部分仍可使用。

> Sudden Change linearly fills non-finite values inside the current slice for smoothing and derivatives. The original finite mask still flags missing frames as sudden-change events, and an entirely invalid dimension is skipped.

## 判断逻辑

对每个输入 signal 的每个有效维度：

1. 使用 3、5 点 rolling median cascade 抑制孤立噪声；
2. 使用局部 Savitzky–Golay 多项式平滑（window 11、polyorder 3）得到趋势；
3. 计算三个异常量：
   - `residual = abs(x - trend)`；
   - `accel = abs(diff(x, order=2))`；
   - `jerk = abs(diff(x, order=3))`；
4. 为每个异常量建立自适应阈值；
5. residual 超阈值，并且 accel 或 jerk 至少一个超阈值时标记该帧；
6. 一个有效维度中的原始非有限样本也会直接标记。

阈值为：

```text
threshold(metric, dim) = multiplier × max(
    role_absolute_floor,
    role_range_fraction × (q99(x) - q01(x)),
    metric_scale × scaled_MAD(metric)
)
```

三个分量分别保护不同场景：absolute floor 避免低噪声轨迹过敏；range fraction 随 episode 动态范围增长；MAD 对真实噪声水平做稳健适配。

平滑参数（median cascade 的 3、5 点窗口，Savitzky–Golay 的 window=11、polyorder=3）是硬编码的，不通过配置调整。窗口会随轨迹长度自动收缩：偶数窗口加 1 取奇，超过轨迹长度时收缩到长度（或长度减 1 取奇），下限为 1。命中帧记入 `events.jsonl` 时 `event_type` 固定为 `sudden_change_flag`。

## Role 阈值

Role 同时决定阈值公式中的两项系数：绝对下限（absolute floor）和 range fraction。

绝对下限：

| role | residual | accel | jerk |
| --- | ---: | ---: | ---: |
| `ee_pos` | 0.018 | 0.032 | 0.052 |
| `ee_rot` | 0.16 | 0.28 | 0.45 |
| `joint` | 0.08 | 0.16 | 0.25 |
| `gripper` / `hand` | 0.18 | 0.30 | 0.45 |
| `velocity` | 0.80 | 1.50 | 2.50 |
| `other` | 0.12 | 0.20 | 0.30 |

这些下限与 canonical signal 的单位相关。若数据单位不一致，应优先在 signal 配置里用 `scale` 统一单位，而不是给同一 Filter 建立许多机器人专属 multiplier。Role 取自每个维度的 role；不在上表中的 role 按 `other` 处理。

range fraction（无量纲，乘以动态范围 `q99 - q01` 后参与取 max）：

| role | residual | accel | jerk |
| --- | ---: | ---: | ---: |
| `ee_pos` | 0.025 | 0.045 | 0.070 |
| `ee_rot` | 0.035 | 0.060 | 0.090 |
| `joint` | 0.035 | 0.060 | 0.090 |
| `gripper` / `hand` | 0.060 | 0.090 | 0.130 |
| `velocity` | 0.050 | 0.080 | 0.120 |
| `other` | 0.040 | 0.070 | 0.100 |

## 配置 { #sudden-change-config }

```yaml
type: SuddenChangeFilter
not_applicable_policy: keep
inputs: [state, action]
multiplier: 1.0
scale_residual: 6.0
scale_accel: 6.0
scale_jerk: 6.0
min_episode_len: 8
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `inputs` | list[str] | `[]`（校验要求非空） | 参与检测的 signal 名，必须引用 dataset YAML 中已声明的 signal，不得重复 |
| `multiplier` | float | `1.0` | 同时缩放全部阈值，必须 `> 0`；调大后更宽松、标记更少 |
| `scale_residual` | float | `6.0` | residual 的 MAD 倍数，必须 `> 0`；调大后对偏离趋势更宽松 |
| `scale_accel` | float | `6.0` | 二阶差分的 MAD 倍数，必须 `> 0`；调大后对速度突变更宽松 |
| `scale_jerk` | float | `6.0` | 三阶差分的 MAD 倍数，必须 `> 0`；调大后对尖锐变化更宽松 |
| `min_episode_len` | int | `8` | 允许平滑的最小长度，必须是 `>= 4` 的整数；调大后更多短轨迹变成 NA |
| `not_applicable_policy` | `keep` / `filter` | `keep` | 无有效维度或轨迹太短（NA）时保留还是过滤 |

配置校验：`inputs` 非空、不得重复且必须引用已声明的 signal；`multiplier` 与三个 `scale_*` 必须 `> 0`；`min_episode_len` 必须是 `>= 4` 的整数。

仓库模板 `configs/filters/sudden_change.yaml` 不含 `inputs`：`inputs` 要在 filter YAML 中给出，或通过 dataset YAML 的 `filter_overrides`、run YAML 的 `overrides`、命令行 dotlist 覆盖（例如 `configs/datasets/example_synth.yaml` 中的 `filter_overrides.sudden_change.inputs`）。覆盖方式的说明见[配置一个数据集](../configuration.zh.md)。

NA 的 `na_reason` 有两种：`too_short_for_smoothing`（长度低于 `min_episode_len`）和 `invalid_dimensions`（所有输入 signal 都没有有效维度）。单个 signal 无有效维度但其余 signal 仍可分析时，该 signal 的 metrics 记为 `{"flagged_frames": 0, "skipped": "no_valid_dims"}`。

## 输出指标

```json
{
  "preprocessing": {
    "interpolation": "linear_nonfinite",
    "signals": {
      "state": {"filled_values": 0, "all_invalid_dims": []}
    }
  },
  "flagged_total": 1,
  "signals": {
    "state": {
      "flagged_frames": 1,
      "dims": {
        "0": {
          "dim_name": "joint_0.pos",
          "flagged": 1,
          "thresholds": {
            "residual": 0.08,
            "accel": 0.16,
            "jerk": 0.25
          }
        }
      }
    }
  }
}
```

一帧可被多个 signal/dim 同时命中，但 `flagged_total` 是 episode 级去重后的帧数。Event 会保留所有命中来源。

## 事件

每个命中（signal × 维度 × 帧）产生一条 `sudden_change_flag` 事件：`length` 为 1，`signal` / `dim` 指向命中的 signal 与维度；非有限样本命中的 `error_reason` 注明“原始信号为非有限值”。`frame_index` 是 slice 内的帧号，写入结果时映射回原 episode 坐标。全部帧都被命中时 stage 为 `FILTER`（`keep_segments=[]`）。返回 NA 时由框架追加 `evaluation_unavailable` 事件（见[组合规则](index.zh.md)）。

## 调参建议

- 大量正常高速动作被误报：先确认 role 和单位，再小步提高 `multiplier`；
- 慢速轨迹中的传感器跳点漏报：降低 `scale_residual`，但不要绕过 absolute floor；
- 连续一段数据缺失：缺失帧会被标记，符合预期；插值仅用于稳定趋势计算；
- 短 episode：平滑窗口会自动收缩，但长度低于 `min_episode_len` 时明确返回 NA。
