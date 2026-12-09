[English](extreme-value.md) | [简体中文](extreme-value.zh.md)

# 极值过滤（ExtremeValueFilter）

`ExtremeValueFilter` 是 frame 级 Filter：按数据集全局统计的 q1/q99 检查每一帧，每个 signal 维度独立计算：

```text
lower = q1 - alpha * (q99 - q1)
upper = q99 + alpha * (q99 - q1)
```

边界值保留；任意选中维度越界则标记该帧。`alpha` 默认 0.1，必须有限且非负。
`q1 == q99` 时区间退化为单点。默认 `filter_nonfinite: true`，NaN/Inf 也标记异常。
无可用维度时按 `not_applicable_policy` 处理，不能当作完成了一次有效检测。

## 配置与统计契约

配置模板：`configs/filters/extreme_value.yaml`。带占位符的示例：

```yaml
type: ExtremeValueFilter
statistics_uri: /path/to/outputs/quantiles/q1_q99.json
statistics_sha256: '<compute-quantiles 输出的 statistics_sha256>'
alpha: 0.1
filter_nonfinite: true
not_applicable_policy: filter
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `statistics_uri` | str | `""`（必填） | `compute-quantiles` 生成的 JSON 文件。本地路径相对于 filter YAML 所在目录解析；也可以是对象存储地址 |
| `statistics_sha256` | str | `""`（必填） | 该文件内容的 SHA-256（64 位小写十六进制），必须显式固定；内容不符时拒绝运行 |
| `alpha` | float | `0.1` | 分位区间向外扩展系数，必须有限且 `>= 0` |
| `filter_nonfinite` | bool | `true` | 是否标记非有限值 |
| `not_applicable_policy` | `keep` / `filter` | `filter` | 缺少可用证据（NA）时保留还是过滤 |

对象存储地址写成 `s3://your-bucket/prefix/q1_q99.json`；带 section 的形式是 `mys3:s3://your-bucket/prefix/q1_q99.json`，其中 `mys3` 是 section 名，对应 S3 凭据文件中的一个配置块。S3 凭据文件是 INI 格式，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`。

统计文件在配置解析阶段读取并校验（artifact 契约）：

- 文件内容的 SHA-256 必须等于 `statistics_sha256`；
- `format_version` 必须为 `2`，`method` 必须为 `linear`；
- 分组必须与 grouping 定义一致：单设备为 `default` 一组，多设备为全部设备名；当前数据集的 `root_uri` 按 grouping 规则选中其中一组，按路径段匹配时必须恰好命中一个设备组；
- 统计映射与过滤 dataset 中的 signal 定义必须相同，包括列、转换、维度名称和 role；每个统计维度的 q1/q99 必须有限且 `q1 <= q99`，`count >= 1`；
- 夹爪（role 为 `gripper`）不参与分位数统计，出现在统计维度中即报错。

运行期（读取数据集元数据后）还会比对 signal layout 的维度名与 role。多设备可按路径段分组，不能把不同机器人量纲和维度混合统计。统计文件的生成、内存边界及格式见[分位数统计](../statistics/quantile-statistics.zh.md)。

## 行为细节

- 某个统计维度在当前 slice 中被判定为无效（例如没有任何有限样本）：`filter_nonfinite: true` 时该维度的全部帧都被标记，事件说明“维度无效”，这是策略性标记而不是逐帧超限；`false` 时跳过该维度，metrics 记 `{"skipped": "invalid_dimension"}`。
- `filter_nonfinite: true` 时，有效维度中的非有限样本同样被标记。
- 没有任何维度参与分析时返回 `NOT_APPLICABLE`，`na_reason` 为 `no_valid_dimensions`。
- 全部帧被标记时 stage 为 `FILTER`（`keep_segments=[]`）。

## 输出与复核

每个 slice 的 metrics：

- `signals.<signal>.<dim>`：`lower`、`upper`、`flagged`（该维度标记的帧数）；
- `flagged_frames`：所有维度合并后的标记帧数；
- `statistics_sha256`、`statistics_group`（选中的统计分组）、`statistics_dataset`（生成统计时的 dataset 名）；
- 框架注入的 `preprocessing.interpolation: "none"`。

相邻异常帧合为一条 `extreme_value_interval` 事件，`signal` / `dim` 指向越界的 signal 与维度，`length` 为区间长度；不同信号/维度可以产生重叠事件。
`error_reason` 包含 alpha、q1/q99、上下界、区间起始值、最大超限值及帧号；
非有限值或无效维度会明确说明原因。事件不是逐帧数值导出。
过滤结果为异常区间的补集，不改写原始数据。返回 NA 时由框架追加 `evaluation_unavailable` 事件（见[组合规则](index.zh.md)）。

从统计到执行的完整步骤见[端到端示例](../tutorial.zh.md)。
