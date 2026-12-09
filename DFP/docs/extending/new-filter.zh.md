[English](new-filter.md) | [简体中文](new-filter.zh.md)

# 实现新的 Filter

一个 Filter 不只是 `evaluate()`。为了进入确定性执行，需要同时提供配置 schema、静态/运行时校验和注册信息。

本页实现一个帧级 `PositionEnvelopeFilter`：移除任一有效维度绝对值超过上限的帧。

## 1. 定义 schema

新建 `dfp/filters/position_envelope.py`：

```python title="dfp/filters/position_envelope.py"
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from omegaconf import MISSING

from ..utils.segments import flags_to_keep_segments
from ..utils.validation import is_strict_int_at_least, require
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)


@dataclass
class PositionEnvelopeSchema:
    type: str = "PositionEnvelopeFilter"
    not_applicable_policy: str = "keep"
    input: str = MISSING
    max_abs: float = MISSING
    min_episode_len: int = 1
```

Schema 是每个配置层的严格边界：filter YAML、`dataset.filter_overrides`、run 的 `overrides` 和 dotlist 四层**各自**按同一 schema 校验，任何一层出现未知 key 都会失败，`int` 不接受 bool。除标量外，schema 还支持嵌套 dataclass（如 Motionless 的 `inputs`）和带类型的映射（如 `dict[int, int]`）。不要使用无类型的任意字典代替明确字段。

注意 `MISSING` **不会**被合并阶段强制：`strict_merge` 会把没有任何一层提供的 `MISSING` 字段解析成字面量 `'???'` 而不是报错。必填字段必须在 `validate_config` 里显式检查（见下），否则 `'???'` 会以字符串形式流入算法，抛出难以定位的 `TypeError`。

## 2. 静态校验

静态校验只能依赖已解析配置和 signal 声明，不能假设数据集已经打开：

```python
def _validate_config(stage_name, config, signals) -> None:
    validate_not_applicable_policy(stage_name, config)
    # strict_merge resolves an omitted MISSING field to the literal '???'
    # sentinel, so required fields must be rejected here explicitly.
    require(
        type(config["input"]) is str and config["input"] != MISSING,
        f"{stage_name}: input is required",
    )
    if config["input"] not in signals:
        raise ValueError(
            f"{stage_name}: unknown signal {config['input']!r}"
        )
    require(config["max_abs"] != MISSING, f"{stage_name}: max_abs is required")
    require(config["max_abs"] > 0, f"{stage_name}: max_abs must be > 0")
    require(
        is_strict_int_at_least(config["min_episode_len"], 1),
        f"{stage_name}: min_episode_len must be int >= 1",
    )
```

若校验需要预处理后的最终维数或 orientation layout，再实现 `validate_runtime(stage_name, config, layouts)` hook。运行时校验发生在 manifest 发布前。

## 3. 实现 evaluate

```python
class PositionEnvelopeFilter(BaseFilter):
    unit = "frame"

    def evaluate(self, episode) -> StageResult:
        cfg = self.config
        length = episode.length
        if length < cfg["min_episode_len"]:
            return StageResult.na("too_short", length)

        name = cfg["input"]
        values = episode.signals[name]
        finite = episode.finite_mask[name]
        valid = episode.valid_dims[name]
        if not valid.any():
            return StageResult.na("invalid_dimensions", length)

        # Canonical values preserve NaN/Inf; finite_mask keeps original
        # missing samples explicit regardless of the numeric predicate.
        active_values = values[:, valid]
        active_finite = finite[:, valid]
        flags = (np.abs(active_values) > float(cfg["max_abs"])).any(axis=1)
        flags |= (~active_finite).any(axis=1)
        segments = flags_to_keep_segments(flags)
        metrics = {
            "input": name,
            "max_abs": float(cfg["max_abs"]),
            "flagged_frames": int(flags.sum()),
        }
        if not segments:
            return StageResult(StageStatus.FILTER, [], metrics)
        return StageResult(StageStatus.PASS, segments, metrics)
```

### 需要稠密输入时

若算法必须在平滑或差分前获得稠密数组，在 Filter 内创建只用于本次 evaluate 的填充值：

```python
import numpy as np

from dfp.filters.base import (
    BaseFilter,
    StageResult,
    StageStatus,
    interpolate_stage_signal,
)


class DenseInputFilter(BaseFilter):
    unit = "frame"
    INTERPOLATION = "linear_nonfinite"

    def evaluate(self, episode):
        filled, audit = interpolate_stage_signal(episode.signals["state"])
        original_mask = episode.finite_mask["state"]
        valid_dims = episode.valid_dims["state"]
        metrics = {
            "preprocessing": {
                "interpolation": self.INTERPOLATION,
                "signals": {"state": audit},
            },
            "original_finite_values": int(original_mask[:, valid_dims].sum()),
        }
        if not valid_dims.any():
            metrics["na_reason"] = "invalid_dimensions"
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, episode.length]],
                metrics,
            )
        metrics["filled_abs_max"] = float(
            np.max(np.abs(filled[:, valid_dims]))
        )
        return StageResult(
            StageStatus.PASS,
            [[0, episode.length]],
            metrics,
        )
```

`metrics["preprocessing"]` 可以直接用现成的 `self.preprocessing_metrics(signals)` helper 生成（内置 filter 都这样写）。即使 Filter 完全不写这一项，框架也会在 slice metrics 里自动补 `preprocessing.interpolation`（取类属性 `INTERPOLATION`），因此审计字段不会缺失。

任何可配置的插值策略都属于 Filter behavior，必须是 resolved config 里显式的一个字段——它会
和其余配置一起参与 `run`/`aggregate` 的重跑一致性比对。

### 返回值契约

| `unit` | status | `keep_segments` |
| --- | --- | --- |
| `frame` | `PASS` | 非空、已排序、互不重叠的 `[start,end)` |
| `frame` | `FILTER` / `FAILED` | `[]` |
| `frame` | `NOT_APPLICABLE` | `[[0,T]]`，优先使用 `StageResult.na()` |
| `episode` | 任意 | `None` |

不要改变 `episode.signals`；这些数组是只读的。Filter 抛出的异常会被框架转换为 failed stage，但预期领域分支应该主动返回结构化 metrics。

若输出 event，每个 event 必须包含用于确定性排序的全部前缀字段：

```python
{
    "episode_index": episode.index,
    "frame_index": int(frame),
    "stage": self.stage_name,
    "signal": name,
    "dim": int(dim),
    "event_type": "position_envelope_flag",
}
```

框架对 event 做硬性校验：`episode_index` 必须等于当前 `episode.index`，`stage` 必须等于 `self.stage_name`，`frame_index` 必须落在 `[0, T)`；`episode_index`、`frame_index`、`dim` 必须是严格 int（bool 会被拒绝），`signal` 与 `event_type` 必须是字符串。

`T` 是当前 slice 的长度，`frame_index` 也是 **slice 内的相对下标**。Filter 拿到的 `episode` 是为当前
slice 重新构建的对象，`episode.frame_offset` 记录它在原 episode 里的起点，`episode.index` 保持原
episode 的编号。框架在写盘前把 `frame_offset` 加到每个 event 的 `frame_index` 上，所以产物里的帧号
都是原 episode 坐标，Filter 不需要自己换算。

前缀字段之外还有几项可选字段，给出时必须满足：

| 字段 | 要求 |
| --- | --- |
| `length` | 严格 int，≥ 1，且 `frame_index + length <= T`；省略时按 1 处理 |
| `error_reason` | 非空白字符串；省略时框架填入 `<stage>: <event_type>` |
| `video_key` / `video_uri` | 非空字符串，或 `null` |
| `video_time_range` | 两个有限数字组成的列表，满足 `0 <= 首 <= 末`；或 `null` |

校验不通过时，这个 slice 按异常处理，记为 `failed`。

内置 Filter 都用 `dfp/filters/events.py` 里的 `review_event` 构造 event，它一次填好前缀字段、`length`
和三个复核字段（`video_uri`、`video_key`、`video_time_range`）：

```python
from .events import review_event

event = review_event(
    episode,
    self.stage_name,
    "position_envelope_flag",   # event_type
    f"{name}[{dim}] 在帧 {frame} 超出 ±{cfg['max_abs']}",  # error_reason，供人工阅读
    start=frame,                # slice 内的起始帧，默认 0
    length=1,                   # 涉及的帧数；省略时一直延伸到 slice 末尾
    signal=name,
    dim=int(dim),
)
```

同一模块的 `number()` 用来把数值格式化成稳定的短字符串。`video_key` 和 `video_time_range` 由框架在
Filter 返回之后统一填充，Filter 通常不需要自己设置。

另外，Filter 对一个 slice 返回 `NOT_APPLICABLE` 且没有附带任何 event 时，框架自动补一条
`evaluation_unavailable` event，范围是整个 slice，`error_reason` 为
"无法完成有效判定：<na_reason>；不是已确认的质量异常。"。它是给人工复核用的证据，不参与
`not_applicable_policy` 的解析。

### 需要视频或行时间戳时

把类属性 `REQUIRES_MEDIA` 设为 `True`（默认 `False`）时，runner 会为这个 Filter 注入 `self.media`
（一个 `MediaSource`），并让 reader 额外读取数据里的 `timestamp` 和 `task_index` 列，分别填到
`episode.row_times` 和 `episode.task_indices`。这种情况下时间戳序列必须有限且不减，否则该 episode
读取失败。`MediaSource` 的常用方法：

| 方法 | 用途 |
| --- | --- |
| `media.times(episode, video_key)` | 该 episode 在某一路视频上的逐帧时间戳，返回 `(ref, times)` |
| `media.frame_urls(episode, video_key, indices, cfg)` | 解码指定帧，缩放后编码为 JPEG data URL |
| `media.rgb_frames(episode, video_key, indices, cfg)` | 解码指定帧，得到原分辨率的 RGB |
| `media.quality_features(episode, video_key, cfg)` | 逐帧亮度与帧间差分特征，结果带缓存 |
| `media.instruction(episode)` | 该 episode 的任务文本 |

`cfg` 传 `self.config`，其中的 `cache_dir` 等字段决定缓存位置。参考实现是
`dfp/filters/video_quality.py` 和 `dfp/filters/instruction_consistency.py`。

不读视频、只想让 event 带上复核视角的 Filter 不需要 `REQUIRES_MEDIA`：runner 会给每个 Filter 设置
`self.review_media` 和 `self.review_video_key`，并在 Filter 返回之后自动为 event 补充 `video_key` 和
`video_time_range`。

## 4. 声明 FilterDefinition

```python
FILTER_DEFINITION = FilterDefinition(
    filter_class=PositionEnvelopeFilter,
    schema=PositionEnvelopeSchema,
    validate_config=_validate_config,
)
```

变量名 `FILTER_DEFINITION` 是强制约定：注册机制通过 `getattr(module, "FILTER_DEFINITION")` 读取它，改用其他名字会在加载时报 `AttributeError`。

`FilterDefinition` 的全部字段：

| 字段 | 何时使用 | 说明 |
| --- | --- | --- |
| `filter_class` / `schema` | 注册与每一层配置校验 | Filter 实现和它的配置 schema，必填 |
| `resolve_config(config, source_path)` | 各层合并之后、静态校验之前 | 把继承值、fallback 等解析成唯一显式行为，也可以在这里读取并固定外部资源。`source_path` 是 filter YAML 的路径，用于解析相对于它的路径 |
| `bind_dataset(config, dataset)` | `resolve_config` 之后、`validate_config` 之前 | 绑定依赖数据集的资源。`dataset` 是 resolved 的 dataset 配置，hook 返回新的 config。`dfp collection process` 注入的 `dataset.root_uri` 覆盖此时已经生效 |
| `validate_config(stage_name, config, signals)` | 配置解析时 | 只能依赖已解析配置和 signal 声明 |
| `validate_runtime(stage_name, config, layouts)` | 打开数据集之后、发布 manifest 之前 | 校验最终 signal layout 和数据集相关事实 |

除 `filter_class` 和 `schema` 外，其余 hook 都有默认实现（不做任何事），按需提供即可。

`resolve_config` 和 `bind_dataset` 输出的 resolved config 经脱敏后写入 `manifest.json`/`config.json`：
键名像凭据的值被替换成 `<redacted>`，字符串里的凭据赋值、Bearer token、URL 的 userinfo 和查询串
也被替换。它同时是重跑一致性比对的对象：两次调用只要 resolved config 逐字段相同（经
`canonical_json`，键序不敏感），就会被判定为同一次结果。因此不要把每次运行都会变化的内容（时间戳、
随机数）放进 config。

## 5. 注册 built-in

在 `dfp/filters/registry.py` 增加映射：

```python
BUILTIN_FILTERS = {
    # ...
    "PositionEnvelopeFilter": "dfp.filters.position_envelope",
}
```

注册是显式的，不会扫描或执行任意模块。映射 key 必须与 `filter_class.__name__` 完全一致。

## 6. 添加 YAML

```yaml title="configs/filters/position_envelope.yaml"
type: PositionEnvelopeFilter
not_applicable_policy: keep
input: state
max_abs: 3.2
min_episode_len: 1
```

再写 run YAML。`dataset`、`output_root`、`partition`、`executor` 和 `pipeline` 都是必填的顶层键：

```yaml title="configs/runs/my_run.yaml"
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}
pipeline:
  - group: quality
    stages:
      position_envelope:
        type: PositionEnvelopeFilter
        config: ../filters/position_envelope.yaml
min_slice_frames: 1
```

| 键 | 说明 |
| --- | --- |
| `dataset` | dataset YAML 的路径，相对于 run YAML 所在目录。上面 filter YAML 里的 `input: state` 引用的就是其中声明的信号名 |
| `output_root` | 必填的非空字符串。`dfp run` 实际写入的目录由命令行的 `--output` 或 `--work` 决定 |
| `partition.num_shards` | 分片数，必须 ≥ 1；`--output` 直出模式要求为 1 |
| `executor` | `kind` 为 `serial` 或 `pool`，`workers` ≥ 1。命令行的 `--executor`、`--workers` 可以覆盖 |
| `pipeline` | 至少一个 group，每个 group 至少一个 stage；`config` 相对于 run YAML 所在目录解析 |
| `min_slice_frames` | 短于它的 slice 不交给 Filter 评估，直接记为 `skipped_short_slice`。默认 1，必须 ≥ 1 |

group 名在一次 run 内唯一，stage 名跨 group 全局唯一，两者都必须匹配 `[A-Za-z0-9_-]+`，因为 dotlist
用 `pipeline.<stage>.<参数>` 定位 stage。运行时用 dotlist 覆盖参数的受支持形式是
`pipeline.<stage>.<参数>`（Filter 层）和 `dataset.<字段>`（dataset 层），其余键进入 run 层，例如
`min_slice_frames=2`。通过 dotlist 改写 group 的顺序或成员不受支持，它们只在 YAML 里声明。

Filter YAML 里的 `type` 必须与 pipeline stage declaration 的 `type` 一致，合并后的 resolved `type` 也会再校验一次；不一致会在配置解析阶段直接报错。

## 7. 测试和输出 schema

最低测试集应覆盖：

- 配置缺字段、未知 signal、非法数值；
- 正常 pass、部分 frame 被移除、全 frame 被移除；
- 无有效维度和短 episode 的 NA policy；
- NaN/Inf 与 `finite_mask` 的行为；
- 返回 segments 的排序与边界；
- 串行和 process pool 输出一致。

Filter 算法变化不需要维护行为版本。对 `dfp run` 和 `dfp aggregate`，代码实现不参与重跑一致性
比对（比对的是 resolved config，不是代码本身）；`dfp run-files` 则把已安装源码的摘要写进 config 并
参与比对。如果修改 `episodes.jsonl`、`events.jsonl` 或相关序列化约定，则提升
`dfp/io/results.py` 中的 `OUTPUT_SCHEMA_VERSION`。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest
python scripts/check_version_guard.py --base origin/main
```

如果把新 Filter 加入默认 golden pipeline，使用 `pytest --update-golden`
显式生成预期文件，审查 JSON diff 后再提交，并同步提升 output schema
version。

## 完成检查表

- [ ] 配置 schema 完整且不依赖隐式类型转换
- [ ] 静态和运行时校验在发布 manifest 前失败
- [ ] 正确选择 `frame` 或 `episode` unit
- [ ] 所有 NA 分支都有稳定的 `na_reason`
- [ ] metrics / events 只包含可 JSON 序列化的数据
- [ ] 使用 `finite_mask` 区分局部填充值和真实样本
- [ ] resolved config 只包含真正影响行为的参数
- [ ] 单元测试已覆盖
