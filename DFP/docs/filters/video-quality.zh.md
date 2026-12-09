[English](video-quality.md) | [简体中文](video-quality.zh.md)

# 视频质量（VideoQualityFilter）

`VideoQualityFilter` 是 frame 级 Filter：用 PyAV 顺序解码物理视频文件，为每一帧缓存 PTS、亮度均值、亮度 p99 和缩小灰度图帧差，据此找出黑帧、缺帧和静止候选。同一共享视频文件被多个 episode 使用时不会重复提取指标，也不持有整段 RGB 视频；调整 black/static 阈值不会重新解码，`analysis_width` 或 `crop` 变更会生成新的指标缓存。

本 Filter 需要解码视频并处理图片，依赖可选 extra：`pip install '.[diagnostics]'`（PyAV、Pillow）。

默认 `report_only: true`：不删除帧，只记录 intervals、事件和计数。

## 判断逻辑

- **时间匹配**：通过 episode timestamp 加视频的 `from_timestamp` 匹配 PTS，容差为 `time_tolerance_frames` 帧；缺少 timestamp 时按 `frame_index / fps` 回退。不同时间基须在转换层修正，不能依靠调大容差掩盖。
- **缺帧**：解码器报告损坏时保留已解码的指标；未匹配到视频帧的数据行记为 `missing_or_undecodable`。损坏后的重新同步没有实现。
- **黑帧**：亮度均值 `<= black_mean` 且亮度 p99 `<= black_p99`。
- **静止候选**：与前一数据行之间的全部已解码帧差都不超过 `static_pixel_delta` 的数据行（两条数据行之间较低的 state FPS 不会掩盖中间的视觉运动），且 `motion_signals` 提供位置变化证据：相邻样本差分全部 `<= motion_epsilon`。夹爪运动（role 为 `gripper` 的维度变化超过 `motion_epsilon`）前后 `gripper_protection_seconds` 内的帧受到保护，不会被标记为静止，但保护不会掩盖黑屏或缺帧。持续时长达到 `static_seconds` 的静止段按 `static_scope` 处理：`boundaries`（默认）只标记开头或结尾的静止段，`all` 标记全部，`off` 关闭静止检测。
- **合并**：`video_keys` 中任意视角的异常都合入整帧异常。

检查粒度是与数据行匹配的视频观测，不会为两条数据行之间未使用的视频帧另建训练帧索引。网络/存储错误属于执行失败（stage `failed`）。没有实现模糊评分或相机单独有效性掩码。

`motion_epsilon` 使用 motion signal 的 canonical 数值单位，配置时应选量纲兼容的 signal；某个 motion signal 没有任何有效维度时，静止检测整体关闭。`crop` 是缩放前的像素 ROI `[x0, y0, x1, y1]`，用于排除补黑边；ROI 超出解码帧范围会在评估时报错。

## 配置参数

仓库模板 `configs/filters/video_quality.yaml`（其中 `motion_signals` 的 signal 名要按数据集替换）。带占位符的示例：

```yaml
type: VideoQualityFilter
not_applicable_policy: filter
video_keys: [observation.images.top]
cache_dir: /path/to/cache/media
cache_max_bytes: 21474836480
feature_cache_max_bytes: 1073741824
analysis_width: 160
crop: []
time_tolerance_frames: 0.5
black_mean: 5.0
black_p99: 12.0
static_pixel_delta: 0.5
static_seconds: 5.0
static_scope: boundaries
motion_signals: [state_joint_position]
motion_epsilon: 0.001
gripper_protection_seconds: 0.5
report_only: true
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `video_keys` | list[str] | `[]`（校验要求非空） | 检查的视频视角（LeRobot video feature 名），不得重复 |
| `cache_dir` | str | `/tmp/dfp-media-cache` | 本地缓存根目录（视频对象与指标缓存都在其下）；非空 |
| `cache_max_bytes` | int | `21474836480`（20 GiB） | 视频对象缓存容量上限（字节），`>= 1` |
| `feature_cache_max_bytes` | int | `1073741824`（1 GiB） | 逐帧指标缓存容量上限（字节），`>= 1` |
| `analysis_width` | int | `160` | 缩小灰度图的宽度（像素），`>= 4`；变更后生成新的指标缓存 |
| `crop` | list[int] | `[]` | 缩放前的像素 ROI `[x0, y0, x1, y1]`，非负且 `x0 < x1`、`y0 < y1`；空表示不裁剪 |
| `time_tolerance_frames` | float | `0.5` | 视频帧时间匹配容差（帧），必须有限且 `> 0` |
| `black_mean` | float | `5.0` | 黑帧的亮度均值上限，必须有限且 `>= 0` |
| `black_p99` | float | `12.0` | 黑帧的亮度 p99 上限，必须有限且 `>= 0` |
| `static_pixel_delta` | float | `0.5` | 相邻帧灰度差视为静止的上限，必须有限且 `>= 0` |
| `static_seconds` | float | `5.0` | 静止段的最短时长（秒），必须有限且 `> 0` |
| `static_scope` | str | `boundaries` | `boundaries` / `all` / `off` |
| `motion_signals` | list[str] | `[]` | 提供位置变化证据的 signal 名，必须在 dataset YAML 中声明 |
| `motion_epsilon` | float | `0.001` | 位置变化阈值，使用 motion signal 的 canonical 数值单位；必须有限且 `>= 0` |
| `gripper_protection_seconds` | float | `0.5` | 夹爪运动前后的保护时长（秒），必须有限且 `>= 0` |
| `report_only` | bool | `true` | 只报告：不删除帧 |
| `not_applicable_policy` | `keep` / `filter` | `filter` | 会被校验，但本 Filter 不返回 NA，没有生效的场景 |

## 输出

每个视角的 metrics 在 `videos.<video_key>` 下：`intervals`（`missing_or_undecodable`、`black`、`static_candidate` 三类区间，每项为 slice 内的 `[start, end)`）、`decode_error`（解码器报告的错误类型名，无则为 `null`）、`missing_frames`。顶层还有 `report_only`、`flagged_frames`（任一视角异常的帧数）以及框架注入的 `preprocessing.interpolation: "none"`。

| `event_type` | 含义 |
| --- | --- |
| `missing_or_undecodable` | 未匹配到可用视频帧的数据行区间 |
| `black` | 黑帧区间 |
| `static_candidate` | 静止候选区间 |

每条事件的 `signal` 与 `video_key` 为对应的视频视角，`length` 为区间长度。

`report_only: true` 时 stage 恒为 `PASS`，`keep_segments=[[0, T]]`；`false` 时 `keep_segments` 为异常帧的补集，异常覆盖全部帧时为 `FILTER`。本 Filter 不返回 `NOT_APPLICABLE`。

完整的运行步骤见[端到端示例](../tutorial.zh.md)。
