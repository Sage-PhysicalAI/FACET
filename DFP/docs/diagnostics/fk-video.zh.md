[English](fk-video.md) | [简体中文](fk-video.zh.md)

# FK 诊断视频

`dfp diagnose-fk` 对一次已完成的结果挑出代表性 episode，输出诊断视频（视角由相机
YAML 的 `video_key` 指定是哪一路录制流）：每帧叠加 logged EE pose 与 FK EE pose 的
坐标轴三元组，以及 FK 算出的整条臂线框。

它是运行之后的旁路工具，不参与过滤、不改判定。判定口径从 `--result` 指向的最终产物目录读，
但渲染还需要能打开**原始数据集存储**（读 meta、data parquet 和视频文件）——默认用快照里
记录的 `dataset.root_uri`，跨机器时用 `--root-uri` 重定向（见下节）。输出写到独立的
`--output` 目录。

```bash
pip install -e '.[diagnostics]'
# fk_consistency stage 使用 MJCF 模型时还需要：
pip install -e '.[mjcf]'

dfp diagnose-fk \
  --result /path/to/outputs/<dataset> \
  --camera configs/cameras/<camera>.yaml \
  --output /path/to/fk-videos \
  --top-k 3
```

## 参数

完整参数表见 [CLI 参考](../reference/cli.zh.md#diagnose-fk)，这里只列语义：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--result` | 必填 | 写完整的最终产物目录 |
| `--camera` | 必填 | 相机配置 YAML（见下文） |
| `--output` | 必填 | 视频与诊断 manifest 的输出目录 |
| `--stage` | `fk_consistency` | 被诊断的 stage 名；可指向 pipeline 里任何一个 FK stage，指到非 FK stage 会点名它的实际 filter 类型并报错 |
| `--top-k` | `3` | 自动选片时两头各取几个 episode |
| `--episodes` | 无 | 逗号分隔的 episode index，完全覆盖自动选片 |
| `--root-uri` / `--model-path` | 无 | 跨机器重定向（见下节） |
| `--axis-length` | `0.05` | 坐标轴三元组的臂长，单位米 |
| `--crf` | `20` | 输出 mp4 的 libx264 CRF |

全局 `--debug`（`dfp --debug diagnose-fk ...`）在报错时打印脱敏后的 traceback，
排查诊断失败时最有用。

!!! warning
    三个数值参数不做取值校验：`--top-k 0` 会渲染 0 个 episode、写出空 manifest 并以
    0 退出；负数 `--top-k` 因为按 Python 切片语义截取，行为接近「全量渲染」。

成功时 stdout 打印 `diagnostics written: <输出目录>`，退出码 0。任何失败都向 stderr 打印
`error: <脱敏后的消息>`，退出码 1。命令没有 `--force`。

`--result` 必须指向一个写完整的最终产物目录，具体要求是：

- 有可读取的 `manifest.json`，否则报错 `<目录>: not a complete dfp result directory`；
- 其 `schema_version` 等于当前 dfp 的 `OUTPUT_SCHEMA_VERSION`，否则报错
  "this is not a result directory written by the current dfp version"，需要用当前版本重跑；
- `manifest.json` 里有 resolved config 快照（`config` 键）——被别的工具覆盖过的
  manifest 会在这里被点名拒绝（`no resolved config snapshot`）；
- `--stage` 指向的 stage 在快照里存在，否则报错
  `no stage named '<stage>' in the result config snapshot`；
- 目录下有 `episodes.jsonl`（选片和 HUD 都从它读）。

输出与产物目录的关系：`--output` 落在**本次 `--result`** 之内会被直接拒绝，因为产物目录的
`manifest.json` 同时是完成标记，被覆盖后那份 resolved config 快照就没有第二份了。校验只覆盖
这一种情况——把 `--output` 指到**其它**结果目录不会被拦下，而诊断自己也会往那里写一份
`manifest.json`，同样会破坏那个目录的完成标记，请自行避免。

`--output` 目录已存在时不会被清空：本次运行重写其中的 `manifest.json`，让它只列出本次渲染的
episode；与本次 episode 同名的 `episode_NNNNNN.mp4` 会被覆盖，上次留下的其它 mp4 仍留在目录里，
但已经不被 manifest 记录。想让目录与 manifest 严格对应，就为每次诊断使用一个新的 `--output`。

## 换一台机器诊断

过滤参数（阈值、`arms` 定义）从 `--result` 的 `manifest.json` 里读，所以视频不会和它要
解释的判定不一致。但快照里有两个值是**生产端本地的**：`dataset.root_uri` 和 FK stage 的
`model_path`。把 k8s 上跑出来的结果拷到工作站诊断时，这两个绝对路径通常不存在，另外
`root_uri` 若带查询串还会因为脱敏而被存成 `...?<redacted>`。

用这两个参数把定位信息指到本地实际有的东西上，它们只替换「去哪儿找」，不改判定口径：

```bash
dfp diagnose-fk \
  --result /path/to/copied-out/<dataset> \
  --camera configs/cameras/<camera>.yaml \
  --output /path/to/fk-videos \
  --root-uri /path/to/datasets/<dataset> \
  --model-path /path/to/models/<robot>_fk.xml
```

不传时沿用快照里的值；`root_uri` 已被脱敏而又没传 `--root-uri` 时会直接报错，而不是拿一个
操作者从未配置过的路径去打开存储。

「不改判定口径」由两处校验兜底，而不是靠约定：

- `--model-path` 指到的文件会按字节重算摘要，和快照里的 `model_sha256` 不一致就直接报错。
  URDF 的 `model_sha256` 是文件本身的 SHA-256；MJCF 的 `model_sha256` 是对主 XML 及其递归
  `<include>` 的每个文件，依次按"路径长度、路径、内容长度、内容"哈希得到的，不是单个 XML 文件的
  普通 SHA-256，两者不能互换。本地 checkout 是另一个版本的模型时，不会安静地拿一个从未产生该判定
  的模型去画轴系和 HUD 数值。注意 mesh、texture 的字节不在 hash 覆盖范围内，换 mesh 仍然查不出来。
  两个前提：快照里必须记录了 `model_sha256`（没有就直接拒绝 `--model-path`，因为无从校验），且指到
  的文件格式必须与 stage 的 `model_format` 相符（拿 URDF 顶 MJCF 会被拒）。
- `--root-uri` 指到的数据集会先过一遍信号校验：缺少判定所用的 `source_key`、或 feature
  shape 对不上时，报错会点名是哪个信号、缺的是哪个 key，而不是抛一个光秃秃的 KeyError。

## 选片

默认按每个 episode 的 `trans_l2_max`（取所有 slice、所有有证据 arm 的最大值）排序，
两头各取 `--top-k` 个。这样一次就能对比「被判 filter 的长什么样」和「干净的长什么样」。
最终视频数**不超过** 2×`top_k`：episode 总数不够两头就会重叠，同一个 episode 同时进
worst 和 best 时只渲染一次、记为 `worst`；分数并列时按 `episode_index` 升序决出。

`--episodes 3,7,12` 会完全覆盖自动选片。逗号间的空白项会被忽略（`3,,7` 等于 `3,7`），
但整串解析不出任何 index（如只有逗号）或含非整数都会直接报错；指定的 index 在
`episodes.jsonl` 里不存在也会报错，而不是安静地少渲染几个。

## 画面读法

| 元素 | 含义 |
| --- | --- |
| 实线粗三元组 | logged EE pose |
| 虚线细三元组 | FK 算出的 EE pose |
| 灰白折线 | FK 算出的臂线框 |
| HUD `kept` | 该帧在最终 `keep_segments` 内（与 `trimmed` 二选一） |
| HUD `trimmed` | 该帧被上游 group 裁掉，不在 `keep_segments` 内 |
| HUD `sampled` | 该帧是某个**已求值** slice（`pass`/`filter`/`not_applicable`）里 `sample_indices` 会选中的帧 |

坐标轴颜色是 X 红、Y 绿、Z 蓝。

HUD 逐行内容：

- 第一行恒为 `frame {i}/{total}  kept|trimmed [sampled]`（`sampled` 只在命中时出现）；
- 之后每条臂一行：`{name} trans=<平移误差> rot=<旋转误差>`，平移是 L2、单位米（4 位小数），
  旋转单位度（2 位小数），与 filter 判定用的是同一套误差计算；该臂当帧无效时这一行变成
  `{name} invalid`，且画面上不为它绘制任何轴系或线框；
- `verdict=<stage 顶层 status>`，该 stage 在这条 episode 里不存在时显示 `unknown`；
- 最后一行 `reasons=<去重排序后的 filter_reasons>`，为空时整行省略。

视频是逐帧渲染的，每帧都重算 FK；而 filter 的判定只用了按 `frame_stride` 和 `max_samples`
采样的帧。`sampled` 标记就是用来看采样漏掉了什么：如果误差在某个未采样帧超出阈值，
即使 `threshold_statistic: max` 也发现不了它。

**`sampled` 不等于「参与了 pass/filter 判定」**，有三种情况会让两者分叉：

- 该 slice 抛出异常（`status: failed`）或过短被跳过（`status: skipped_short_slice`）：
  这两种 slice 从未真正求值，`sampled_frame_indices` 会整体跳过它们，不会标记其中任何帧。
- 单帧层面：`fk_consistency` 把某帧记成 `invalid_samples` 并跳过时（stage 配置为
  `filter_on_invalid_samples: false` 时，这类帧不参与过滤判定），该帧仍会被标记
  `sampled`——因为 `episodes.jsonl` 不记录逐帧有效性，这个粒度的信息从产物里恢复不出来，
  只能在此提醒：见到 `sampled` 时，它说的是「`sample_indices` 会从这个 slice 里选中这一帧」，
  不是「这一帧确实决定了判定」。

## 渲染行为

- **帧匹配按解码 PTS**，不是按帧号推算：对整段做一次 seek 后顺序解码，行时间与解码时间戳
  的差在 `0.5 / fps` 容差内才算匹配上，配不上的行计入 `unmatched_frames`。这样不依赖
  「恒定帧率、一行对一帧」的假设。
- 但**时间基整体错位是硬失败**：最后一行的时间超出视频索引的 `to_timestamp` 超过一帧容差
  时直接报错（提示 `from_timestamp` 被重复应用/丢失、或 `timestamp` 列不是 episode 相对的），
  而不是产出一个 `unmatched_frames` 巨大的空视频。
- **奇数分辨率会补边**：libx264 + yuv420p 要求偶数尺寸，宽/高为奇数时向上取偶并在右/下补
  黑边（不缩放，内参仍描述补边内侧的像素），所以输出 mp4 的分辨率可能比相机声明的
  `width`/`height` 各大 1 px。
- **远端数据集会占用临时盘，且单个视频不能超过 2 GiB**：S3 等远端存储的视频对象先整个读入内存，
  再写到系统临时目录（按文件去重，一个视频文件通常承载多个 episode，只下一次），运行结束后删除。
  单个对象的大小上限是 2 GiB（`MAX_OBJECT_BYTES`）：超过时直接报错
  `<对象路径>: size <字节数> exceeds max_object_bytes 2147483648`，对应的 episode 无法诊断，只能先把
  视频切成更小的文件。本地数据集直接使用磁盘上的视频文件，不受这个限制。诊断长视频前确认临时目录
  放得下。

## 相机配置

相机配置是独立的配置类型，放 `configs/cameras/`，**不参与** `run`/`aggregate` 的重跑一致性比对。
下面是仓库自带的 `configs/cameras/abc_yam_top_224.yaml` 的全部字段（省略了注释）：

```yaml
video_key: observation.images.top
world_pos: [0.08600512, 0.0, 1.70432053]
world_quat: [0.68301290, 0.18301197, -0.18301197, -0.68301290]
width: 224
height: 224
fx: 150.6380
fy: 150.6380
cx: 112.0
cy: 111.5
arm_bases:
  left:
    pos: [0.2525, 0.31, 0.76]
    quat: [1.0, 0.0, 0.0, 0.0]
  right:
    pos: [0.2525, -0.31, 0.76]
    quat: [1.0, 0.0, 0.0, 0.0]
```

上面这些字段就是全部字段，且全部必填。相机配置和 run/dataset/filter YAML 走同一条加载栈
（`CameraSchema` + `load_yaml`/`validate_layer`），所以同样禁止 `${...}` 插值、拒绝未知键
（`ccy` 会直接报 `<配置文件路径> has unknown keys: ['ccy']` 而不是变成「缺 cy」）、拒绝凭据
形状的键名。schema 之外还有一层值级校验：`width`/`height` 必须是正整数、`fx`/`fy` 必须 > 0、
`cx`/`cy` 必须有限；所有四元数必须是单位模长（容差 1e-6，偏得更多按笔误拒绝）；`arm_bases`
的键必须与 FK 配置的 arm 名**精确一致**，多一个少一个都会把 missing/extra 列出来报错。

`world_pos` / `world_quat` 是相机在场景世界系的位姿，采用 MuJoCo/OpenGL 约定
（相机看向自身 -Z，+Y 朝上）。这两个值通常由机器人场景模型（例如 MuJoCo 场景 XML）里相机 body
的位姿沿父链复合得到；`abc_yam_top_224.yaml` 的值就是从它对应的场景里这样算出来的。

`arm_bases` 是每条臂**比较系**在世界系中的位姿。`logged_frame: base` 时比较系就是
`base_link`；`logged_frame: world` 时是模型世界系。键必须与 FK 配置的 arm 名完全一致。

### 内参怎么推

**内参不能只从 `fovy` 推**，它取决于那一路录制流怎么裁怎么缩。设传感器标称高 `H0`、
垂直视场 `fovy`，则 `f0 = (H0/2) / tan(fovy/2)`，且传感器上像素是方的（`fx0 = fy0 = f0`）。

| 录制方式 | `fx` | `fy` | `cx` | `cy` |
| --- | --- | --- | --- | --- |
| 整幅无裁剪 | `f0` | `f0` | `W/2` | `H/2` |
| 非等比缩放到 `W×H` | `f0 · W/W0` | `f0 · H/H0` | `W/2` | `H/2` |
| 中心裁剪后等比缩放 | `f0 · s` | `f0 · s` | `W/2` | `H/2` |
| letterbox（保持比例、上下补黑边） | `f0 · h/H0` | 同 `fx` | `W/2` | `(top + bottom)/2` |

letterbox 那一行里，`h` 是画面内容的实际高度、`top`/`bottom` 是内容的首尾行号。
量它最快的办法是扫每行像素最大值：

```python
import numpy as np
from PIL import Image

rows = np.asarray(Image.open("frame.png").convert("RGB")).max(axis=(1, 2))
content = np.where(rows > 12)[0]
print(content.min(), content.max())
```

`configs/cameras/abc_yam_top_224.yaml` 就是这么量出来的：内容占第 28–194 行（167 行），
所以 `fy = (167/2)/tan(58°/2) = 150.638`、`cy = 111.5`。按整幅 224 行推会让每个点偏约 20 px。

### 首跑检查表

| 症状 | 多半是什么 |
| --- | --- |
| 报 `decoded frame is AxB, camera declares CxD` | 相机配置用错了那一路流 |
| 首帧含左右两幅同样的场景 | 这是并排立体对，把 `width` 减半、`cx` 重新居中 |
| 线框形状对但整体平移 | 相机 `world_pos` 或 `arm_bases` 与该任务的场景不符 |
| 线框贴合真实臂、只有末端三元组飘 | `ee_rotation_offset` 或 `tcp_offset_fk` 配错 |
| 画面上下镜像 | OpenGL→OpenCV 的 Y 翻转丢了 |
| 只有 HUD、什么轴系线框都不画 | 相机 `world_pos`/`world_quat` 朝向配反——落在针孔后方（深度 ≤ 1e-6）的点会被整体裁掉而不是报错 |

**尺寸校验抓不到立体对的情况**，首跑时务必肉眼看一眼首帧。

仓库另带 `configs/cameras/abc_yam_top_1920x1200.yaml`，面向同一路流的 1920×1200 版本，内参按
"无裁剪的整幅传感器画面"推算（`f = (1200/2)/tan(58°/2) = 1082.4287`）。如果该流实际是并排立体对，
按上表第二行处理。

## 标定误差是共模的

logged 与 FK 两个位姿经**同一个相机模型**投影，标定误差会等量平移两个三元组，
因此**两者的相对偏差与标定无关**——而那正是要诊断的量。标定只影响三元组相对画面中
实物的绝对位置。

## 依赖

`av`（解码与编码）和 `pillow`（绘制）是可选依赖，装法 `pip install -e '.[diagnostics]'`。
两者都懒加载，其它 `dfp` 命令在缺失时照常工作。

`run_fk_diagnostic` 还会按 stage 配置构造一个真正的 `FKConsistencyFilter`，用它自己的
model 和 context 重算每帧的 FK——这样视频画的位姿才不可能和 filter 的判定对不上。
所以只要 stage 的 `model_format: mjcf`，就还需要 `pip install -e '.[mjcf]'`
装 MuJoCo；`model_format: urdf` 不需要。

PyAV 是唯一可行的解码器：OpenCV 能打开 AV1 文件、能报出正确帧数，但每次读帧都失败
且不抛异常。

## manifest.json

每次运行写到 `<out_dir>/manifest.json`，是这次诊断产物本身的说明书，与 `run`/`aggregate` 的
重跑比对无关：

```json
{
  "schema_version": 1,
  "result_dir": "/path/to/outputs/<dataset>",
  "stage": "fk_consistency",
  "camera": {"path": "...", "sha256": "...", "video_key": "observation.images.top"},
  "selection": {"mode": "auto", "top_k": 3, "score": "max trans_l2_max over slices and arms"},
  "episodes": [
    {
      "episode_index": 12,
      "bucket": "worst",
      "score": 0.031,
      "verdict": "filter",
      "frames": 900,
      "unmatched_frames": 0,
      "row_time_source": "timestamp_column",
      "output": "episode_000012.mp4"
    }
  ],
  "skipped": [{"episode_index": 4, "reason": "no_fk_evidence"}]
}
```

| 字段 | 含义 |
| --- | --- |
| `schema_version` | **诊断 manifest 自己的** schema 版本（当前 1），与结果目录 `manifest.json` 的 `schema_version` 是两个不相干的命名空间 |
| `result_dir` | 本次诊断读取的 `--result` 目录，标定这批视频对应哪次运行的产物 |
| `stage` | 被诊断的 FK stage 名字 |
| `camera` | 相机配置的路径、内容哈希（`sha256`）和 `video_key` |
| `selection.mode` | `auto`（按分数两头各取 `top_k`）或 `explicit`（`--episodes` 指定） |
| `selection.top_k` / `selection.score` | 传入的 `--top-k` 与选片分数的口径说明；注意 `explicit` 模式下也照写，此时两者与实际选片无关 |
| `episodes[].bucket` | `worst` / `best` / `explicit` |
| `episodes[].score` | 选片依据的 `trans_l2_max`；`explicit` 选片下为 `null` |
| `episodes[].verdict` | 该 stage 在这条 episode 里的顶层 `status`；stage 记录不存在时为字符串 `"unknown"` |
| `episodes[].frames` | 该 episode 的行数，即 query 的帧数 |
| `episodes[].unmatched_frames` | 有 query 时间但视频里配不上帧的数量——**非零就说明 timebase 有问题**：多半是 `frame_index_over_fps` 回退命中了、`from_timestamp`/`to_timestamp` 算错，或视频文件本身缺帧。整体错位超过一帧容差的另一类 timebase 问题不会走到这里，而是直接报错（见「渲染行为」） |
| `episodes[].row_time_source` | 这段行时间的来源：`timestamp_column`（首选，来自 parquet 的 `timestamp` 列）或 `frame_index_over_fps`（回退，`frame_index / meta.fps`）；后者出现在没有 `timestamp` 列的数据集上 |
| `episodes[].output` | 相对 `out_dir` 的视频文件名；未匹配到任何帧时这里仍会写入一个从未被创建的 `.mp4` 名字 |
| `skipped[]` | 自动选片时取不出分数而跳过的 episode，reason 统一记 `no_fk_evidence`。实际涵盖多种情况：该 stage 在这条 episode 里没有 slice 记录（stage 缺失、`upstream_failed`、`upstream_filtered`）、metrics 里没有合法的 `arms`、所有 arm 都 `not_applicable`、或有证据的 arm 缺少有限的 `trans_l2_max`——从 reason 字符串上区分不出来 |
