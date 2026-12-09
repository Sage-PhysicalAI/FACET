[English](reading_outputs.md) | [简体中文](reading_outputs.zh.md)

# 读取结果

本页逐个节点说明正式输出的位置、格式、读取方式，以及单位、坐标和空值的含义。路径总表见[输出契约](output_contracts.zh.md)；各节点的算法细节见其 README。下文用 `R` 表示 `dataset_key`（数据集相对数据根的位置），`C` 表示相机名（RGB feature key 中 `observation.images.` 之后的部分）。

所有示例在装有 pyarrow、numpy、opencv（`pip install -e '.[controller]'` 即包含）的控制器环境中执行。示例路径 `/path/to/annotations/v1` 请替换为 `output.root_uri`。

## 公共约定

### 与源数据对齐

- 表格类输出（DINOv2、CLIP、实例分割、标定）保留源数据的五个索引列 `timestamp`、`frame_index`、`episode_index`、`index`、`task_index`，用它们与源数据 join，不要按行号或 chunk/file 编号对应。
- 视频类输出（深度、光流、法线、边缘）保持源视频的帧序、帧率和分辨率；输出视频的第 `i` 帧对应源视频映射到的帧。视频旁的 `.selection.json` 或 `.normal.json` 记录输出帧区间与源帧区间的对应，以及所属 episode。
- 数据集声明了 `source.row_mapping` 时，表格另外保留声明的行映射列（源时间、源帧号、validity），视频旁交付来源侧车。

### 空值

`null`、空列表 `[]` 和有效的零值含义不同，各节点按自己的约定使用：

| 取值 | 含义 |
| --- | --- |
| `null` | 该行或该相机未被处理，或该值不适用（例如相机后方的点的二维投影） |
| `[]` | 已处理，但没有结果，例如该帧没有检出任何实例 |
| 有效零值 | 真实的数值结果，例如深度为 0 量化码、长度为 0 的轨迹 |

具体到每个节点见下文各节。

### `dataset_key` 与前缀改写

输出默认写到 `<root>/<节点>/<dataset_key>/…`。`output.prefix_mapping` 可以把选定的输出前缀改写到别处，例如把 `camera_calibration/<R>` 改为 `robot_camera_calibration/my_task/camera_calibration`。读取时以运行配置为准。

## 深度

**位置**：`depth/<R>/videos/observation.depth.<C>/chunk-000/file-000.mp4`，旁有同名 `.mp4.selection.json`；另有源索引 data、`meta/` metadata。

**格式**：HEVC 无损编码的 12-bit 灰度视频（`gray12le`），不是普通灰度图。每个像素是一个 0–4095 的量化码，按对数刻度表示米为单位的度量深度；由 Depth Anything 3 在推理分辨率上得到的 float32 深度，先双线性恢复到源分辨率，再量化。

**读取并反量化**：

```python
import subprocess
import numpy as np

path = "/path/to/annotations/v1/depth/my_task/schema=one/videos/observation.depth.top_camera/chunk-000/file-000.mp4"
width, height = 640, 480
raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1"],
    capture_output=True, check=True).stdout
codes = np.frombuffer(raw, np.uint16).reshape(-1, height, width) >> 4   # 12-bit 码值

shift, depth_min, depth_max, qmax = 3.5, 0.01, 10.0, 4095   # 与 meta/info.json 的 depth.* / video.* 字段一致
log_min, log_max = np.log(depth_min + shift), np.log(depth_max + shift)
depth_meters = np.exp(codes / qmax * (log_max - log_min) + log_min) - shift
```

要点：

- 码值 0 和 4095 表示深度被截到 `[depth_min, depth_max]` 之外，不携带精确距离。
- 反量化参数以 `meta/info.json` 中该 feature 的 `info` 为准（`video.depth_min`、`video.depth_max`、`video.shift`、`video.use_log`、`depth.resize_policy`、`depth.schema_version`），上面的常数是当前版本 `schema_version: 1` 的取值。
- 视频无损编码保留量化后的码值，但量化本身有误差；码值不参与插值，需要连续深度时先反量化再处理。
- `.selection.json` 给出 `source_video`、输出 `frames` 和 `frame_mapping`（每个 episode 的 `source_start/stop` 与 `output_start/stop`）。一个输出视频覆盖一个完整的源视频文件。

## 光流

**位置**：`optical_flow/<R>/videos/observation.optical_flow.<C>/…mp4`，旁有 `.selection.json`；另有 data、metadata。

**格式**：原分辨率的 H.264 彩色视频。第 `i` 帧表示从源第 `i-1` 帧到第 `i` 帧的前向光流；每条 episode 的第一帧为黑色零流哨兵，不计算跨 episode 的帧对。偶数尺寸使用 `yuv420p`，奇数尺寸使用 `yuv444p` 以避免裁剪画面。

**颜色编码**（ HSV 色相环）：

| 通道 | 含义 |
| --- | --- |
| 色相 H | `atan2(dy, dx) mod 2π`，方向以源图像素为单位，`dx` 向右、`dy` 向下 |
| 饱和度 S | 恒为 1 |
| 亮度 V | `sqrt(min(幅度 / flow_cap, 1))`，幅度为源像素位移，`flow_cap` 是节点参数（默认 16） |
| 黑色 | 零流 |

位移超过 `flow_cap` 的像素亮度饱和，只能判断方向、不能分辨大小；画面中大片高亮区域说明该数据集应调大 `flow_cap`。这是有损的可视化，不能当作精确的位移场；参数记录在 `meta/info.json` 的 `flow.*` 字段中。

## 法线

**位置**：`normal/<R>/<源视频相对路径>`，即保留源视频在 `observation.images.<C>/…` 下的路径；每个视频旁有 `.normal.json`，每个数据集一份 `_normal_run.json`。不复制 data 和 meta。

**格式**：H.264 彩色视频，OpenCV 相机坐标：X 向右、Y 向下、Z 向前。RGB 每个分量按 `uint8((n + 1) / 2 * 255)` 编码法线方向；正对相机的表面在图像中心通常为 `(0, 0, -1)`。颜色只表示方向，不表示距离；转到世界坐标时只乘相机旋转，不加平移。

`.normal.json` 记录源帧区间与处理计时。其中 `source_frames` 是容器声明的帧数，不是完整解码的实测值；`source_frames_method` 为 `container_nb_frames` 或 `unavailable`。首次运行的编译和分辨率变化会计入单独的计时字段。

## 边缘

**位置**：`edge/<R>/videos/observation.images.<C>/…mp4`，旁有 `.selection.json`；交付 `meta/episodes` 与 `meta/info.json`。不复制源 RGB、state/action 和 tasks 表。

**格式**：源分辨率的 HEVC 灰度视频，像素值 0 或 255 表示边缘与非边缘（有损编码）。`meta/info.json` 中该 feature 标记 `is_edge_map: true`，`edge.encoding` 说明编码方式。

## DINOv2 与 CLIP 特征

**位置**：`dinov2/<R>/data/chunk-000/file-000.parquet` 与 `meta/info.json`（CLIP 为 `clip/<R>/…`）。

**格式**：只包含被采样到的行，按节点参数 `sample_fps` 抽帧（例如 30 fps 的视频按 2 fps 采样，每 15 帧一行）。五个索引列保留原值；每个相机一列 `observation.dinov2.<C>` 或 `observation.clip.<C>`，类型为 `list<struct>`：

| 取值 | 含义 |
| --- | --- |
| 单元素列表 | 该行有特征，结构字段如下 |
| `[]` | 该相机在该行没有特征（未采样或不可用） |

结构字段：

| 字段 | 含义 |
| --- | --- |
| `model_id`、`model_revision` | 视觉模型与固定 revision |
| `patch_vq_model_id`、`patch_vq_revision`、`patch_codebook_size` | VQ tokenizer 与码本大小（8192） |
| `input_height`、`input_width` | 模型输入尺寸；448 或 224 |
| `resized_height`、`resized_width`、`padding_top/bottom/left/right` | 保持长宽比的缩放与居中补边 |
| `source_height`、`source_width`、`actual_timestamp_us` | 源图像尺寸与采样帧的实际时间 |
| `patch_grid_height`、`patch_grid_width` | patch 网格；448 输入对应 DINOv2 32×32、CLIP 28×28，224 对应 16×16 |
| `global_feature` | DINOv2 为 FP16[768]；CLIP 为未经 L2 归一化的 FP16[512] |
| `patch_tokens` | `uint16` 离散 token，有效码 0–8191，展平顺序与 patch 网格一致 |
| `padding_codes` | 完全落在补边区域的 patch 在 `patch_tokens` 中记为 8192，其原码保存在这里 |

**读取**：

```python
import pyarrow.parquet as pq

path = "/path/to/annotations/v1/dinov2/my_task/schema=one/data/chunk-000/file-000.parquet"
table = pq.read_table(path)
column = "observation.dinov2.top_camera"
rows_with_feature = [row for row in table[column].to_pylist() if row]
tokens = rows_with_feature[0][0]["patch_tokens"]        # 长度 1024 的 uint16 列表
grid = rows_with_feature[0][0]["patch_grid_height"]    # 32
```

不要把 `[]` 当作特征已提取；两个节点的特征维度不同，不要混用。

## 实例分割与跟踪

**位置**：

```text
<root>/instance_segmentation/<R>/data/…parquet
<root>/instance_segmentation_reid/<R>/data/…parquet        # reid: true 时
```

两套结果都有 `observation.instance_segmentation.<C>` 列，并交付 `meta/info.json`、`meta/task.json`（每个 episode、每个相机使用的文本提示）以及 ReID 审计（`meta/reid/`、`meta/reid_validation/`）。

**格式**：表格覆盖所涉及数据分片的全部行（密集）。列类型为 `list<struct>`：

| 取值 | 含义 |
| --- | --- |
| `null` | 该行未被处理 |
| `[]` | 已处理，没有检出 |
| 实例列表 | 每个实例一条记录，字段如下 |

| 字段 | 含义 |
| --- | --- |
| `track_id` | 轨迹编号，作用域为 episode × camera；原生结果与 ReID 结果的编号不能混用 |
| `category`、`raw_prompt` | 类别名与交给分割模型的文本提示 |
| `bbox_xyxy_norm` | 归一化 `[x1, y1, x2, y2]`，取值 0–1 |
| `area` | 掩码面积，源图像素 |
| `score` | 检测置信度 |
| `mask_height`、`mask_width`、`mask_rle` | 掩码尺寸与 COCO RLE 编码的掩码字节 |
| `visible` | 是否可见 |

**解码掩码**：

```python
import numpy as np
import pyarrow.parquet as pq
from dap.annotations.instance_segmentation.coco_rle import decode_mask

path = "/path/to/annotations/v1/instance_segmentation/my_task/schema=one/data/chunk-000/file-000.parquet"
table = pq.read_table(path, columns=["frame_index", "observation.instance_segmentation.top_camera"])
instances = table["observation.instance_segmentation.top_camera"][0].as_py()
if instances:
    record = instances[0]
    mask = decode_mask(record["mask_rle"], record["mask_height"], record["mask_width"])   # uint8 H×W
```

ReID 只调整身份与重复记录，不填补掩码缺帧。已知条件帧丢失时可以保留已返回的掩码；结构成功不等于整段传播覆盖。审计文件记录了合并决策和校验结果，可用于抽查。

## 子任务分段与描述

**位置**：

```text
<root>/keyframe/<R>/meta/subtasks_flora/chunk-000/file-000.parquet
<root>/keyframe/<R>/review/<primary_camera>/episode_NNNNNN/flora/*.json
```

**格式**：Parquet schema `keyframe_subtasks_flora`。**每个数据集汇总为一个文件**，与源数据的 chunk 编号无关。

| 列 | 类型 | 内容 |
| --- | --- | --- |
| `episode_index` | int64 | 源 episode |
| `label` | string | 子任务描述 |
| `start_frame` | int64 | 数值帧起点，包含 |
| `subtask_index` | int64 | episode 内从 0 开始编号 |
| `end_frame` | int64 | 数值帧终点，不包含 |

同一数据集内 `(episode_index, subtask_index)` 标识一行；一个 episode 多行是正常分段。`start_frame` 与 `end_frame` 是数值行的 `frame_index`。声明了 `source.time_policy` 的数据集，每个数值行按容差匹配到视频帧再查询所属子任务；未匹配的行形成空洞，`numeric-mapping.json`（review 目录）逐行记录匹配结果。

review 目录中的 JSON 是逐 episode 的诊断：`segments.json`（模型原始事件）、`segment-selection.json`（选取与合并决策）、`caption-audit.json`（每段描述及耗时）、`camera-alignment.json`（多视角片段对齐）、模型加载记录等。

```python
import pyarrow.parquet as pq

path = "/path/to/annotations/v1/keyframe/my_task/schema=one/meta/subtasks_flora/chunk-000/file-000.parquet"
subtasks = sorted(pq.read_table(path).to_pylist(), key=lambda row: (row["episode_index"], row["subtask_index"]))
```

## 相机标定与末端投影

**位置**：

```text
<root>/camera_calibration/<R>/data/…parquet        # observation.camera_pose.<C>
<root>/ee_calibration/<R>/data/…parquet             # observation.ee_trace.<C>
<root>/robot_camera_calibration/runs/<R>/episode_NNNNNN/…   # publish_diagnostics: true 时的诊断树
```

两套 Parquet 都保留源五索引和行序，各自带 `meta/info.json` 与 `meta/qa.json`。

**`observation.camera_pose.<C>`**：16 个 float32 的 row-major 矩阵，相机到世界（机器人参考系）的位姿。`robot: yam_scene` 为 episode 内的静态位姿；`g1_urdf` 与 `source_export` 为逐帧位姿。未选中行的该列为 16 个 NaN。OpenCV 轴向：X 向右、Y 向下、Z 向前。

**`observation.ee_trace.<C>`**：`list<struct>`，左右两臂各一条，`track_id` 0 / 1：

| 字段 | 含义 |
| --- | --- |
| `centroid` | 末端中心在原视频中的像素坐标 `[x, y]` |
| `camera_xyz_m`、`world_xyz_m` | 相机坐标系与机器人参考系下的三维坐标，单位米 |
| `in_front`、`in_frame` | 是否在相机前方、是否落在图内；`in_frame` 不保证可见 |

相机后方的点保留三维坐标、二维为 `null`；未选中行的 EE 列为 `null`。

**质量**：拟合结果附带质量指标，写在 `meta/qa.json`：`by_reason` 按失败原因列出 episode，`total_covered` 与 `total_below_bar` 给出覆盖数与未达标数。`enforce_quality: false`（默认）时未达阈值的 episode 仍发布，表中位姿是拟合得到的位姿，失败原因记录在 `qa.json`；`true` 时这些 episode 直接失败。**使用位姿前先读 `qa.json`**。XML 先验位姿等中间结果在诊断树中（`xml_prior.json`、`final_extrinsics.json`、`quality.json`）。

```python
import json
from pathlib import Path
import pyarrow.parquet as pq

root = Path("/path/to/annotations/v1")
qa = json.loads((root / "camera_calibration/my_task/schema=one/meta/qa.json").read_text())
print("未达标:", qa["total_below_bar"], "/ 覆盖:", qa["total_covered"])
table = pq.read_table(root / "camera_calibration/my_task/schema=one/data/chunk-000/file-000.parquet")
pose = table["observation.camera_pose.top_camera"][0].as_py()      # 长度 16 的列表；未选中行为 NaN
```

## 完成与质量的判断

正式输出中的 `_dap_delivery/` 保存交付记录，它是发布成功的唯一凭据；单个文件出现不代表整组完成，用 `dap progress` 确认。交付成功、结构完整和模型质量需分别判断：每个节点提供自己的质量或诊断信息（`qa.json`、ReID 审计、`.selection.json`），下游使用前应按需检查。
