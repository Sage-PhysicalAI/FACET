[English](reading_outputs.md) | [简体中文](reading_outputs.zh.md)

# Reading the outputs

This page explains, node by node, where the official outputs are located, their format, how to read them, and what the units, coordinates and empty values mean. For the full path table see [Output contracts](output_contracts.md); for the algorithmic details of each node see its README. Below, `R` stands for `dataset_key` (the location of the dataset relative to the data root) and `C` for the camera name (the part of the RGB feature key after `observation.images.`).

All examples run in the controller environment, which has pyarrow, numpy and opencv (included in `pip install -e '.[controller]'`). Replace the example path `/path/to/annotations/v1` with `output.root_uri`.

## Common conventions

### Alignment with the source data

- Table outputs (DINOv2, CLIP, instance segmentation, calibration) keep the five index columns of the source data, `timestamp`, `frame_index`, `episode_index`, `index` and `task_index`. Join on them with the source data; do not match rows by row number or by chunk/file number.
- Video outputs (depth, optical flow, surface normals, edges) keep the frame order, frame rate and resolution of the source video; frame `i` of an output video corresponds to the frame it maps to in the source video. The `.selection.json` or `.normal.json` next to the video records the correspondence between output frame ranges and source frame ranges, and the episode each one belongs to.
- When the dataset declares `source.row_mapping`, the tables additionally keep the declared row-mapping columns (source time, source frame number, validity), and a source sidecar is delivered next to the video.

### Empty values

`null`, the empty list `[]` and a valid zero have different meanings; each node uses them according to its own convention:

| Value | Meaning |
| --- | --- |
| `null` | The row or the camera was not processed, or the value does not apply (for example the 2D projection of a point behind the camera) |
| `[]` | Processed, but there is no result, for example no instance detected in that frame |
| Valid zero | A real numeric result, for example a depth quantization code of 0, or a trajectory of length 0 |

See the sections below for each node.

### `dataset_key` and prefix rewriting

By default, outputs are written to `<root>/<node>/<dataset_key>/…`. `output.prefix_mapping` can rewrite selected output prefixes to another location, for example from `camera_calibration/<R>` to `robot_camera_calibration/my_task/camera_calibration`. When reading, take the run configuration as authoritative.

## Depth

**Location**: `depth/<R>/videos/observation.depth.<C>/chunk-000/file-000.mp4`, with a same-named `.mp4.selection.json` next to it; source-index data and `meta/` metadata are also delivered.

**Format**: a 12-bit grayscale video with lossless HEVC encoding (`gray12le`), not an ordinary grayscale image. Each pixel is a quantization code in 0–4095 that represents metric depth in meters on a logarithmic scale; it comes from the float32 depth that Depth Anything 3 produces at the inference resolution, which is first restored to the source resolution bilinearly and then quantized.

**Read and dequantize**:

```python
import subprocess
import numpy as np

path = "/path/to/annotations/v1/depth/my_task/schema=one/videos/observation.depth.top_camera/chunk-000/file-000.mp4"
width, height = 640, 480
raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1"],
    capture_output=True, check=True).stdout
codes = np.frombuffer(raw, np.uint16).reshape(-1, height, width) >> 4   # 12-bit code values

shift, depth_min, depth_max, qmax = 3.5, 0.01, 10.0, 4095   # consistent with the depth.* / video.* fields in meta/info.json
log_min, log_max = np.log(depth_min + shift), np.log(depth_max + shift)
depth_meters = np.exp(codes / qmax * (log_max - log_min) + log_min) - shift
```

Key points:

- Code values 0 and 4095 mean that the depth was clipped to outside `[depth_min, depth_max]`; they carry no exact distance.
- The dequantization parameters are those in the `info` of that feature in `meta/info.json` (`video.depth_min`, `video.depth_max`, `video.shift`, `video.use_log`, `depth.resize_policy`, `depth.schema_version`); the constants above are the values of the current version, `schema_version: 1`.
- The lossless video encoding preserves the quantized code values, but the quantization itself introduces error; code values do not take part in interpolation. When you need continuous depth, dequantize first and then process.
- `.selection.json` gives `source_video`, the output `frames` and `frame_mapping` (`source_start/stop` and `output_start/stop` for each episode). One output video covers one complete source video file.

## Optical flow

**Location**: `optical_flow/<R>/videos/observation.optical_flow.<C>/…mp4`, with `.selection.json` next to it; data and metadata are also delivered.

**Format**: an H.264 color video at the original resolution. Frame `i` is the forward optical flow from source frame `i-1` to frame `i`; the first frame of each episode is a black zero-flow sentinel, and frame pairs across episodes are not computed. Even dimensions use `yuv420p`, and odd dimensions use `yuv444p` to avoid cropping the image.

**Color encoding** (HSV hue wheel):

| Channel | Meaning |
| --- | --- |
| Hue H | `atan2(dy, dx) mod 2π`, with the direction in units of source-image pixels, `dx` to the right and `dy` down |
| Saturation S | Constant 1 |
| Value V | `sqrt(min(magnitude / flow_cap, 1))`, where the magnitude is the displacement in source pixels and `flow_cap` is a node parameter (default 16) |
| Black | Zero flow |

Pixels whose displacement exceeds `flow_cap` have saturated brightness, so you can only tell the direction, not the magnitude; large bright areas in the image mean that `flow_cap` should be increased for that dataset. This is a lossy visualization and must not be treated as an exact displacement field; the parameters are recorded in the `flow.*` fields of `meta/info.json`.

## Surface normals

**Location**: `normal/<R>/<relative path of the source video>`, that is, the path of the source video under `observation.images.<C>/…` is kept; each video has a `.normal.json` next to it, and each dataset has one `_normal_run.json`. data and meta are not copied.

**Format**: an H.264 color video in OpenCV camera coordinates: X to the right, Y down, Z forward. Each RGB component encodes the normal direction as `uint8((n + 1) / 2 * 255)`; a surface facing the camera is usually `(0, 0, -1)` at the image center. The color represents direction only, not distance; to transform to world coordinates, multiply by the camera rotation only, without adding the translation.

`.normal.json` records the source frame ranges and the processing timings. In it, `source_frames` is the frame count declared by the container, not a value measured by decoding the whole video; `source_frames_method` is `container_nb_frames` or `unavailable`. Compilation on the first run and resolution changes are counted in separate timing fields.

## Edges

**Location**: `edge/<R>/videos/observation.images.<C>/…mp4`, with `.selection.json` next to it; `meta/episodes` and `meta/info.json` are delivered. The source RGB, state/action and tasks tables are not copied.

**Format**: an HEVC grayscale video at the source resolution, with pixel values 0 or 255 indicating edge and non-edge (lossy encoding). In `meta/info.json` that feature is flagged `is_edge_map: true`, and `edge.encoding` describes the encoding.

## DINOv2 and CLIP features

**Location**: `dinov2/<R>/data/chunk-000/file-000.parquet` and `meta/info.json` (`clip/<R>/…` for CLIP).

**Format**: only the sampled rows are included, picked at the node parameter `sample_fps` (for example a 30 fps video sampled at 2 fps gives one row every 15 frames). The five index columns keep their original values; each camera has one column, `observation.dinov2.<C>` or `observation.clip.<C>`, of type `list<struct>`:

| Value | Meaning |
| --- | --- |
| Single-element list | The row has a feature, with the struct fields below |
| `[]` | The camera has no feature for that row (not sampled, or unavailable) |

Struct fields:

| Field | Meaning |
| --- | --- |
| `model_id`, `model_revision` | The vision model and its pinned revision |
| `patch_vq_model_id`, `patch_vq_revision`, `patch_codebook_size` | The VQ tokenizer and the codebook size (8192) |
| `input_height`, `input_width` | Model input size; 448 or 224 |
| `resized_height`, `resized_width`, `padding_top/bottom/left/right` | Resize that keeps the aspect ratio, and centered padding |
| `source_height`, `source_width`, `actual_timestamp_us` | Source image size and the actual time of the sampled frame |
| `patch_grid_height`, `patch_grid_width` | Patch grid; a 448 input gives DINOv2 32×32 and CLIP 28×28, 224 gives 16×16 |
| `global_feature` | FP16[768] for DINOv2; FP16[512] without L2 normalization for CLIP |
| `patch_tokens` | `uint16` discrete tokens, valid codes 0–8191, flattened in the same order as the patch grid |
| `padding_codes` | Patches that fall entirely in the padded area are recorded as 8192 in `patch_tokens`; their original codes are stored here |

**Read**:

```python
import pyarrow.parquet as pq

path = "/path/to/annotations/v1/dinov2/my_task/schema=one/data/chunk-000/file-000.parquet"
table = pq.read_table(path)
column = "observation.dinov2.top_camera"
rows_with_feature = [row for row in table[column].to_pylist() if row]
tokens = rows_with_feature[0][0]["patch_tokens"]        # uint16 list of length 1024
grid = rows_with_feature[0][0]["patch_grid_height"]    # 32
```

Do not treat `[]` as an extracted feature; the two nodes have different feature dimensions, so do not mix them.

## Instance segmentation and tracking

**Location**:

```text
<root>/instance_segmentation/<R>/data/…parquet
<root>/instance_segmentation_reid/<R>/data/…parquet        # when reid: true
```

Both result sets have the column `observation.instance_segmentation.<C>`, and deliver `meta/info.json`, `meta/task.json` (the text prompt used for each episode and camera) and the ReID audit (`meta/reid/`, `meta/reid_validation/`).

**Format**: the table covers all rows of the data shards involved (dense). The column type is `list<struct>`:

| Value | Meaning |
| --- | --- |
| `null` | The row was not processed |
| `[]` | Processed, nothing detected |
| List of instances | One record per instance, with the fields below |

| Field | Meaning |
| --- | --- |
| `track_id` | Trajectory number, scoped to episode × camera; the numbers of the native results and of the ReID results must not be mixed |
| `category`, `raw_prompt` | The category name and the text prompt handed to the segmentation model |
| `bbox_xyxy_norm` | Normalized `[x1, y1, x2, y2]`, with values 0–1 |
| `area` | Mask area, in source-image pixels |
| `score` | Detection confidence |
| `mask_height`, `mask_width`, `mask_rle` | Mask size and the mask bytes in COCO RLE encoding |
| `visible` | Whether it is visible |

**Decode a mask**:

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

ReID only adjusts identities and duplicate records; it does not fill in frames where the mask is missing. When a known conditioning frame is lost, the masks already returned can be kept; a structurally successful result does not mean that propagation covers the whole span. The audit files record the merge decisions and the check results, and can be used for spot checks.

## Subtask segmentation and captions

**Location**:

```text
<root>/keyframe/<R>/meta/subtasks_flora/chunk-000/file-000.parquet
<root>/keyframe/<R>/review/<primary_camera>/episode_NNNNNN/flora/*.json
```

**Format**: Parquet schema `keyframe_subtasks_flora`. **Each dataset is assembled into one file**, regardless of the chunk numbers of the source data.

| Column | Type | Content |
| --- | --- | --- |
| `episode_index` | int64 | Source episode |
| `label` | string | Subtask caption |
| `start_frame` | int64 | Numeric frame start, inclusive |
| `subtask_index` | int64 | Numbered from 0 within the episode |
| `end_frame` | int64 | Numeric frame end, exclusive |

Within the same dataset, `(episode_index, subtask_index)` identifies a row; several rows for one episode is a normal segmentation. `start_frame` and `end_frame` are the `frame_index` of numeric rows. For a dataset that declares `source.time_policy`, each numeric row is matched to a video frame within a tolerance before the subtask it belongs to is looked up; unmatched rows form holes, and `numeric-mapping.json` (in the review directory) records the matching result row by row.

The JSON files in the review directory are per-episode diagnostics: `segments.json` (raw model events), `segment-selection.json` (selection and merge decisions), `caption-audit.json` (the caption of each segment and the time taken), `camera-alignment.json` (multi-view segment alignment), model loading records, and so on.

```python
import pyarrow.parquet as pq

path = "/path/to/annotations/v1/keyframe/my_task/schema=one/meta/subtasks_flora/chunk-000/file-000.parquet"
subtasks = sorted(pq.read_table(path).to_pylist(), key=lambda row: (row["episode_index"], row["subtask_index"]))
```

## Camera calibration and end-effector projection

**Location**:

```text
<root>/camera_calibration/<R>/data/…parquet        # observation.camera_pose.<C>
<root>/ee_calibration/<R>/data/…parquet             # observation.ee_trace.<C>
<root>/robot_camera_calibration/runs/<R>/episode_NNNNNN/…   # diagnostics tree when publish_diagnostics: true
```

Both Parquet sets keep the five source index columns and the row order, and each has its own `meta/info.json` and `meta/qa.json`.

**`observation.camera_pose.<C>`**: a row-major matrix of 16 float32 values, the camera-to-world (robot reference frame) pose. `robot: yam_scene` is a static pose within an episode; `g1_urdf` and `source_export` are per-frame poses. For rows that are not selected, this column holds 16 NaNs. OpenCV axes: X to the right, Y down, Z forward.

**`observation.ee_trace.<C>`**: `list<struct>`, one entry for each of the left and right arms, with `track_id` 0 / 1:

| Field | Meaning |
| --- | --- |
| `centroid` | Pixel coordinates `[x, y]` of the end-effector center in the original video |
| `camera_xyz_m`, `world_xyz_m` | 3D coordinates in the camera frame and in the robot reference frame, in meters |
| `in_front`, `in_frame` | Whether it is in front of the camera, and whether it falls inside the image; `in_frame` does not guarantee visibility |

Points behind the camera keep their 3D coordinates and have `null` for the 2D values; the EE column is `null` for rows that are not selected.

**Quality**: the fit results come with quality metrics, written to `meta/qa.json`: `by_reason` lists the episodes by failure reason, and `total_covered` and `total_below_bar` give the number covered and the number below the bar. With `enforce_quality: false` (the default), episodes below the threshold are still published, the poses in the table are the fitted poses, and the failure reasons are recorded in `qa.json`; with `true`, those episodes fail directly. **Read `qa.json` before using the poses.** Intermediate results such as the XML prior poses are in the diagnostics tree (`xml_prior.json`, `final_extrinsics.json`, `quality.json`).

```python
import json
from pathlib import Path
import pyarrow.parquet as pq

root = Path("/path/to/annotations/v1")
qa = json.loads((root / "camera_calibration/my_task/schema=one/meta/qa.json").read_text())
print("Below bar:", qa["total_below_bar"], "/ covered:", qa["total_covered"])
table = pq.read_table(root / "camera_calibration/my_task/schema=one/data/chunk-000/file-000.parquet")
pose = table["observation.camera_pose.top_camera"][0].as_py()      # list of length 16; NaN for rows that are not selected
```

## Judging completion and quality

`_dap_delivery/` in the official output stores the delivery records, which are the only proof of successful publishing; the presence of a single file does not mean the whole group is complete, so confirm with `dap progress`. Delivery success, structural integrity and model quality must be judged separately: each node provides its own quality or diagnostic information (`qa.json`, the ReID audit, `.selection.json`), which you should check as needed before downstream use.
