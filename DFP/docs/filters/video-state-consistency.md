[English](video-state-consistency.md) | [简体中文](video-state-consistency.zh.md)

# Video and state consistency (VideoStateConsistencyFilter)

`VideoStateConsistencyFilter` is an episode-level filter: it implements the robot silhouette overlap check of Check 2 in [Qwen-RobotManip](https://arxiv.org/html/2606.17846v2) and decides whether the video frames agree with the recorded robot state. The decision follows the reference definition: projection of the URDF triangles, union of the SAM3 instance masks, IoU/recall/precision with the median/bad-frame ratio; reading the data, time alignment, results and error handling plug into this project's filter framework.

This filter decodes video, loads meshes and runs SAM3, so it depends on the optional extra: `pip install -e '.[video-state]'` (PyAV, Pillow, trimesh, torch, transformers and others).

## Decision method

This is a sampled check: frames are sampled with `frame_stride`, and when there are more than `max_samples` (2 by default), the samples are taken evenly over the whole input range. For each sampled frame, the URDF visual triangle meshes of all configured arms are projected onto the camera plane and merged into one robot mask; SAM3 obtains the robot instances with a text prompt (`sam3.prompt`) and their masks are unioned. The decision score is `tolerant_iou` (see "Overall check and fine-detail switches"); `IoU = intersection / union`, without convex hull approximation.

Each view (camera) must pass the following conditions:

- Enough valid samples: the number of evaluable frames is `>= min_valid_samples`, and their share of the sampled frames is `>= min_valid_ratio`, which prevents a pass based on only a few surviving frames;
- The median comparison score is `>= median_iou_pass`;
- The share of frames with a comparison score `< iou_threshold` is `<= bad_ratio_pass`.

Missing frames, non-finite or unavailable joint values, and a projected area below `min_rendered_area` all count as insufficient evidence. With insufficient evidence, the filter returns `not_applicable` and hands the episode to `not_applicable_policy`; if another view already has a definite failure, the failure takes precedence. When SAM3 returns a raw empty mask, the frame passes under the non-detection policy; this is not taken as a video/state mismatch (see the end of this page). Weight loading errors, missing meshes, model execution errors, video decoding errors and camera size mismatches (the width and height of the decoded frames differ from the camera YAML declaration) all raise an exception, and the stage and the episode become `failed`.

The default thresholds are engineering starting points, not the evaluation thresholds published in the paper; calibrate them for the target data.

`max_samples` is the sampling limit per input slice and per view. Slices trimmed by an upstream filter can be evaluated too, and the runner maps the events back to the original episode. If, however, this stage comes after a trimming group that produces several slices, each slice is sampled independently. To base the sampling budget on the complete episode, put the filter in a separate run that contains only complete episodes.

## Report-only mode and outputs

`report_only: true` only suppresses filtering for confirmed low overlap; it does not override `not_applicable_policy` or execution errors. A report-only configuration usually also uses `not_applicable_policy: keep`.

Per-frame metrics, the median, the bad-frame ratio and `would_filter` are written to `episodes.jsonl`. `events.jsonl` contains events only for the actually sampled frames with low overlap or insufficient evidence, each with `length: 1`, the `video_key` of the corresponding view and a `sample_status` of `anomaly` (low overlap) or `unavailable` (insufficient evidence). Frames that pass normally and frames that pass by policy because SAM detected nothing write no events; their metrics remain in `episodes.jsonl`. The summary metric `assessment_scope: sampled_frames` indicates that the decision rests on a sample only and cannot be read as a frame-by-frame detection.

| `event_type` | `sample_status` | Meaning |
| --- | --- | --- |
| `low_video_state_overlap` | `anomaly` | `tolerant_iou < iou_threshold` |
| `missing_video_frame` | `unavailable` | No video frame matches this sampled frame |
| `invalid_joint_state` | `unavailable` | Joint values are missing, non-finite or have invalid dimensions |
| `insufficient_rendered_area` | `unavailable` | The projected area (after the excluded regions are removed) is below `min_rendered_area` |

Each view is summarized under `videos.<video_key>`: `samples` (per-frame metrics: every row has `frame_index`, `valid_for_aggregation` and `sample_status`, plus `reason` when there is one; frames for which the comparison completed also have `iou`, `tolerant_iou`, `raw_iou`, `rendered_area`, `sam_area`, `intersection_area`, `union_area`, `rendered_recall` and `sam_precision`), `sampled_frames`, `valid_frames` (number of comparable measured frames), `policy_passed_frames`, `evaluated_frames`, `median_iou`, `bad_frame_ratio`, `sufficient_evidence` and `passed`. The top level has `assessment_scope`, `report_only`, `would_filter` (whether any view has a definite failure), `score_metric: tolerant_iou`, `sam_empty_mask_policy: pass`, `check_gripper` and `check_small_deviations`; with insufficient evidence there is also `na_reason: insufficient_video_state_evidence`.

Stage result: `FILTER` when a view has a definite failure and `report_only: false`; `NOT_APPLICABLE` when evidence is insufficient; otherwise `PASS`.

## Overall check and fine-detail switches

By default the check of the overall arm silhouette is kept, while the gripper and small silhouette deviation checks are turned off:

```yaml
check_gripper: false
check_small_deviations: false
small_deviation_tolerance_px: 2
gripper_ignore_margin_px: 2
```

Each `arms` entry declares its finger joints with `gripper_joints: [left_finger, right_finger]`. When the gripper check is off, the open/close signals of these joints are not read; instead, the projected bounding region of the fingers across all open/close positions is computed from the finite travel in the URDF and expanded outward by `gripper_ignore_margin_px`, then excluded from both the projection and the SAM mask. The open/close state therefore does not affect the score; other pixels inside the region do not take part in the decision either. Joints that are not declared still take part in the check. Prismatic (translational) finger joints with finite upper and lower limits are supported; unsupported mechanisms raise an explicit error instead of having their range of motion guessed.

When the small-deviation check is off, the pixel distance from each mask to the opposite silhouette is compared, allowing a difference of 2 pixels on the original image by default (a square neighborhood, i.e. the Chebyshev distance); this is not a joint-angle threshold. The decision score is `1 - pixels beyond the tolerance in both directions / union area of both masks`; with a tolerance of 0 it equals the plain IoU. Large misalignment still lowers the score; a raw empty SAM mask passes under the non-detection policy, and an insufficient projected area after the exclusions still counts as insufficient evidence.

The per-frame `iou` is the strict IoU after the exclusions, and `tolerant_iou` is the actual comparison score; `raw_iou` keeps the full-mask reference value before the exclusions (with the gripper check off, it uses a fixed finger pose that does not represent the recorded open/close state). The summary `median_iou` and the bad-frame ratio use the actual comparison score, and `score_metric: tolerant_iou` marks this. Setting either switch to `true` restores the participation of the corresponding pixels and a zero-pixel tolerance, but this does not mean that the accuracy of recognizing fine motions has been verified.

## Configuration parameters

### Stage parameters

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `filter` | Whether to keep or filter when evidence is insufficient (NA) |
| `arms` | list[arm] | `[]` (validation requires a non-empty list) | List of arms, see the table below; `name` must be non-empty and unique |
| `camera_paths` | list[str] | `[]` (required) | List of camera YAML paths; relative paths are resolved against the filter YAML; `video_key` values must not repeat |
| `arm_bases_uri` | str | `""` | Optional: a JSON artifact (local or object storage) that gives the arm base poses per episode; when given, `arm_bases_sha256` must pin it at the same time |
| `arm_bases_sha256` | str | `""` | SHA-256 of that artifact; cannot appear on its own |
| `sam3.backend` | str | `transformers` | `transformers` (Hugging Face) or `official` |
| `sam3.model_path` | str | `""` (required) | Local SAM3 model directory or `sam3.pt` file; relative paths are resolved against the filter YAML |
| `sam3.prompt` | str | `robot arms and grippers` | Text prompt; non-empty |
| `sam3.device` | str | `auto` | With `auto`, uses `cuda` when CUDA is available and `cpu` otherwise |
| `sam3.threshold` | float | `0.5` | Instance confidence threshold, range `[0,1]` |
| `sam3.mask_threshold` | float | `0.5` | Mask threshold, range `[0,1]` |
| `frame_stride` | int | `5` | Sampling stride, `>= 1` |
| `max_samples` | int | `2` | Upper limit of sampled frames per input slice and per view, `>= 1` |
| `min_valid_samples` | int | `1` | Minimum number of evaluable frames per view, `>= 1` and `<= max_samples` |
| `min_valid_ratio` | float | `0.8` | Minimum share of evaluable frames among the sampled frames per view, range `[0,1]` |
| `min_rendered_area` | int | `100` | A projected area (pixels) below this value counts as insufficient evidence, `>= 1` |
| `iou_threshold` | float | `0.35` | Bad-frame threshold: frames with a comparison score below it count as bad frames, range `[0,1]` |
| `median_iou_pass` | float | `0.45` | Pass threshold for the median comparison score, range `[0,1]` |
| `bad_ratio_pass` | float | `0.2` | Upper pass limit for the bad-frame ratio, range `[0,1]` |
| `dilation` | int | `0` | Number of pixels by which the projected mask is dilated outward, 0–32 |
| `cache_dir` | str | `/tmp/dfp-media-cache` | Local cache directory for video objects; relative paths are resolved against the filter YAML |
| `cache_max_bytes` | int | `21474836480` (20 GiB) | Cache capacity limit (bytes), `>= 1` |
| `time_tolerance_frames` | float | `0.5` | Tolerance for matching video frame times (frames), range `(0, 0.5]` |
| `report_only` | bool | `true` | Report only; do not filter on low overlap |
| `check_gripper` | bool | `false` | Whether the finger joints take part in the projection and the score |
| `check_small_deviations` | bool | `false` | Whether to check small silhouette deviations; when off, the tolerance in `small_deviation_tolerance_px` is used |
| `small_deviation_tolerance_px` | int | `2` | Tolerance for small deviations (pixels), 0–32 |
| `gripper_ignore_margin_px` | int | `2` | Number of pixels by which the gripper exclusion region is expanded outward, 0–32 |

`arm_bases_uri` can also be an object storage address: `s3://your-bucket/prefix/arm_bases.json`, or `mys3:s3://your-bucket/prefix/arm_bases.json` with a section, where `mys3` is the section name and corresponds to one configuration block in the S3 credentials file (INI format, path given by the environment variable `PETRELOSS_CONF`, `~/.petreloss.conf` by default).

### Validation rules

Validation runs at configuration resolution: `check_gripper` and `check_small_deviations` must be booleans; the pixel parameters (`small_deviation_tolerance_px`, `gripper_ignore_margin_px`, `dilation`) must be integers in 0–32; `frame_stride`, `max_samples`, `min_valid_samples`, `min_rendered_area` and `cache_max_bytes` must be positive integers, with `min_valid_samples <= max_samples`; `min_valid_ratio`, `iou_threshold`, `median_iou_pass` and `bad_ratio_pass` as well as `sam3.threshold` and `sam3.mask_threshold` must be in `[0,1]`; `time_tolerance_frames` must be in `(0, 0.5]`; `cache_dir`, `sam3.model_path` and `sam3.prompt` are required; `sam3.backend` accepts only `transformers` / `official`; every arm must have `urdf_path`, `root_link` and a non-empty `joints`, and `gripper_joints` must be non-repeating names of already mapped joints; the camera YAMLs are loaded at this step, and `video_key` values must not repeat. At run time (after the dataset metadata is read), a check verifies that the dimensions of the joints that are not excluded do not exceed the final number of dimensions of the signal.

### Arm parameters

Each `arms` entry:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | str | `""` (required) | Arm name; non-empty and unique; must correspond one-to-one with the keys of `arm_bases` in the camera YAML |
| `urdf_path` | str | `""` (required) | URDF with visual meshes; relative paths are resolved against the filter YAML |
| `root_link` | str | `""` (required) | Root link from which the projection starts |
| `package_dirs` | map[str, str] | `{}` | Mapping from `package://<name>/...` mesh paths to local directories; relative paths are resolved against the filter YAML |
| `joints` | list[joint] | `[]` (required) | List of joint mappings, see the table below |
| `gripper_joints` | list[str] | `[]` | Finger joint names; must be already mapped joints and must not repeat |

Every movable joint under `root_link` in the URDF must appear in some `joints[].names`; a URDF that contains `<mimic>` is rejected and must first be expanded into explicitly mapped joints. All visuals must be triangle meshes; having no visual mesh is an error.

### Joint mapping parameters

Each `joints` entry maps a group of URDF joints to several dimensions of the same signal:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `signal` | str | `""` | Name of the signal that holds the joint values; must be declared in the dataset YAML |
| `dims` | list[int] | `[]` | Signal dimension index for each joint (non-negative integers); the length must match `names` |
| `names` | list[str] | `[]` | URDF joint names; all mapped joint names must be unique and non-empty |
| `scales` | list[float] | `[]` | Optional scaling: `value * scales[i] + offsets[i]`; when given, the length must match `names` and all values must be finite |
| `offsets` | list[float] | `[]` | Optional offsets; same rules as `scales` |

`dims` are dimension indexes into the final layout of the signal and must be filled in according to the state layout of the target dataset; when you switch datasets, update the dataset YAML, the joint mappings and the camera calibration together.

### Overriding the arm bases per episode

`arm_bases` in the camera YAML is the same for all episodes. If the arm base changes from episode to episode, you can point `arm_bases_uri` to a JSON artifact that gives the base poses per episode and pin its content with `arm_bases_sha256` (both must be given together). Artifact format: `episodes` maps the episode index (a string) to one key in `poses`, and `poses[key]` is `{<arm name>: {"pos": [x, y, z], "quat": [w, x, y, z]}}`, which must cover every configured arm; `pos` is the position in world coordinates, and `quat` is a unit quaternion in wxyz order.

### Camera YAML

The camera YAML uses the same schema as [FK diagnostic videos](../diagnostics/fk-video.md): `video_key`, `width/height`, `fx/fy/cx/cy`, `world_pos/world_quat` in world coordinates and `arm_bases` for each arm (the keys must correspond one-to-one with `arms[].name`). The quaternion order is wxyz, and the camera frame follows OpenGL (-Z forward, +Y up); it is converted internally to an OpenCV projection. Provide undistorted pinhole camera images with the matching intrinsics; distortion, cropping, scaling and letterboxing must be reflected in the calibration. The fixed-extrinsic template does not fit wrist cameras that move with the robot. The width and height of the decoded frames must match `width/height` exactly; otherwise an error is raised for that slice.

### Example run

Filter YAML (`/path/to/filters/video_state.yaml`):

```yaml
type: VideoStateConsistencyFilter
not_applicable_policy: keep
report_only: true
camera_paths: [/path/to/cameras/top.yaml]
sam3:
  model_path: /path/to/models/sam3
  prompt: robot arms and grippers
frame_stride: 5
max_samples: 2
min_valid_samples: 1
min_valid_ratio: 0.8
min_rendered_area: 100
iou_threshold: 0.35
median_iou_pass: 0.45
bad_ratio_pass: 0.2
check_gripper: false
check_small_deviations: false
arms:
  - name: left
    urdf_path: /path/to/robot_models/my_robot/left_arm.urdf
    root_link: arm
    gripper_joints: [left_finger, right_finger]
    joints:
      - signal: state_left_joint_position
        dims: [0, 1, 2, 3, 4, 5]
        names: [joint1, joint2, joint3, joint4, joint5, joint6]
      - signal: state_left_gripper_position
        dims: [0, 0]
        names: [left_finger, right_finger]
        scales: [<displacement when open>, <-displacement when open>]   # Mapping from gripper opening to finger displacement; fill in for the target data
        offsets: [<offset>, <-offset>]
```

Run YAML (`/path/to/runs/video_state.yaml`):

```yaml
dataset: /path/to/datasets/my_dataset.yaml
output_root: /path/to/outputs
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}
pipeline:
  - group: quality
    stages:
      video_state_consistency:
        type: VideoStateConsistencyFilter
        config: /path/to/filters/video_state.yaml
min_slice_frames: 1
```

```bash
dfp inspect --config /path/to/runs/video_state.yaml
dfp run --config /path/to/runs/video_state.yaml --output /path/to/outputs \
  'dataset.root_uri=/path/to/datasets/my_dataset' \
  'pipeline.video_state_consistency.sam3.model_path=/path/to/models/sam3'
```

The `pipeline.<stage>.<parameter>` form of the command-line dotlist can override any filter parameter of that stage.

## Dependencies and models

```bash
pip install -e '.[video-state]'
python scripts/prepare_abc_yam.py
```

The repository ships the YAM robot model under `assets/robots/yam/` (see `NOTICE.md` and `LICENSE` in that directory for the source and license). The download script takes the YAM MJCF and 17 STL meshes from a pinned commit of the upstream open-source repository, verifies the SHA-256 of the upstream MJCF, converts the body/joint/visual geometry to URDF and writes the result to `datasets/robot_models/yam/`, which is ignored by Git. Only non-silhouette elements such as physics, collision and actuators are removed; the geometry and joint coordinates of the six axes and the two fingers are kept. A reference copy of the converted URDF is at `assets/robots/yam/yam_visual.urdf`; its `root_link` is `arm`, and its finger joints are `left_finger` / `right_finger`. `assets/robots/yam/yam_fk.xml` is a model for FK only; it has no meshes of its own and cannot be used for this filter.

The default is `sam3.backend: transformers`, with `sam3.model_path` pointing to a local Hugging Face SAM3 model directory and using [Sam3Model/Sam3Processor](https://huggingface.co/docs/transformers/model_doc/sam3). `backend: official` is also supported: install the official SAM3 package first, then set `model_path` to a local `sam3.pt` file or the directory that contains it. Both backends explicitly disable downloads at run time and never switch the model or the backend automatically; the official package must be installed separately, and this repository does not add it to `sys.path` dynamically. The paper uses weights fine-tuned in the robotics domain; the general SAM3 weights cannot be regarded as the paper's fine-tuned weights. This repository contains no weights; provide local weights before running a real segmentation.

Each worker lazily loads one SAM3 model and reuses it. Use a single worker for the first validation to avoid several processes competing for the GPU. Video reuses the existing local/S3 object cache, is decoded in PTS order and keeps the original resolution; SAM3 outputs and whole RGB segments are not cached. CPU triangle rasterization has no OpenGL/EGL dependency; large meshes and high resolutions increase the run time.

## Usage recommendations

First check on real frames that the arm bases, wrist ends, grippers and masks of both arms are consistent, then tune the thresholds. After confirming the weights, cameras, gripper mapping and IoU distribution, you can set `report_only: false` and a suitable NA policy. The projection does not model occlusion by the table or objects; heavy occlusion, wrong segmentation or calibration can all produce a low IoU, so review these together with the evidence.

The mapping from gripper opening to finger displacement (`scales` / `offsets`) depends on the unit and direction of the opening in the target data. Taking `assets/robots/yam/yam_visual.urdf` as an example, the finger joint travel is `left_finger` `[-0.00205, 0.0475]` and `right_finger` `[-0.0475, 0.00205]`; if the opening is already normalized and 1 means open, one usable starting mapping is `left_finger = 0.0495 * opening - 0.00205` and `right_finger = -left_finger` (`scales: [0.0495, -0.0495]`, `offsets: [-0.00205, 0.00205]`). Before use, verify and adjust `scales`/`offsets` against the unit and direction of the target data. Do not guess units from the magnitude of the values, and do not clamp the state silently.

## Pass policy when SAM detects nothing

When the video, the joints and the projection are all valid but SAM returns a raw empty mask, the sampled frame passes directly by policy. This means that the model detected nothing, not that the alignment has been verified as correct. The true zero-overlap value is kept per frame, `reason: sam_empty_mask_passed` and `passed_by_policy: true` are recorded, and `valid_for_aggregation: false` is set, so that a non-detection is not faked into a perfect IoU. The `sample_status: passed` of that frame is recorded only in the per-frame metrics in `episodes.jsonl`; no event is generated, and no log line is printed for it.

Frames with a non-detection count toward the sampling coverage requirement but do not take part in the IoU median or the bad-frame ratio. The summary metrics include `policy_passed_frames` and `evaluated_frames` (normally measured frames + policy-passed frames); `valid_frames` still counts only the comparable measured frames. When all valid samples are non-detections, the view passes, and `median_iou` and `bad_frame_ratio` are `null`. When there are non-empty masks, the decision is still made independently from the overlap metrics of those frames and is not diluted by the empty-mask frames; a definite failure in another view is not overridden either.

This policy only handles raw empty SAM masks, not masks that become empty only after the gripper region is excluded. Missing video, invalid joints and an insufficient projected area are still handled by the original insufficient-evidence policy, and model loading and inference errors still raise errors. After you change the configuration or the code, rerun so that the existing result files are updated.
