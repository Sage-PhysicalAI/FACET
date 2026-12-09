[English](video-quality.md) | [简体中文](video-quality.zh.md)

# Video quality (VideoQualityFilter)

`VideoQualityFilter` is a frame-level Filter: it decodes each physical video file sequentially with PyAV and caches, for every frame, the PTS, the mean luminance, the luminance p99 and the frame difference of the downscaled grayscale image, and from these it finds black frames, missing frames and static candidates. When the same shared video file is used by several episodes, the metrics are not extracted repeatedly, and the whole RGB video is never held in memory; adjusting the black/static thresholds does not cause re-decoding, while a change of `analysis_width` or `crop` produces a new metrics cache.

This Filter decodes video and processes images, so it depends on the optional extra: `pip install '.[diagnostics]'` (PyAV, Pillow).

By default `report_only: true`: no frames are removed; only intervals, events and counts are recorded.

## Decision logic

- **Time matching**: the PTS is matched through the episode timestamp plus the video's `from_timestamp`, with a tolerance of `time_tolerance_frames` frames; when the timestamp is missing, it falls back to `frame_index / fps`. Differing time bases must be corrected in the conversion layer; they cannot be hidden by increasing the tolerance.
- **Missing frames**: when the decoder reports corruption, the metrics of the frames decoded so far are kept; data rows that match no video frame are recorded as `missing_or_undecodable`. Resynchronization after corruption is not implemented.
- **Black frames**: mean luminance `<= black_mean` and luminance p99 `<= black_p99`.
- **Static candidate**: a data row for which every decoded frame difference between it and the previous data row is no more than `static_pixel_delta` (the lower state FPS between two data rows does not hide the visual motion in between), and for which `motion_signals` provide the evidence of position change: the differences between adjacent samples are all `<= motion_epsilon`. Frames within `gripper_protection_seconds` before and after gripper motion (a dim with role `gripper` changes by more than `motion_epsilon`) are protected and never flagged as static, but the protection does not hide black screens or missing frames. A static segment whose duration reaches `static_seconds` is handled according to `static_scope`: `boundaries` (the default) flags only the static segments at the beginning or the end, `all` flags all of them, and `off` turns static detection off.
- **Merging**: an anomaly in any view in `video_keys` is merged into the anomaly of the whole frame.

The granularity of the check is the video observation matched to a data row; no extra training frame indices are created for the unused video frames between two data rows. Network/storage errors count as execution failures (stage `failed`). Blur scoring and per-camera validity masks are not implemented.

`motion_epsilon` uses the canonical numeric unit of the motion signals, so choose signals with compatible units; when a motion signal has no valid dim at all, static detection is turned off as a whole. `crop` is the pixel ROI `[x0, y0, x1, y1]` before downscaling, used to exclude padded black borders; an ROI outside the decoded frame raises an error at evaluation time.

## Configuration parameters

Repository template: `configs/filters/video_quality.yaml` (replace the signal names in its `motion_signals` with those of your dataset). Example with placeholders:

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

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `video_keys` | list[str] | `[]` (validation requires a non-empty list) | Video views to check (LeRobot video feature names); no duplicates |
| `cache_dir` | str | `/tmp/dfp-media-cache` | Root directory of the local cache (both the video objects and the metrics cache live under it); non-empty |
| `cache_max_bytes` | int | `21474836480` (20 GiB) | Capacity limit of the video object cache (bytes), `>= 1` |
| `feature_cache_max_bytes` | int | `1073741824` (1 GiB) | Capacity limit of the per-frame metrics cache (bytes), `>= 1` |
| `analysis_width` | int | `160` | Width of the downscaled grayscale image (pixels), `>= 4`; a change produces a new metrics cache |
| `crop` | list[int] | `[]` | Pixel ROI before downscaling `[x0, y0, x1, y1]`, non-negative with `x0 < x1` and `y0 < y1`; empty means no crop |
| `time_tolerance_frames` | float | `0.5` | Time matching tolerance for video frames (frames); must be finite and `> 0` |
| `black_mean` | float | `5.0` | Upper limit of the mean luminance of a black frame; must be finite and `>= 0` |
| `black_p99` | float | `12.0` | Upper limit of the luminance p99 of a black frame; must be finite and `>= 0` |
| `static_pixel_delta` | float | `0.5` | Upper limit of the grayscale difference between adjacent frames that counts as static; must be finite and `>= 0` |
| `static_seconds` | float | `5.0` | Minimum duration of a static segment (seconds); must be finite and `> 0` |
| `static_scope` | str | `boundaries` | `boundaries` / `all` / `off` |
| `motion_signals` | list[str] | `[]` | Names of the signals that provide the evidence of position change; must be declared in the dataset YAML |
| `motion_epsilon` | float | `0.001` | Position-change threshold, in the canonical numeric unit of the motion signals; must be finite and `>= 0` |
| `gripper_protection_seconds` | float | `0.5` | Protection duration before and after gripper motion (seconds); must be finite and `>= 0` |
| `report_only` | bool | `true` | Report only: no frames are removed |
| `not_applicable_policy` | `keep` / `filter` | `filter` | Validated, but this Filter never returns NA, so there is no situation where it takes effect |

## Output

The metrics of each view are under `videos.<video_key>`: `intervals` (three kinds of intervals, `missing_or_undecodable`, `black` and `static_candidate`, each entry a `[start, end)` within the slice), `decode_error` (the name of the error type reported by the decoder, `null` if there is none) and `missing_frames`. The top level also holds `report_only`, `flagged_frames` (the number of frames that are anomalous in any view) and `preprocessing.interpolation: "none"`, which the framework injects.

| `event_type` | Description |
| --- | --- |
| `missing_or_undecodable` | Intervals of data rows that matched no usable video frame |
| `black` | Black frame intervals |
| `static_candidate` | Static candidate intervals |

In every event, `signal` and `video_key` are the corresponding video view, and `length` is the length of the interval.

With `report_only: true`, the stage is always `PASS` with `keep_segments=[[0, T]]`; with `false`, `keep_segments` is the complement of the anomalous frames, and the result is `FILTER` when the anomalies cover every frame. This Filter never returns `NOT_APPLICABLE`.

For the complete steps to run it, see [End-to-end example](../tutorial.md).
