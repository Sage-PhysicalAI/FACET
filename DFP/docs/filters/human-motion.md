[English](human-motion.md) | [简体中文](human-motion.zh.md)

# Human Motion Trim Filter

`HumanMotionTrimFilter` (human motion trim) is a frame-level filter: it reads only the positions, rotations and validity flags of both hands, searches a period at the start of the original episode (0 to 6 seconds by default), and takes the ending transition of the last sustained horizontal common motion as the trim point, removing the frames before it. If that segment continues up to the search limit, it trims up to the limit. When no motion segment qualifies, it keeps the whole episode, trims no tail, and reads no video, task text, action or gripper angles.

## Decision process

1. Positions are median-smoothed locally over `smoothing_seconds` (0.12 seconds by default), and the displacement of both hands over a `lag_seconds` interval (0.2 seconds by default) is computed. The whole search range is checked with windows of `window_seconds` (0.4 seconds by default) advanced in steps of `step_seconds` (0.04 seconds by default); the initial standing or turning does not have to be part of a motion segment.
2. A window qualifies when the median common horizontal speed of both hands is at least `min_common_speed` (0.05 m/s by default), the median share of the squared horizontal components is at least `min_horizontal_fraction` (80% by default) and the median cosine between the horizontal displacement directions of the two hands is at least `min_direction_cosine` (0.8 by default); the range of the distance between the two hands must not exceed `max_distance_span` (4 cm by default), and the vertical position range of each hand must not exceed `max_vertical_span` (6 cm by default). In addition, the maximum change in the relative orientation of the two hands within the window, measured from the start of the window, must not exceed `max_relative_rotation_deg` (10° by default). The rotation angle of a single hand in world coordinates is not restricted, so that both hands turning with the body are not excluded; there is no constraint on the cumulative distance of a segment either.
3. Short internal interruptions are merged (the centers of the qualifying windows on both sides are at most `max_gap_seconds` apart, 0.2 seconds by default), and only motion segments with a window support range of at least `min_motion_seconds` (0.8 seconds by default) are kept, so isolated short actions are not treated as sustained motion.
4. The last qualifying motion segment is selected. A regular end point is the midpoint between the centers of the last qualifying window and the next non-qualifying window, rounded forward to a whole frame; it is the estimated transition at which the common horizontal motion turns into a pause, vertical motion, separation of the hands or a similar state, not the peak of an arbitrary position change.
5. When the last qualifying window extends to the search limit and the last lag displacement still satisfies the speed, horizontal-share and direction conditions on its own, the trim goes straight to the limit and the trim point is not moved any earlier. The trim must be at least `min_trim_seconds` (0.6 seconds by default) and at least `min_kept_frames` (33 frames by default) must remain after it; otherwise the filter returns `NOT_APPLICABLE`.

For example, with no movement from 0 to 3 seconds, walking closer from 3 to 5 seconds and manipulation starting at 5 seconds, the initial stillness does not affect the detection of the later motion segment, and the trim refers to the end of the last motion at about 5 seconds. When several motion segments exist, the last one is selected; the filter does not return early at the first change.

All decisions and the median smoothing are confined to the search range; data beyond the limit is not used. For a short episode, the checked range ends at the actual end, and the minimum kept length still has to be met. All durations in seconds are converted to frames with the actual FPS of the episode.

## Inputs and coordinate conventions

| Input | Convention |
| --- | --- |
| `inputs.right_pose` / `inputs.left_pose` | One raw 9-dimensional signal per side: xyz (the first 3 columns, position in meters) + rot6d (the first two rows of the rotation matrix). The final layout of the signal must have exactly 9 dimensions and must not contain an orientation group |
| `inputs.right_gripper` / `inputs.left_gripper` | Optional bindings; this filter does not read them |
| `inputs.validity` | List of validity signals; all must be finite 1s over the search range |

Both hands must be in a common coordinate frame; `vertical_axis` (`2` by default, i.e. z) should approximate the vertical direction. The caller is responsible for confirming this; gravity is not estimated automatically.

The example configuration `configs/filters/human_motion.yaml` binds `right_pose` / `left_pose` to two 9-dimensional pose signals and lists two validity signals in `validity`. When a position in the search range is invalid or a validity flag is missing, the whole episode is kept (`NOT_APPLICABLE`); nothing is interpolated, and motion evidence is not built across gaps. Positions are only median-smoothed, which suppresses brief numerical noise. Rotations are decoded into orthogonal matrices with Gram–Schmidt; missing, non-finite or degenerate rotations (a row vector with norm below `1e-6`) also lead to keeping the episode, and an identity matrix must not replace a missing rotation. Grippers do not enter the computation directly; a signal listed in `validity` that marks a whole frame as invalid also leads to keeping the episode.

The rotation angle is the SO(3) geodesic angle, `acos((trace(R0.T @ Rt)-1)/2)`, and the relative rotation of the two hands is `R_right.T @ R_left`. When both hands rotate together, any time-varying common world rotation cancels in the relative rotation. A rotation of one hand alone, or rotations of the two hands that differ, changes the relative orientation, and a window that exceeds the limit does not count as translation. Perfectly synchronized rotations of both wrists cancel as well; this case cannot be told apart from the body carrying both hands along as it turns. A window whose relative rotation exceeds the limit is judged non-qualifying directly; there is no separate duration parameter.

## Configuration and outputs

### Configuration parameters

The complete parameters are in `configs/filters/human_motion.yaml`. `max_trim_seconds` can shrink the search range, but values above 6 seconds are not allowed. By default the whole prefix is checked from second 0; the motion does not have to occur at the very start.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `keep` | Whether to keep or filter when evidence is insufficient (NA) |
| `inputs.right_pose` | str | `""` (required) | Name of the 9-dimensional pose signal of the right hand |
| `inputs.left_pose` | str | `""` (required) | Name of the 9-dimensional pose signal of the left hand; must differ from `right_pose` |
| `inputs.right_gripper` | str | `""` | Optional binding; not read |
| `inputs.left_gripper` | str | `""` | Optional binding; not read |
| `inputs.validity` | list[str] | `[]` | Names of validity signals; must not repeat and must not share a name with a pose signal |
| `max_trim_seconds` | float | `6.0` | Length of the search range (seconds), range `(0, 6]` |
| `vertical_axis` | int | `2` | Vertical axis index, `0` / `1` / `2` |
| `smoothing_seconds` | float | `0.12` | Window of the position median smoothing (seconds) |
| `lag_seconds` | float | `0.2` | Interval used to compute the displacement of both hands (seconds); must be `> 0` and less than `window_seconds` |
| `window_seconds` | float | `0.4` | Length of the check window (seconds); must be `> 0` and `<= min_motion_seconds` |
| `step_seconds` | float | `0.04` | Sliding step of the window (seconds); must be `> 0` and `<= window_seconds` |
| `min_motion_seconds` | float | `0.8` | Shortest window support range of a motion segment (seconds); must be `> 0` and `<= max_trim_seconds` |
| `max_gap_seconds` | float | `0.2` | Upper limit of internal interruptions that can be merged (seconds); must be `< min_motion_seconds` |
| `min_common_speed` | float | `0.05` | Lower bound of the median common horizontal speed of both hands (m/s) |
| `min_direction_cosine` | float | `0.8` | Lower bound of the median cosine between the horizontal displacement directions of both hands, range `(0, 1]` |
| `min_horizontal_fraction` | float | `0.8` | Lower bound of the median share of the squared horizontal components, range `(0, 1]` |
| `max_distance_span` | float | `0.04` | Maximum change of the distance between the two hands within a window (meters) |
| `max_vertical_span` | float | `0.06` | Maximum change of the vertical position of each hand within a window (meters) |
| `max_relative_rotation_deg` | float | `10.0` | Maximum change in the relative orientation of both hands within a window, measured from the start of the window (degrees), `<= 180` |
| `min_trim_seconds` | float | `0.6` | Minimum trim (seconds); must be `<= max_trim_seconds`; returns NA when not reached |
| `min_kept_frames` | int | `33` | Minimum number of frames for the input and after trimming, `>= 1` |

Beyond the per-field constraints in the table above, all durations and scale parameters must be finite and `>= 0`; the signals referenced by `right_pose` / `left_pose` and `validity` must already be declared in the dataset YAML.

### Example run

Declare the filter as the first group (it requires the slice to start at the beginning of the episode). The example run YAML is under `configs/runs/`, with `dataset` pointing to a dataset YAML written as described in [Configure a dataset](../configuration.md):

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

The formats of the result files (`episodes.jsonl`, `events.jsonl`, `summary.json`, `manifest.json`) are described in [Understanding the outputs](../outputs.md); the keep regions refer to the original data.

### Metrics and events

On success it returns `[cut, T)` (`T` is the number of frames in the episode) and emits one `human_motion_trim_head` event covering `[0, cut)`.

| Metrics field | Meaning |
| --- | --- |
| `strategy` | Always `last_horizontal_motion_relative_rotation_v5` |
| `trimmed_head` / `trimmed_tail` | Number of frames actually trimmed; this filter only trims the head, so `trimmed_tail` is 0, and both are 0 for NA |
| `evidence_start_frame` / `searched_until_frame` | First and last frame of the search range: 0 and `min(T - 1, max_trim_seconds × fps rounded down)` |
| `vertical_axis` | The vertical axis in effect |
| `motion_runs` | All qualifying motion segments; each entry has `start_frame`, `end_frame`, `support_end_frame`, `duration_seconds` and `reaches_cap` |
| `motion_run_count` | Number of qualifying motion segments |
| `common_motion_start_frame` / `common_motion_end_frame` / `transition_frame` | Start and end point of the last selected segment (the end point is the trim point) |
| `candidate_trimmed_head` | Candidate number of trimmed frames, equal to `transition_frame` |
| `trigger` | `last_motion_end` (ends before the search limit) or `moving_at_cap` (extends to the search limit) |
| `rotation_rejected_windows` / `relative_rotation_rejected_windows` | Number of windows that qualify on position but are excluded because the relative rotation of both hands exceeded the limit; both have the same value |
| `max_relative_rotation_deg` | The relative rotation threshold in effect |

### All NA reasons

| `na_reason` | Trigger condition |
| --- | --- |
| `not_original_prefix` | The `frame_offset` of the slice is not 0 (the slice does not start at the beginning of the original episode), which avoids treating the middle of a trajectory as the start again |
| `invalid_fps` | The episode FPS is non-finite or `<= 0` |
| `too_short` | The episode is shorter than `min_kept_frames` |
| `too_short_prefix` | The search range cannot hold one window |
| `invalid_dimensions` | A pose signal does not have 9 dimensions |
| `invalid_prefix_samples` | A position in the search range is non-finite, a dimension is invalid, or a validity signal is not finite 1s throughout |
| `invalid_rotation` | rot6d is missing, non-finite or degenerate |
| `no_sustained_horizontal_motion` | There is no qualifying motion segment |
| `candidate_too_early` | The trim point is earlier than `min_trim_seconds` |
| `too_short_after_trim` | Fewer than `min_kept_frames` frames remain after trimming |

When evidence is insufficient, it returns `NOT_APPLICABLE` and keeps the episode; keep `not_applicable_policy: keep`. For NA, the metrics contain only the fields already written up to that step (at least `trimmed_head`, `trimmed_tail` and `strategy`) plus `na_reason`; the framework appends an `evaluation_unavailable` event (see [How filters combine](index.md)). This filter never returns `FILTER`.

## Limitations

The last horizontal common motion is not necessarily walking; manipulation such as carrying with both hands, pulling or reaching may be taken as the last segment and cause a wrong trim. A stable distance between the hands does not prove that they are empty either. Large vertical body motion, different poses of the two hands or tracking noise may split a walking segment or make it go undetected. The relative rotation constraint of both hands excludes windows where the orientation relationship between the hands changes clearly, but it does not prove that all manipulation has been excluded. This is a candidate trim from uniform numerical rules, with no guarantee of task semantics; verify it on video. The parameters are stage-level, and one stage uses the same parameters for all episodes.
