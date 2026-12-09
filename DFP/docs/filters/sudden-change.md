[English](sudden-change.md) | [简体中文](sudden-change.zh.md)

# Sudden Change Filter

`SuddenChangeFilter` detects, at the frame level, sudden changes that do not fit the local trend.
Hit frames are removed from the keep regions and recorded in `events.jsonl`; the rest of the episode
remains usable.

> Sudden Change linearly fills non-finite values inside the current slice for smoothing and derivatives. The original finite mask still flags missing frames as sudden-change events, and an entirely invalid dimension is skipped.

## Decision logic

For each valid dimension of each input signal:

1. Suppress isolated noise with a cascade of 3-point and 5-point rolling medians;
2. Obtain the trend with local Savitzky–Golay polynomial smoothing (window 11, polyorder 3);
3. Compute three anomaly measures:
   - `residual = abs(x - trend)`;
   - `accel = abs(diff(x, order=2))`;
   - `jerk = abs(diff(x, order=3))`;
4. Build an adaptive threshold for each anomaly measure;
5. Flag the frame when the residual exceeds its threshold and at least one of accel or jerk exceeds
   its threshold;
6. Raw non-finite samples in a valid dimension are also flagged directly.

The thresholds are:

```text
threshold(metric, dim) = multiplier × max(
    role_absolute_floor,
    role_range_fraction × (q99(x) - q01(x)),
    metric_scale × scaled_MAD(metric)
)
```

The three components each guard a different situation: the absolute floor prevents over-sensitivity
on low-noise trajectories; the range fraction grows with the dynamic range of the episode; the MAD
adapts robustly to the true noise level.

The smoothing parameters (the 3- and 5-point windows of the median cascade, window=11 and
polyorder=3 for Savitzky–Golay) are hard-coded and are not adjusted through configuration. The
windows shrink automatically with the trajectory length: an even window is increased by 1 to make it
odd, and a window longer than the trajectory shrinks to the length (or to the length minus 1, to
keep it odd), with a lower bound of 1. When hit frames are written to `events.jsonl`, `event_type`
is fixed to `sudden_change_flag`.

## Role thresholds

The role determines two coefficients in the threshold formula at once: the absolute floor and the
range fraction.

Absolute floors:

| role | residual | accel | jerk |
| --- | ---: | ---: | ---: |
| `ee_pos` | 0.018 | 0.032 | 0.052 |
| `ee_rot` | 0.16 | 0.28 | 0.45 |
| `joint` | 0.08 | 0.16 | 0.25 |
| `gripper` / `hand` | 0.18 | 0.30 | 0.45 |
| `velocity` | 0.80 | 1.50 | 2.50 |
| `other` | 0.12 | 0.20 | 0.30 |

These floors are tied to the units of the canonical signals. If your data uses different units, prefer
unifying them with `scale` in the signal configuration over creating many robot-specific
multipliers for the same filter. The role is taken from each dimension's own role; a role not listed
in the table above is treated as `other`.

Range fractions (dimensionless; multiplied by the dynamic range `q99 - q01` before taking the max):

| role | residual | accel | jerk |
| --- | ---: | ---: | ---: |
| `ee_pos` | 0.025 | 0.045 | 0.070 |
| `ee_rot` | 0.035 | 0.060 | 0.090 |
| `joint` | 0.035 | 0.060 | 0.090 |
| `gripper` / `hand` | 0.060 | 0.090 | 0.130 |
| `velocity` | 0.050 | 0.080 | 0.120 |
| `other` | 0.040 | 0.070 | 0.100 |

## Configuration { #sudden-change-config }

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

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `inputs` | list[str] | `[]` (validation requires a non-empty list) | Names of the signals that take part in detection; must reference signals declared in the dataset YAML, without duplicates |
| `multiplier` | float | `1.0` | Scales all thresholds at once; must be `> 0`. A larger value is more lenient and flags fewer frames |
| `scale_residual` | float | `6.0` | MAD multiplier of the residual; must be `> 0`. A larger value is more lenient toward deviations from the trend |
| `scale_accel` | float | `6.0` | MAD multiplier of the second-order difference; must be `> 0`. A larger value is more lenient toward sudden changes in velocity |
| `scale_jerk` | float | `6.0` | MAD multiplier of the third-order difference; must be `> 0`. A larger value is more lenient toward sharp changes |
| `min_episode_len` | int | `8` | Minimum length that allows smoothing; must be an integer `>= 4`. A larger value turns more short trajectories into NA |
| `not_applicable_policy` | `keep` / `filter` | `keep` | Whether to keep or filter when there is no valid dimension or the trajectory is too short (NA) |

Configuration validation: `inputs` is non-empty, has no duplicates and references declared signals;
`multiplier` and the three `scale_*` fields must be `> 0`; `min_episode_len` must be an integer
`>= 4`.

The repository template `configs/filters/sudden_change.yaml` does not contain `inputs`: `inputs` must
be given in the filter YAML, or overridden through the dataset YAML's `filter_overrides`, the run
YAML's `overrides`, or the command-line dotlist (for example
`filter_overrides.sudden_change.inputs` in `configs/datasets/example_synth.yaml`). For how
overriding works, see [Configure a dataset](../configuration.md).

NA has two `na_reason` values: `too_short_for_smoothing` (length below `min_episode_len`) and
`invalid_dimensions` (no input signal has a valid dimension). When a single signal has no valid
dimension but the other signals can still be analyzed, that signal's metrics are recorded as
`{"flagged_frames": 0, "skipped": "no_valid_dims"}`.

## Output metrics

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

A frame can be hit by several signals/dims at once, but `flagged_total` is the deduplicated frame
count at the episode level. Events keep all the hit sources.

## Events

Each hit (signal × dimension × frame) produces one `sudden_change_flag` event: `length` is 1, and
`signal` / `dim` point to the hit signal and dimension; for a hit on a non-finite sample,
`error_reason` states that the raw signal is non-finite. `frame_index` is the frame number within
the slice and is mapped back to the original episode coordinates when the result is written. When
every frame is hit, the stage is `FILTER` (`keep_segments=[]`). When NA is returned, the framework
appends an `evaluation_unavailable` event (see [How filters combine](index.md)).

## Tuning tips

- Many normal high-speed actions are false positives: confirm the roles and units first, then raise
  `multiplier` in small steps;
- Sensor jumps in slow trajectories are missed: lower `scale_residual`, but do not bypass the
  absolute floor;
- A contiguous stretch of data is missing: the missing frames are flagged, which is expected; the
  interpolation only serves to stabilize the trend computation;
- Short episodes: the smoothing windows shrink automatically, but a length below `min_episode_len`
  explicitly returns NA.
