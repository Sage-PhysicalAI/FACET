[English](trend-alignment.md) | [简体中文](trend-alignment.zh.md)

# Trend Alignment Filter

`TrendAlignmentFilter` is an episode-level quality gate: it checks whether the action agrees with the motion direction of the state, and whether the action leads the state or stays in sync with it within a reasonable time.

> Trend Alignment builds an evaluate-local filled view for each referenced signal. Motion, adjacency, lag overlap and directional agreement remain gated by the original masks, so interpolation cannot create evidence across a missing gap.

--8<-- "docs/assets/images/trend-lag.svg"

## Per-dimension decision flow

Each comparison can use different state/action signals and a different dimension mapping. For each analyzable dimension:

1. Build the comparable series according to `action_semantics`;
2. Apply rolling median and rolling mean smoothing, in that order;
3. Check the motion range and the robust scale of the differences;
4. Search `[-max_lag, +max_lag]` for the lag with the highest Pearson correlation;
5. Compute the directional agreement DA over the active transitions at the best lag;
6. Decide pass/fail from the lag and DA.

```text
DA = mean(sign(Δstate) == sign(Δaction))
```

Near-stationary differences do not take part in DA. A transition counts as active as soon as **either side**, the state difference or the action difference, exceeds its own activity threshold (OR semantics); the thresholds are determined by the robust scale of each series' differences and `eps_frac`, and are at least `1e-8`.

## Action semantics

| Value | When it applies | How the series are compared |
| --- | --- | --- |
| `absolute` | The action is a target position or an absolute command | The smoothed state and the action are compared directly |
| `delta` + `integrate` | The action is a per-step increment | The action is accumulated from the initial state and then compared with the state |
| `delta` + `state_delta` | The action is a change of state | `diff(state)` is aligned with the action and compared |
| `state_mirror` | The action is really a mirror of the state or a diagnostic column | Similar to absolute, but `state_leads` is only recorded as a warning |

`delta` cannot reference orientation output dims (neither on the state side nor on the action side), because rotation vector increments cannot safely be accumulated dim by dim as ordinary scalars.

In `delta` + `integrate` mode, the validity of the integrated series is a **prefix accumulation**: the integrated value of a frame is valid only if the initial state is finite and every action increment before it is finite. A single missing value invalidates all integrated samples after it, and those samples take no part in the lag and DA computation.

## Lag semantics

A positive lag aligns `state[lag:]` with `action[:-lag]`, which means the action happens first and matches `action_timing: leads_state`.

The choice of the best lag is deterministic: the lag with the highest correlation is taken first; if correlations tie, the lag with the smaller absolute value wins; if they still tie, a positive lag wins over a negative one.

If the best lag is below `-allow_negative_lag`, the dim fails with the reason `state_leads`. No matter how high the correlation is, it does not override this timing failure.

With `lag_corr_tolerance > 0`, if a negative lag is only marginally better than a non-negative lag, the Filter may choose the non-negative candidate within the tolerance, which reduces the sign jitter caused by noise.

## Comparison configuration

The `comparisons` of a stage is a list, and each comparison can use different signals and a different dimension mapping:

```yaml
comparisons:
  - name: joint_abs
    state_signal: state
    action_signal: action
    dims: [0, 1, 2, 3, 4, 5]
    dim_map: null
    action_semantics: absolute
    action_timing: leads_state
    delta_compare_mode: integrate
    mandatory_dims: [0, 1, 2, 3, 4]
    optional_dims: [5]
    skip_dims: []
    gripper_dims: [5]
    threshold: null
    gripper_threshold: null
    not_applicable_policy: null
    low_motion_policy: null
```

`mandatory_dims`, `optional_dims` and `skip_dims` must be mutually exclusive, and their union must be exactly `dims`. The comparison `name` must be unique within the stage and may only use the portable character set (`A-Za-z0-9_.-`). `gripper_dims` must be a subset of `dims`.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | str | Required | Comparison name |
| `state_signal` / `action_signal` | str | Required | Names of the signals that take part in the comparison; must be declared in the dataset YAML |
| `dims` | list[int] | `[]` (validation requires a non-empty list) | Indices of the state dims that take part in the comparison; non-negative integers, no duplicates |
| `dim_map` | map[int, int] / `null` | `null` | State dim → action dim; `null` means the same index. When provided explicitly, the key set must be exactly all of `dims` (including `skip_dims`), and the values must be non-negative integers without duplicates |
| `action_semantics` | str | `absolute` | `absolute` / `delta` / `state_mirror`; see the table above |
| `action_timing` | str | `leads_state` | `leads_state` is currently the only valid value; any other value raises an error immediately |
| `delta_compare_mode` | str | `integrate` | How to compare under `delta` semantics: `integrate` / `state_delta` |
| `mandatory_dims` | list[int] | `[]` | Core dims that must have analysis evidence |
| `optional_dims` | list[int] | `[]` | Dims where `state_leads` or `low_da` is downgraded to a warning |
| `skip_dims` | list[int] | `[]` | Skipped explicitly by configuration; they still belong to `dims`, and an explicit `dim_map` must still provide entries for them; only the evaluate stage does not read them |
| `gripper_dims` | list[int] | `[]` | State dims that use the separate `gripper_threshold`; must be a subset of `dims` |
| `threshold` | float / `null` | `null` | DA threshold for ordinary dims, range `[0,1]`; null inherits the stage default |
| `gripper_threshold` | float / `null` | `null` | DA threshold for gripper dims, range `[0,1]`; when null, the stage-level `gripper_threshold` is used first, and if that is null too, the value falls back to this comparison's `threshold` |
| `not_applicable_policy` | `keep` / `filter` / `null` | `null` | keep/filter when the comparison has no evidence; null inherits from the stage |
| `low_motion_policy` | `keep` / `filter` / `null` | `null` | keep/filter when all mandatory dims have low motion; when null, the stage-level `low_motion_policy` is used first, and if that is null too, the value falls back to this comparison's `not_applicable_policy` |

If none of the analyzable mandatory dims produces an analysis result in the end, the comparison returns NA instead of passing unconditionally. NA is resolved in two branches according to its reason:

- All mandatory dims are skipped for **low motion** → `na_reason="mandatory_dims_low_motion"`, which `low_motion_policy` resolves. Low motion is judged from the maximum of the state and action motion ranges; both sides being stationary is itself evidence of agreement, so single-arm tasks usually configure `keep` for it separately;
- Every other case (no correlation, too few DA points, invalid dims, and so on) → `na_reason="no_analyzed_mandatory_dims"`, which `not_applicable_policy` resolves.

A comparison with an empty `mandatory_dims` skips the "must have an analysis result" check: even if every dim is skipped, it is handled as `pass` (`failed_dims` is 0).

## Stage configuration { #trend-stage-config }

```yaml
type: TrendAlignmentFilter
not_applicable_policy: filter
low_motion_policy: null
# comparisons: required, at least one; for the fields see the section above
threshold: 0.65
gripper_threshold: null
max_lag: 10
allow_negative_lag: 0
lag_corr_tolerance: 0.0
median_window: 5
mean_window: 7
min_length: 24
min_overlap: 16
min_da_points: 8
eps_frac: 0.02
max_bad_dims: 0
min_motion_range: 0.01
min_motion_diff_scale: 0.0
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `comparisons` | list | `[]` (validation requires at least one) | List of comparisons; for the fields see the section above |
| `not_applicable_policy` | `keep` / `filter` | `filter` | Default resolution policy when a comparison has no evidence |
| `low_motion_policy` | `keep` / `filter` / `null` | `null` | Default resolution policy when all mandatory dims have low motion; when null, falls back to the `not_applicable_policy` of each comparison |
| `threshold` | float | `0.65` | Default directional agreement threshold, range `[0,1]` |
| `gripper_threshold` | float / `null` | `null` | Default gripper threshold; when null, equals the ordinary threshold |
| `max_lag` | int | `10` | Maximum number of frames to search in both directions, `>= 0` |
| `allow_negative_lag` | int | `0` | Number of frames of slight negative lag that is acceptable, `>= 0` |
| `lag_corr_tolerance` | float | `0.0` | Correlation tolerance between a negative lag and the non-negative candidates, `>= 0` |
| `median_window` | int | `5` | Window of the first smoothing stage, `>= 1` |
| `mean_window` | int | `7` | Window of the second smoothing stage, `>= 1` |
| `min_length` | int | `24` | Shortest episode length a comparison needs, `>= 1` |
| `min_overlap` | int | `16` | Shortest aligned length a lag candidate needs, `>= 1`; the candidate also needs at least 3 valid paired samples |
| `min_da_points` | int | `8` | Minimum number of active points the DA decision needs, `>= 1` |
| `eps_frac` | float | `0.02` | Scale fraction used to exclude near-stationary differences, `>= 0` |
| `max_bad_dims` | int | `0` | Number of failed dims a comparison tolerates, `>= 0` |
| `min_motion_range` | float | `0.01` | Minimum dynamic range of the smoothed state/action series, `>= 0` |
| `min_motion_diff_scale` | float | `0.0` | Minimum robust scale of the differences, `>= 0` |

The parameters are validated strictly when the configuration is resolved: the `threshold` / `gripper_threshold` of the stage and of each comparison must be in `[0,1]`; `max_lag`, `allow_negative_lag` and `max_bad_dims` must be integers `>= 0`; `median_window`, `mean_window`, `min_length`, `min_overlap` and `min_da_points` must be integers `>= 1`; `lag_corr_tolerance`, `eps_frac`, `min_motion_range` and `min_motion_diff_scale` must be `>= 0`. At runtime (after the dataset metadata is read), the values of `dims` and `dim_map` are also checked so that they do not exceed the final dimension count of the corresponding signal.

The repository template `configs/filters/trend_alignment.yaml` does not contain `comparisons`: provide `comparisons` in the filter YAML, or override it through `filter_overrides` in the dataset YAML, `overrides` in the run YAML or a command-line dotlist (for example `filter_overrides.trend_alignment.comparisons` in `configs/datasets/example_synth.yaml`). For how overriding works, see [Configure a dataset](../configuration.md).

## Output metrics

The top level of the stage metrics holds `preprocessing` (interpolation audit) and `comparisons`; the latter contains the results of each comparison under the comparison name:

| Key | Description |
| --- | --- |
| `raw_status` | Raw decision of the comparison: `pass` / `filter` / `not_applicable` / `failed` |
| `effective_status` | Final decision after NA is resolved by the policy: `pass` / `filter` / `failed` |
| `na_reason` | Present only for NA: `too_short`, `no_analyzable_dims`, `no_analyzable_mandatory_dims`, `mandatory_dims_low_motion`, `no_analyzed_mandatory_dims` |
| `failed_dims` / `warned_dims` | Counts of the failed dims and of the dims downgraded to a warning |
| `mirror_only` | `true` only with `action_semantics: state_mirror`; indicates that lag violations are only warnings |
| `error` | Present only when this comparison raised an exception; the exception is isolated and the other comparisons still produce diagnostics |
| `dims` | Per-dim results, keyed by state dim (string keys) |

The `status` of a per-dim entry is `pass` / `fail` / `warn` / `skip`. Dims whose analysis completed also carry `dim_name`, `lag`, `corr`, `corr_at_lag0`, `da`, `points`, `threshold`, `motion_range` and `motion_diff_scale`. The complete set of `reason` values:

| Reason | Status | Description |
| --- | --- | --- |
| `configured_skip` | skip | Skipped explicitly through `skip_dims` |
| `invalid_dimension/state` | skip | The state-side dim has no valid samples |
| `invalid_dimension/action` | skip | The action-side dim has no valid samples |
| `low_motion` | skip | The motion range or the difference scale is below the threshold |
| `no_valid_correlation` | skip | No lag candidate produces a valid correlation |
| `insufficient_da_points` | skip | The number of active transitions is below `min_da_points` |
| `state_leads` | fail/warn | The best lag is below `-allow_negative_lag` |
| `low_da` | fail/warn | DA is below the threshold of that dim |

Note that the `evaluate` of TrendAlignment never returns a stage-level `NOT_APPLICABLE` to the framework: NA is resolved into `effective_status` inside each comparison by the policies above. The slice `status` of this stage in `episodes.jsonl` is therefore only ever `pass` / `filter` / `failed`.

## Multiple comparisons

A stage can configure several comparisons at the same time, for example when the joint positions and the gripper use different signals. An exception in one comparison is isolated, and the diagnostics of the other comparisons are kept.

The final priority:

```text
Any comparison failed  → stage FAILED
Otherwise any comparison filter → stage FILTER
Otherwise → stage PASS
```

## Tuning tips

- Set `max_lag` first from the FPS and the control period; its unit is frames;
- If the best lag flips sign at random around 0, increase `lag_corr_tolerance` or `allow_negative_lag` slightly;
- High correlation but `low_da`: check the action semantics, dim_map and smoothing windows;
- Many `low_motion` results: confirm the signal scale, then adjust `min_motion_range`;
- Many `insufficient_da_points` results: before lowering `min_da_points`, confirm that the episodes really contain enough motion;
- Gripper open/close trajectories are usually sparse; make them optional and configure a separate threshold for them.

## Review events

A trend dim with `status: warn` is kept only in the metrics in `episodes.jsonl` (including `warned_dims`); one WARNING log line is printed for each warning dim, containing the episode, node, input segment range, comparison, dim and the decision metrics; these warnings are not written to `events.jsonl`. Even when other dims cause the comparison to filter, they are not written to events either. A dim with `status: fail` emits a `trend_alignment_review` event (`signal` is the comparison name, `dim` is the state dim; the event covers the whole slice); when the comparison is NA, a `trend_evaluation_unavailable` event is emitted. The event range denotes the input segment that took part in the overall statistics; it does not locate the anomaly frame by frame. Failed dims may be tolerated by `max_bad_dims`, so whether the episode is kept or dropped still follows the episode's decision. Result files are not updated automatically once written; after you change the configuration, run again.
