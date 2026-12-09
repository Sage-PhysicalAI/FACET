[English](signals.md) | [简体中文](signals.zh.md)

# Signal preprocessing

Filters do not read arbitrary Parquet columns directly; they consume named canonical signals. This lets one set of algorithms handle the feature names, units and orientation representations of different robots.

## Processing order

For each signal, DFP processes in the following order:

1. Read the `[T, D]` vector column from `source_key`;
2. Select and reorder the dimensions with `include_dims`;
3. Apply the per-dimension `scale`;
4. Use the explicit `dim_names`, or keep the LeRobot feature names;
5. Normalize each orientation group into a continuous rotvec;
6. Keep NaN/Inf in the ordinary dimensions and record the original `finite_mask`; write invalid orientation frames as NaN;
7. Use the explicit `roles`, or infer the roles from the names.

> Building a canonical signal completes dimension selection, scaling, naming, orientation normalization and role inference in that order; it keeps NaN and infinite values in the ordinary dimensions, writes invalid orientation frames as NaN, and records the original finite mask. The reader never fills in missing samples, nor does it smooth or resample: one sample corresponds to one row in the Parquet, and the time axis is determined by the dataset's own `fps`. Every downstream slice is rebuilt from the raw matrix of that slice, so normalization and the validity check depend only on the frames within that slice.

Filters that need dense input must create local fill values inside their own `evaluate()` and keep letting the original mask decide whether evidence is valid; they must not modify the read-only `episode.signals` or `episode.raw` (the reader sets these arrays to numpy read-only, and an accidental write raises immediately).

## Dimension selection, scaling and naming

```yaml
signals:
  state:
    source_key: observation.state
    include_dims: [0, 1, 2, 6]
    scale: [1.0, 1.0, 1.0, 0.01]
    dim_names: [joint_0.pos, joint_1.pos, joint_2.pos, gripper.pos]
    roles: [joint, joint, joint, gripper]
    orientation: []
```

`scale`, `dim_names` and `roles` must have a length equal to the number of selected dimensions; each element of `scale` must be a finite number (an int is allowed, a bool is not). `include_dims` allows no duplicates and no out-of-range values. Note when validation happens: when `include_dims` is given explicitly, the length check runs at configuration load time; with `include_dims: null` the number of selected dimensions depends on the feature width of the dataset, so the length check and the out-of-range check are both deferred until after the dataset metadata is loaded (at run time), and only then do they report an error.

## Orientation normalization

Three input representations are supported:

| Representation | Input width | Output width | Supported units | Additional configuration |
| --- | ---: | ---: | ---: | --- |
| `rpy` | 3 | 3 | `rad`, `deg` | — |
| `rotvec` | 3 | 3 | `rad`, `deg` | — |
| `quaternion` | 4 | 3 | `rad`, `deg` (not used in the computation) | `quat_order: xyzw\|wxyz` |

!!! warning "quaternion groups compress dimensions"

    The output of every orientation group is always a 3-dimensional rotvec. A `quaternion` group therefore compresses 4 input dimensions into 3 output dimensions, and the final index of every dimension after that group moves one position earlier. When you configure a filter's `dims`, `dim_map` and `mandatory_dims`, always rely on the final indices printed by `dfp inspect`, and do not derive them from the raw feature indices.

The deg→rad conversion by `unit` takes effect only for `rpy` and `rotvec`. Quaternion components are not converted between units, so the `scale` of the corresponding dimensions must be 1. The values of `unit` and `quat_order` are validated for every representation (even though `rpy`/`rotvec` do not use `quat_order`); they just do not affect the result.

### RPY convention and output definition

The three components of `rpy` are roll, pitch and yaw in that order, using the extrinsic x-y-z sequence in a right-handed coordinate frame: first rotate by roll about the fixed x axis, then by pitch about the y axis, and finally by yaw about the z axis, that is, `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.

The output of all three representations is a rotation vector (axis direction × rotation angle) in radians, and the magnitude of its principal value lies in `[0, π]`; when it is exactly π, the sign of the axis is chosen so that the first non-zero component is positive, which makes the result unique. A continuity step across ±π follows: for each valid sample, among the candidates obtained by adding or subtracting integer multiples of 2π along the same axis, the one closest to the previous accepted vector is selected, so the magnitude of an output vector can exceed π.

One signal can declare several orientation groups, but they must not overlap; the `dims` of each group must be a contiguous ascending range whose length equals the input width, and the groups are processed in ascending order of `dims[0]`. The final dimension names after the replacement must be globally unique within that signal and match `^[A-Za-z0-9_.-]+$`; when you customize `output_name`, take care not to reuse the name of an ordinary dimension.

```yaml
signals:
  state:
    source_key: observation.state
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        quat_order: xyzw
        output_name: ee
```

The example above replaces `[3, 4, 5]` in the coordinates of the selected dimensions with:

```text
ee.rotvec_x
ee.rotvec_y
ee.rotvec_z
```

When `output_name` is omitted or null, the output names fall back in order to: the longest common dotted prefix of the group's dimension names (`dim_names` or the LeRobot feature names); when there is no common prefix, `orient{k}` (k is the group index in ascending order of `dims[0]`).

Quaternions are normalized first and go through hemisphere alignment. Whether a sample is valid is decided per representation: `quaternion` requires all four components to be finite and the magnitude to be greater than `1e-12`; `rpy` and `rotvec` require all three components to be finite. The rotvec is then made continuous across the ±π branches.

Validity is computed per slice, at two granularities. Ordinary dimensions: a dimension is valid as long as at least one finite value exists in the current slice. Orientation group: the 3 output dimensions live or die together as a group, either all valid or all invalid. The `valid_dims` that a filter sees belongs to the slice it is evaluating; what `dfp inspect --episode N` prints is the `valid_dims` of the whole episode.

A group is invalid for one of two reasons, written to `orientation_groups["<group index>"].invalid_reason` (the group index is the ordinal string after sorting by `dims[0]`):

- `no_valid_samples`: the slice contains no valid sample at all, and the output is an entire column of NaN;
- `branch_ambiguous`: an ambiguous ±π branch jump exists that cannot be resolved. It is triggered when the previous accepted vector has a magnitude greater than π, the current sample is close to the identity rotation (magnitude less than 0.1 rad), and the axis differs from the previous step by more than 0.1 rad. In this case the 3 output columns keep the values after the continuity step, `finite_mask` stays `True`, and only `valid_dims` becomes `False`.

The same entry also records `jump_indices` (the indices of the frames that trigger `branch_ambiguous`) and `large_step_count` (the number of times the distance between the accepted vectors of adjacent valid samples exceeds π/2).

These diagnostics are written to the top-level `preprocess` field of each line in `episodes.jsonl` and are computed over the whole episode: `preprocess.signals.<signal>.orientation_groups["<group index>"]` and `preprocess.signals.<signal>.role_conflicts` (each item of the latter contains `dim_name` and the matched `hits`).

## Role inference

When `roles` is not filled in explicitly, DFP infers the roles from the dimension names by priority:

| Matching feature | Role |
| --- | --- |
| `vel` | `velocity` |
| `gripper` | `gripper` |
| `hand`, `finger` | `hand` |
| `joint`, `.pos` | `joint` |
| `roll`, `pitch`, `yaw`, `quat`, `rot` | `ee_rot` |
| `.x`, `.y`, `.z` | `ee_pos` |
| Anything else | `other` |

Matching is done on the lower-case form of the name. `.x`, `.y` and `.z` require a preceding dot and a position at the end of a word/at a word boundary; they are not an arbitrary substring match.

The role affects the lower bound of the absolute thresholds of `SuddenChangeFilter`. When a name matches several rules at once, for example `gripper.pos` matches both `gripper` and `joint`, the role earlier in the table above takes precedence, and the diagnostic information is kept in `role_conflicts`. `role_conflicts` is produced only when `roles` is not given explicitly, and only for non-orientation output dimensions.

Explicit `roles` are checked only for length and type; their values are not validated. The roles that filters recognize are `velocity`, `gripper`, `hand`, `joint`, `ee_rot`, `ee_pos` and `other`; Sudden Change treats values outside the table as `other`.

The length of explicit `roles` is counted on the dimensions after selection (before the orientation replacement), so the dimensions covered by an orientation group must also be given a placeholder role; however, the final role of these dimensions is always `ee_rot`, and the placeholder value never takes effect.

## Verify the layout with inspect

```bash
dfp inspect --config CONFIG [--episode N] [overrides...]
```

Without `--episode`, `inspect` prints the dataset summary, the final layout of each signal, and the full configuration of each group and stage, in that order. The output below comes from a seven-dimensional synthetic dataset (dimensions 3–5 are the RPY orientation, and the output name falls back to `orient0`) and only demonstrates the format; the value of `config=` is single-line canonical JSON, and the two longer lines are abbreviated here:

```text
dataset: example_synth  episodes: 2  fps: 30.0
signal state (observation.state) final layout:
  [  0] joint_0.pos  role=joint
  [  1] joint_1.pos  role=joint
  [  2] joint_2.pos  role=joint
  [  3] orient0.rotvec_x  role=ee_rot
  [  4] orient0.rotvec_y  role=ee_rot
  [  5] orient0.rotvec_z  role=ee_rot
  [  6] gripper.pos  role=gripper
  group pre[3:6] -> final[3:6] rpy/rad output=orient0
signal action (action) final layout:
  [  0] joint_0.pos  role=joint
  [  1] joint_1.pos  role=joint
  [  2] joint_2.pos  role=joint
  [  3] joint_3.pos  role=joint
  [  4] joint_4.pos  role=joint
  [  5] joint_5.pos  role=joint
  [  6] gripper.pos  role=gripper
group default:
  stage motionless (MotionlessTrimFilter):
    config={"abs_floor":1e-06,"ceiling":0.3,"drop_all_static":false,...}
  stage sudden_change (SuddenChangeFilter):
    config={"inputs":["state","action"],"min_episode_len":8,"multiplier":1.0,"not_applicable_policy":"keep","scale_accel":6.0,"scale_jerk":6.0,"scale_residual":6.0,"type":"SuddenChangeFilter"}
  stage trend_alignment (TrendAlignmentFilter):
    config={"allow_negative_lag":0,"comparisons":[{"action_semantics":"absolute",...}]
```

- The first line is the dataset name, the number of episodes and the FPS.
- Each signal first lists its final dimensions: the index, the dimension name and the role. An orientation group gets an additional line `group pre[a:b] -> final[c:d] <representation>/<unit> output=<name>` (a quaternion group also carries `quat_order`): the `[a, b)` range in the `pre` coordinates of the selected dimensions is replaced by the `[c, d)` range in the final coordinates.
- Each group lists its stages and the full filter configuration after the four layers are merged.

`--episode N` additionally reads the specified episode and prints the shape of each signal and the `valid_dims` of the whole episode at the end (signals sorted by name):

```text
episode 1 signal action: shape=(80, 7) valid_dims=[True, True, True, True, True, True, True]
episode 1 signal state: shape=(80, 7) valid_dims=[True, True, True, False, False, False, True]
```

In the example above, the orientation group of `state` has no valid sample at all (`no_valid_samples`), so its 3 output dimensions are recorded as `False` together.

When `--episode` points to an index that does not exist in the dataset, `inspect` prints the configuration and then ends with a single line `error: ` (the error message is empty) and exit code 1. When the specified episode fails to read (for example, the column for `source_key` is missing), it prints `episode <N>: read failed: <reason>` and the exit code is still 0.

Dotlist overrides with the same syntax as `dfp run` can be appended to the end of the command (a dotlist is an `a.b=value` argument at the end of the command line). Before you set a filter's `dims`, `dim_map` or `mandatory_dims`, rely on the indices shown here.
