[English](fk-consistency.md) | [简体中文](fk-consistency.zh.md)

# FK Consistency Filter

`FKConsistencyFilter` computes the end-effector pose from the recorded joint positions (forward kinematics, FK) and compares it with the EE pose in the data. URDF models use the NumPy/standard-library implementation built into this repository; MJCF models use the official `mujoco` package. Apart from `mujoco`, which only MJCF models need, it depends on no other kinematics or deep learning libraries, and it does not modify the original Parquet files.

`mujoco` is an optional dependency (`pip install '.[mjcf]'`) that only MJCF models need; URDF models and the other Filters work as usual in an environment without MuJoCo.

FK is explicitly optional. Like any other Filter, you declare it in the `pipeline` of the run YAML, as the last group:

```yaml
pipeline:
  # ... trim / quality group
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.example.yaml
```

`config` is a path relative to the run YAML; here it points to `configs/filters/fk_consistency.example.yaml` (the run YAML lives under `configs/runs/`).

FK relies on the frame segments trimmed by the upstream groups, so declare it as the last group. Without this group no FK computation runs, and existing pipelines are not affected at all.

The SHA-256 of the model content (`model_sha256`) and the `model_path` resolved to an absolute path are both written into the resolved config (the final configuration after all configuration layers are merged and the paths are resolved), and both take part in the rerun consistency check of `run` and `aggregate`: `aggregate` requires the `config.json` of every shard under the same work root to be identical. A change of the model content (a changed hash) or of the directory that holds the model file (a changed absolute path, for example a different checkout directory on another machine) is therefore treated as a configuration mismatch.

## Models and backends

Use the canonical fields `model_path`, `model_format` and `model_sha256`:

```yaml
model_path: ../../assets/robots/yam/yam_fk.xml
model_format: auto
model_sha256: null
```

A relative `model_path` is resolved relative to the filter YAML itself. The path above is relative to a filter YAML under `configs/filters/` and points to the example MJCF model shipped in the repository (see the end of this page). `model_format: auto` detects `<robot>` (URDF) and `<mujoco>` (MJCF) from the XML root element alone; you can also set `urdf` or `mjcf` explicitly, and a mismatch with the XML root element raises an error.

`model_path` is a required field; the model joint names within an arm go into `model_joint_names`.

For URDF, the hash is the SHA-256 of the URDF file. For MJCF, `model_sha256` covers the XML bytes and the logical paths of the main XML and of every XML reached through recursive `<include>`; the bytes of external resources such as meshes and textures are not hashed. `<include file=...>` is always resolved relative to the directory of the **main MJCF file**, and so are nested includes, consistent with the MuJoCo compiler. Replacing model content covered by the hash changes `model_sha256` in the resolved config: rerunning against the same `--output`/`--work` target is then rejected as a configuration mismatch, which prevents artifacts computed with the old model from being silently overwritten by results from the new model, unless you add `--force` explicitly.

When both `model_format` and `model_sha256` are pinned, the model file may be absent when the configuration is resolved: `dfp inspect` can therefore resolve the configuration on a machine that does not have the model file, and the missing model is only reported when `run` actually loads the model to run FK; if the file exists, it is still read and its hash is verified. With `model_format: auto` or `model_sha256: null`, the file must be readable.

The model is actually loaded when the filter is **constructed** (at stage start): the joint names, the EE/base targets and the check that "every mapped joint must affect `ee_link`" are all done in this step, and a failure is reported uniformly as `<stage>: FK startup failed: ...` instead of surfacing only at evaluate time.

## Configuration parameters

Stage-level parameters (`configs/filters/fk_consistency.example.yaml` is the template; the template sets `min_valid_samples` to 8, and the table below gives the schema defaults):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `filter` | Whether to keep or filter when no arm has evidence (NA) |
| `model_path` | str | Required | Path of the FK model, resolved relative to the filter YAML |
| `model_format` | str | `auto` | `auto` / `urdf` / `mjcf` |
| `model_sha256` | str / `null` | `null` | Once pinned, the model file may be absent when the configuration is resolved |
| `frame_stride` | int | `1` | Sampling stride; must be an integer `>= 1` |
| `max_samples` | int / `null` | `null` | Upper limit of sampled frames per episode; null checks every strided frame. When not null, it must be an integer `>= 1` and `>= min_valid_samples` |
| `min_valid_samples` | int | `1` | Decided **per arm**: when the number of valid samples of the arm is below this value, `insufficient_valid_samples` is recorded and the arm becomes not-applicable. Must be an integer `>= 1` |
| `threshold_statistic` | str | `median` | Statistic compared against the threshold; only `median` / `max` are accepted |
| `trans_threshold` | float | `0.05` | Translation error threshold (meters); must be finite and `>= 0` |
| `rot_deg_threshold` | float | `15.0` | Rotation error threshold (degrees); must be finite and `>= 0` |
| `filter_on_invalid_samples` | bool | `true` | See below |
| `arms` | list[arm] | Required, non-empty | List of arms |

With `filter_on_invalid_samples: true`, `invalid_samples` is added as a filter reason as soon as the arm has any skipped, unusable sampled frame. This rule only applies to arms that have at least one valid sample (the code condition is "number of valid samples >= 1", not "reaches `min_valid_samples`"): an arm with no valid sample at all goes to not-applicable and is not filtered for this reason; an arm with a valid sample count greater than 0 but below `min_valid_samples`, and with unusable sampled frames, gets `status` `filter`, `reasons` containing `invalid_samples`, and `na_reasons` containing `insufficient_valid_samples` at the same time. As long as another arm has evidence, the whole episode is filtered.

Arm-level parameters:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | str | Required | Arm name; unique within the stage |
| `joint_signal` / `ee_signal` | str | Required | Names of the joint and EE pose signals; must be declared in the dataset YAML |
| `joint_dims` | list[int] | Required, non-empty | Joint dim indices (non-negative integers, no duplicates); the length must match `model_joint_names` |
| `model_joint_names` | list[str] | Required | Model joint names (no duplicates); they correspond to the positions after the reordering by `joint_order` |
| `joint_order` | list[int] / `null` | `null` | Reordering; if given, it must be a permutation of `0..n-1` (n is the length of `joint_dims`). See "Decision method" |
| `joint_signs` | list[float] / `null` | `null` | Sign flips; if given, the length must match `joint_dims` and all values must be finite |
| `ee_link` | str | Required | Name of the EE target |
| `ee_target_type` | str | `auto` | `link` / `body` / `site` / `auto` |
| `base_link` | str / `null` | `null` | Name of the base target; required when `logged_frame: base` |
| `base_target_type` | str | `auto` | `link` / `body` / `site` / `auto` |
| `logged_frame` | str | `world` | Reference frame of the logged pose, `world` / `base` |
| `position_dims` | list[int] | `[0, 1, 2]` | The three translation columns in the EE signal |
| `rotation_dims` | list[int] | `[3, 4, 5]` | The three rotvec columns in the EE signal |
| `tcp_offset_fk` | list[float] / `null` | `null` | Additional TCP offset; 3 finite numbers |
| `ee_rotation_offset` | list[list[float]] / `null` | `null` | Must be a genuine rotation matrix (orthogonal, determinant +1); integer matrices can be written directly |
| `trans_threshold` / `rot_deg_threshold` | float / `null` | `null` | **Per-arm threshold override** (finite and `>= 0`); null falls back to the stage-level threshold of the same name |

`position_dims` and `rotation_dims` must each contain 3 distinct non-negative integers, and the two groups must not overlap either. At runtime (after `inspect` / `run` reads the dataset metadata), the dim indices in `joint_dims` and in the EE pose are also checked so that they do not exceed the final dimension count of the corresponding signal.

## Input requirements

The dataset YAML must declare the joint and the EE pose signals separately:

```yaml
signals:
  joint:
    source_key: observation.states.joint_position
  ee_pose:
    source_key: observation.states.end_effector
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        output_name: ee
```

Inside the Filter, the EE pose uses the canonical `[x, y, z, rotvec_x, rotvec_y, rotvec_z]`. If the source data is RPY or a quaternion, you must first convert it to a rotvec through a signal orientation group: `rotation_dims` must be exactly the three rotvec output columns of some orientation group; otherwise runtime validation rejects the configuration outright instead of reading the raw RPY as a rotation vector.

## Decision method

For each arm and each deterministically sampled frame:

1. Take the values by `joint_dims`, then apply `joint_order` and `joint_signs` in that order;
2. Compute the pose of `ee_link` along the kinematics of the model;
3. Optionally apply the EE rotation offset and the TCP offset;
4. If the logged pose is base-relative, transform the FK result into the `base_link` frame;
5. Compute the translation L2 error and the rotation angle error;
6. Make the pass/filter decision from the error statistic that `threshold_statistic` selects (the median or the maximum).

The order in which these three settings take effect determines what their indices mean: `joint_order` reorders first, `joint_signs` then acts on the reordered positions, and only at the end are the `model_joint_names` matched to them position by position. In other words, `model_joint_names[i]` describes the dim `joint_dims[joint_order[i]]`, and `joint_signs[i]` also scales the reordered position `i`, not `joint_dims[i]`. When the signal is already in the model joint order, keep both `null`.

The default thresholds are `0.05 m` translation and `15°` rotation, judged by the statistic that `threshold_statistic` selects, by default the median of the errors. If any arm **that has evidence** fails, the whole slice/episode is filtered; arms with insufficient evidence are recorded as not-applicable, and only when no arm has any evidence does the whole stage go to `not_applicable_policy`. This way a single arm with no sensor attached does not turn the whole episode into FILTER and bypass `not_applicable_policy: keep`.

`threshold_statistic` decides which error statistic is compared with the threshold. `median` (the default) compares the median of the errors and therefore allows up to half of the sampled frames to exceed the threshold; `max` compares the maximum error and requires **every sampled frame** to be within the threshold.

Both statistics only count valid sampled frames; skipped, unusable frames count toward neither. The guarantee of `max` therefore covers the **verifiable sampled frames**, not every frame of the episode: with `frame_stride: 3` and `max_samples: 64`, only 64 frames of a 900-frame segment are checked. To approach a frame-by-frame guarantee, set `frame_stride` to 1 and `max_samples` to null.

The reason strings in `filter_reasons` change with the statistic (`trans_max>0.02` / `trans_median>0.05`), so you know which statistic was used just by reading the result.

`ee_rotation_offset` must be a genuine rotation matrix (orthogonal, determinant +1); integer matrices can be written directly. Every joint in `model_joint_names` must lie on the kinematic chain that drives `ee_link`; a joint mapped elsewhere raises an error at startup instead of silently producing a constant pose.

`max_samples: null` checks every strided frame; a finite value samples uniformly over the whole episode and includes the tail, so it does not only check the beginning. `max_samples: 1` takes the middle frame rather than the first frame. `max_samples` must be `>= min_valid_samples`; otherwise no episode can gather enough evidence, and this contradiction is rejected when the configuration is resolved.

## Output

The results go into the existing `episodes.jsonl`:

```json
{
  "stages": {
    "fk_consistency": {
      "status": "pass",
      "slices": [{
        "metrics": {
          "preprocessing": {"interpolation": "none"},
          "threshold_statistic": "median",
          "model_format": "mjcf",
          "model_sha256": "...",
          "arms": {
            "right": {
              "sampled_frames": 80,
              "valid_samples": 80,
              "invalid_samples": 0,
              "trans_l2_median": 0.001,
              "trans_l2_max": 0.004,
              "rot_deg_median": 0.02,
              "rot_deg_max": 0.08,
              "trans_threshold": 0.05,
              "rot_deg_threshold": 15.0,
              "status": "pass",
              "reasons": [],
              "na_reasons": []
            }
          },
          "filter_reasons": []
        }
      }]
    }
  }
}
```

The `status` of each arm is `pass`, `filter` or `not_applicable`, with the precedence: `reasons` non-empty → `filter`, otherwise `na_reasons` non-empty → `not_applicable`, otherwise `pass`. `reasons` contains only the reasons that take part in the filter decision, and each of them is collected into `filter_reasons` in the form `<arm>:<reason>`; not-applicable reasons such as insufficient evidence are recorded in `na_reasons` and do not enter `filter_reasons`. `trans_threshold` / `rot_deg_threshold` report the threshold that actually takes effect for the arm (the per-arm override or the stage default).

When no arm has valid evidence, the stage returns NA and additionally writes `na_reason: "insufficient_valid_samples"` at the top level of the metrics, which `not_applicable_policy` resolves.

Each arm whose `status` is not `pass` produces one event that covers the whole slice; `signal` is the arm name, and `error_reason` contains the statistic, the errors, the thresholds, the valid/invalid sample counts and the reason for the decision: `fk_consistency_review` for an arm with `filter`, and `fk_evaluation_unavailable` for an arm with `not_applicable`.

`summary.json.per_stage.fk_consistency` also aggregates the pass/filter/failed/skipped counts of the stage.

Whether the backend is URDF or MJCF, the results report only `model_format` and `model_sha256`.

## Supported scope

The built-in URDF backend supports:

- `fixed`
- `revolute`
- `continuous`
- `prismatic`

`floating` and `planar` joints are not supported. Every non-fixed joint that takes part in FK should be mapped explicitly through `model_joint_names`; unmapped joints use their zero position from the URDF. URDF targets use `link` (or an unambiguous `auto`).

MJCF targets use `body` or `site`; `auto` is available only when the name matches just one of the two, and a name that matches both a body and a site is reported as ambiguous. The mapping of MJCF scalar joints accepts only `hinge` and `slide`; `ball` and `free` joints are rejected. Each arm has its own `MjData` runtime context but shares the same compiled `MjModel`; for every sampled frame, `qpos` is first reset with `qpos0`, and then the mapped joints are written.

## Built-in MJCF example model

The repository ships an MJCF model used only for FK, `assets/robots/yam/yam_fk.xml`: the root body is `arm`, the six axes `joint1`–`joint6` (hinge) are located on `link_1`–`link_6` in order, and `link_6` carries the site `grasp_site`; it contains no meshes, gripper, actuators or constraints, and you can use it to get familiar with the MJCF backend. For the origin, the notes on modifications and the license, see `NOTICE.md` and `LICENSE` in the same directory. To configure an arm with it, set `model_format` to `mjcf`; use `ee_link: grasp_site` with `ee_target_type: site` for the EE target, and `base_link: arm` with `base_target_type: body` for the base target.

For the configuration template, see `configs/filters/fk_consistency.example.yaml`.
