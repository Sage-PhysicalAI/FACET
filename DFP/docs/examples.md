[English](examples.md) | [简体中文](examples.zh.md)

# Example results

The frozen dataset used by the tests contains 9 episodes, covering normal trajectories, isolated
spikes, a static head and tail, action misalignment, complete stillness, a dimension that is entirely
NaN, too-short trajectories, as well as internal gaps and missing boundaries.

<div class="metric-row">
  <div class="metric"><strong>9</strong> episodes</div>
  <div class="metric"><strong>6</strong> kept</div>
  <div class="metric"><strong>3</strong> filtered</div>
  <div class="metric"><strong>450</strong> kept frames</div>
</div>

These results use the following ordered-group configuration:

```yaml
pipeline:
  - group: trim
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
  - group: quality
    stages:
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
min_slice_frames: 1
```

> Groups run in declaration order. Stages within the same group evaluate the same input slices
> independently, and the frame-level keep regions are intersected at the end of the group. Group and
> stage names must match `[A-Za-z0-9_-]+`; both are unique within a run, and stage names are also
> globally unique across groups. Filter parameter overrides are still written as
> `pipeline.<stage>.<parameter>`. Dotlist can set the top-level `min_slice_frames`; rewriting the
> order or the membership of groups through dotlist is not supported, they are declared only in YAML.

--8<-- "docs/assets/images/filter-effects.svg"

## Isolated spike: only one frame is removed

A large spike was added artificially to `state[40, 0]` of Episode 1. Sudden Change generates one
event; below is this line from `events.jsonl` (keys already sorted lexicographically):

```json
{"dim":0,"episode_index":1,"error_reason":"state[0] 帧40突变；残差=4.98599931（阈值0.08），加速度差分=9.97042339（阈值0.16），jerk差分=14.956961（阈值0.25）；判定：残差超限且加速度差分或jerk差分超限；指标基于本过滤器插值和平滑处理。 视频定位不可用：未配置复核视角或未提供媒体上下文。","event_type":"sudden_change_flag","frame_index":40,"length":1,"seq":0,"signal":"state","stage":"sudden_change","video_key":null,"video_time_range":null}
```

The six keys `episode_index`, `frame_index`, `stage`, `signal`, `dim` and `event_type` plus `seq`
form the sort prefix; `length` is the number of frames involved, and `error_reason` is the decision basis for humans to read (the filters currently write this note in Chinese). This test dataset has no review camera configured, so `video_key` and
`video_time_range` are `null`, and the reason is appended to the end of `error_reason`. For a
complete description of each field, see [Understanding the outputs](outputs.md).

In the end, the whole episode is not deleted; instead you get:

```json
{
  "status": "kept",
  "keep_segments": [[0, 40], [41, 80]]
}
```

Whatever prediction horizon the model uses, downstream sampling must not cross frame 40. The training
repository should compute the start points within each of the two kept segments separately, according
to its own horizon, history and stride.

## Static head and tail: the motion body is kept

The first 20 and the last 20 frames of Episode 2 are static. Motionless Trim detects the active
transitions and applies a 2-frame pre/post roll. The first four fields below are taken from
`stages.motionless.slices[0].metrics`, and `keep_segments` is a top-level episode field; they are
shown side by side here for comparison (no such combined object exists in `episodes.jsonl`):

```json
{
  "first_active": 20,
  "last_active": 78,
  "trimmed_head": 18,
  "trimmed_tail": 18,
  "keep_segments": [[18, 82]]
}
```

The head endpoint 18 = `first_active`(20) − `pre_roll`(2). The tail endpoint 82 =
`last_active`(78) + 2 + `post_roll`(2): `active[t]` describes the transition `t → t+1`, and the
half-open interval must also include `t+1`, hence the fixed +2 correction on top of the post roll.

## Action misalignment: the whole episode is rejected

The action of Episode 3 is shifted circularly. The best lag of each joint is `-5..-7`, which means
that state appears to change before action, violating the `leads_state` semantics. Below is the
diagnostic record of a single dimension, taken from
`stages.trend_alignment.slices[0].metrics.comparisons.<comparison name>.dims."0"`:

```json
{
  "lag": -5,
  "corr": 0.9985,
  "da": 0.8919,
  "reason": "state_leads",
  "status": "fail"
}
```

Here the correlation is high and yet the result is a failure: the correlation is used to locate the
lag, and the actual pass condition also includes the temporal direction and the directional
agreement.

## Completely static and too-short trajectories

These two kinds usually return `not_applicable`, and the final result is decided by the Filter's
`not_applicable_policy`:

- Sudden Change and Motionless default to `keep`;
- Trend Alignment defaults to `filter`, because there is not enough evidence that state and action
  are aligned.

"Not applicable" is therefore not an implicit pass. Every Filter or comparison must explicitly choose
a conservative or a lenient policy. Note that `not_applicable` appears only in a slice's `status`:
before writing to disk, the policy has already resolved it to `pass` or `filter` in
`effective_status`; see [Understanding the outputs](outputs.md#group-and-slice-audit).

One exception deserves its own configuration: the stationary arm in a single-arm task. When all
mandatory dims of a comparison are skipped for `low_motion` (`na_reason` is
`mandatory_dims_low_motion`), both state and action are stationary, which is itself evidence that
they are aligned. The result is then decided by the comparison's `low_motion_policy`; setting it to
`keep` avoids filtering an entire episode in which the right arm moves normally and the left arm is
stationary.
