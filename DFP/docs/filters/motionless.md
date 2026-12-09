[English](motionless.md) | [简体中文](motionless.zh.md)

# Motionless Trim Filter

`MotionlessTrimFilter` is a frame-level filter that removes stationary frames. By default it works in
two passes: it first trims the stationary waiting at the head and at the tail of an episode, as it
always did, and then removes every long stationary span inside the frames it kept. One episode can
therefore be kept as several segments, one per motion interval. With `scope: head_tail` only the
first pass runs, which is the behaviour of the earlier versions.

> Motionless does not interpolate. A transition contributes motion evidence only when both adjacent original samples are finite.

## Head and tail pass

The first pass finds the first and the last sustained motion interval of the episode and trims the
static frames before and after them. How motion is told from stillness depends on `score_mode`.

### Activity score

In the default mode, `score_mode: relative_quantile`, the filter computes for all valid dimensions
in `inputs.score` the absolute differences between real adjacent finite samples:

```text
transition[t, d] = abs(x[t + 1, d] - x[t, d])
scale[d] = max(q95(valid transitions[:, d]), abs_floor)
normalized[t, d] = transition[t, d] / scale[d]
score[t] = q80(normalized[t, valid dims at t])
```

The threshold adapts to the score distribution of the current episode:

```text
threshold = clip(
    q20(score) + frac × (q90(score) - q20(score)),
    floor,
    ceiling
)
```

Trimming is attempted only when both of the following conditions hold:

```text
q90 - q10 >= min_range
q90 >= min_high
```

It then finds runs of active transitions of length at least `min_active_run`, takes the first and
last active positions, adds `pre_roll` / `post_roll`, and applies the minimum trim length and
minimum keep length guards.

### Why a finite mask is used

Canonical signals keep missing values. Motionless computes the score only from adjacent transitions
whose original samples at both ends are finite, and requires at least `max(2, min(8, T-1))` real
transitions in a valid dimension before it takes part in scoring; it never constructs motion
evidence across a gap.

### Physical window mode

`score_mode: physical_window` replaces the episode-normalized score with fixed physical excursions,
so the sensor noise of a quiet episode is never scaled up to look like motion. It scores windows of
`physical_window_seconds` instead of single transitions and needs the FPS of the episode. The
tolerances are the ones described under [Physical tolerances](#physical-tolerances); a window is
active when any group of dimensions moves beyond its tolerance inside it:

```text
lag       = max(1, round(physical_window_seconds × fps))     # a window spans lag + 1 frames
active[t] = excursion of the window [t, t + lag] >= 1, for any group
```

A window is assessed only when every frame it covers is finite; no difference is taken across an
invalid gap. Runs of active windows shorter than `min_active_run` are ignored. A window already
reaches `lag` frames ahead, so the first active window starts up to `lag` frames before the motion,
and the kept interval always contains the whole last active window.

The trim itself follows the default mode: `pre_roll` frames before the first active window, the
last active window plus `post_roll` frames, then the `min_trim_frames` and `min_kept_frames` guards.
The behaviour differs from the default mode in these points:

- `drop_all_static` and `drop_too_short_after_trim` have no effect. An episode without a sustained
  active run is `NOT_APPLICABLE` (`na_reason=no_sustained_physical_activity`), and a candidate that
  is too short after trimming is kept as a whole (`too_short_after_trim_kept: true`).
- `static_abs_floor`, `abs_floor`, `frac`, `floor`, `ceiling`, `min_range` and `min_high` are not
  used, and `inputs.diagnostic` is not evaluated.
- The layout of the score signals must be scorable ([Physical tolerances](#physical-tolerances));
  this is checked when the run configuration is validated, so a wrong layout stops the run before
  any episode is read. An episode without a finite positive FPS raises `ValueError`.

## Static span pass

The second pass, `scope: full_episode` (the default), looks at the frames the first pass kept and
removes every span in which nothing moves for `min_static_seconds` or more. A span counts as
stationary by fixed physical measures only, so the head/tail pass may use either score mode. Inside
the kept interval it works exactly like a second Motionless stage would: the frame numbers it
reports are mapped back to the whole episode.

Each run of stillness is handled in three steps:

1. It becomes a candidate only when it lasts at least `min_static_seconds`. The duration of a run
   of `N` frames is counted as `(N - 1) / fps`, so 2.0 s needs 61 frames at 30 fps.
2. The candidate is kept when any group accumulates an excursion of at least its own tolerance over
   the span as a whole. A slow but real motion, such as a gripper closing over several seconds, never
   exceeds the tolerance inside a single window; such a span is listed in `protected_candidates`
   together with the measured excursion of every signal.
3. Otherwise `boundary_keep_seconds` of frames are kept on both sides of the span. The margin is
   taken only on a side that lies inside the episode and next to valid frames. The remainder is
   removed when it is at least `min_trim_frames` frames long; otherwise the span is left untouched.

A frame is removed only when every score signal is valid in it and it is covered by assessed
windows, so nothing is removed across an invalid gap.

`pre_roll`, `post_roll`, `min_active_run`, `drop_too_short_after_trim`, the `relative_quantile`
thresholds and `inputs.diagnostic` are not read by this pass. `drop_all_static` applies to this
pass, and to the head and tail pass when that one scores with `relative_quantile`.

### Physical tolerances

The tolerances say how far something may move inside one window, or over one candidate span,
before it counts as motion. They are shared by `physical_window` mode and the static span pass, and
they are given **in the unit of the signal**: metres for positions, radians for angles, and whatever
the gripper signal uses for the gripper.

| Tolerance | Default | Applies to dimensions with the role |
| --- | --- | --- |
| `physical_joint_rad` | 0.5 degrees | `joint`, each dimension on its own |
| `physical_position_m` | 2 mm | `ee_pos`, every three consecutive dimensions as one point |
| `physical_rotation_rad` | 0.5 degrees | `ee_rot`, every three consecutive dimensions as one orientation |
| `physical_gripper` | 0.01 | `gripper`, each dimension on its own |

The roles therefore decide how a signal is read, and a signal may mix them: a state vector of six
joints and a gripper is scored joint by joint and then by the gripper opening, an end-effector state
of position, orientation and gripper as a point, an orientation and an opening. A run of three
`ee_pos` roles is compared by the distance from the first state of the window, and a run of three
`ee_rot` roles by the rotation angle from it, so a small loop cannot cancel itself. A gripper
opening is compared by its largest minus its smallest value.

A dimension with another role, or a run of `ee_pos` / `ee_rot` roles that is not three long, cannot
be scored. The check runs when the run configuration is validated and names the signal, so the run
stops before any episode is read. A quaternion has to be declared as an orientation group in the
dataset configuration to become three `ee_rot` dimensions (see [Signal preprocessing](../signals.md)).

> The default `physical_gripper` is written for a gripper opening normalized to `[0, 1]`, where
> 0.01 is 1 % of the stroke. For a gripper width in metres it is 1 cm; set the tolerance to about
> 1 % of the stroke of your gripper in that case.

### How the two passes combine

| Head and tail pass | Static span pass | Result |
| --- | --- | --- |
| `FILTER` | not run | the head/tail result |
| `NOT_APPLICABLE` with `not_applicable_policy: filter` | not run | the head/tail result |
| any other outcome | removes nothing | the head/tail result, with the span metrics added |
| any other outcome | removes spans | `PASS` with one keep segment per motion interval |
| any other outcome | every frame is static and `drop_all_static: true` | `FILTER` with `filter_reason=all_static` |
| any other outcome | every frame is static and `drop_all_static: false` | `NOT_APPLICABLE` (`all_static_kept_by_policy`), the kept interval stays |
| any other outcome | cannot judge the kept interval | `NOT_APPLICABLE` (`too_short` / `too_short_for_physical_window`), the kept interval stays |

When the head/tail pass returns `NOT_APPLICABLE` and the second pass removes spans, the result is
`PASS` and the metrics record the reason under `head_tail_na_reason`. This is how a long wait is
still removed when the adaptive threshold finds no contrast, or when only one of six pose
dimensions moves.

## Configuration { #motionless-config }

```yaml
type: MotionlessTrimFilter
not_applicable_policy: keep
scope: full_episode
score_mode: relative_quantile
inputs:
  score: [state]
  diagnostic: [action]
static_abs_floor: 1.0e-8
abs_floor: 1.0e-6
frac: 0.15
floor: 0.03
ceiling: 0.30
min_range: 0.12
min_high: 0.20
min_active_run: 3
pre_roll: 2
post_roll: 2
min_trim_frames: 8
min_kept_frames: 33
drop_all_static: false
drop_too_short_after_trim: false
min_static_seconds: 2.0
boundary_keep_seconds: 0.1
physical_window_seconds: 0.4
physical_joint_rad: 0.008726646259971648
physical_position_m: 0.002
physical_rotation_rad: 0.008726646259971648
physical_gripper: 0.01
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `inputs.score` | list[str] | `[]` (validation requires a non-empty list) | Names of the signals that actually take part in the trim decision |
| `inputs.diagnostic` | list[str] | `[]` | Names of the signals for which only the q50/q90 metrics are computed; they do not affect trimming |
| `scope` | str | `full_episode` | `full_episode`: head and tail pass, then the static span pass; `head_tail`: head and tail pass only |
| `score_mode` | str | `relative_quantile` | Score of the head and tail pass: `relative_quantile` (adaptive threshold) or `physical_window` (fixed physical excursions) |
| `static_abs_floor` | float | `1e-8` | The episode is considered entirely static when all real differences are below this value |
| `abs_floor` | float | `1e-6` | Lower bound of the per-dimension normalization scale, to avoid division by very small numbers |
| `frac` | float | `0.15` | Position of the threshold between q20 and q90; range `[0,1]` |
| `floor` | float | `0.03` | Lower bound of the activity threshold |
| `ceiling` | float | `0.30` | Upper bound of the activity threshold (`floor <= ceiling` required) |
| `min_range` | float | `0.12` | Minimum motion contrast, measured as score q90−q10 |
| `min_high` | float | `0.20` | Minimum intensity, measured as score q90 |
| `min_active_run` | int | `3` | Minimum length of a run of active transitions (of active windows in `physical_window` mode), `>= 1` |
| `pre_roll` | int | `2` | Extra frames kept before the active interval, `>= 0` |
| `post_roll` | int | `2` | Extra frames kept after the active interval, `>= 0` |
| `min_trim_frames` | int | `8` | Head and tail: a candidate trim amount below this value is not carried out, the two ends are judged **independently**. Static spans: a span is left untouched when fewer frames than this would be removed after the margin, `>= 0` |
| `min_kept_frames` | int | `33` | Minimum useful length of the input and, in the default score mode, of the trimmed output, `>= 1` |
| `drop_all_static` | bool | `false` | Filter the episode when it is entirely static; otherwise NA |
| `drop_too_short_after_trim` | bool | `false` | Filter the whole episode when it is too short after the head/tail trim; otherwise keep the original episode (default score mode only) |
| `min_static_seconds` | float | `2.0` | Minimum duration of a static span the second pass removes, `> 0` |
| `boundary_keep_seconds` | float | `0.1` | Margin kept on both sides of a removed span, `>= 0` |
| `physical_window_seconds` | float | `0.4` | Length of the scoring window, `> 0` |
| `physical_joint_rad` | float | `0.008726646259971648` | Joint change inside a window, in radians (0.5 degrees), that counts as motion, `> 0` |
| `physical_position_m` | float | `0.002` | Position excursion inside a window, in metres, that counts as motion, `> 0` |
| `physical_rotation_rad` | float | `0.008726646259971648` | Rotation angle inside a window, in radians (0.5 degrees), that counts as motion, `> 0` |
| `physical_gripper` | float | `0.01` | Change of the gripper opening inside a window that counts as motion, in the unit of the gripper signal, `> 0` |
| `not_applicable_policy` | `keep` / `filter` | `keep` | Whether to keep or filter on NA |

Configuration validation: `floor <= ceiling`; `frac` must be within `[0,1]`; `static_abs_floor`,
`abs_floor`, `floor`, `ceiling`, `min_range` and `min_high` must be `>= 0`; `min_active_run` and
`min_kept_frames` must be integers `>= 1`, and `pre_roll`, `post_roll` and `min_trim_frames` must be
integers `>= 0`; `score_mode` must be `relative_quantile` or `physical_window` and `scope` must be
`head_tail` or `full_episode`; the four `physical_*` tolerances and `physical_window_seconds` must
be finite and `> 0` whenever `physical_window` mode or the static span pass reads them;
`min_static_seconds` must be finite and `> 0` and `boundary_keep_seconds` finite and `>= 0`;
`inputs.score` is non-empty, score/diagnostic contain no duplicates within themselves, and the
signals they reference must already be declared in the dataset YAML.

A filter YAML written before `scope` existed resolves to `scope: full_episode`, because the schema
default fills the key in. A run that must keep the earlier behaviour sets `scope: head_tail`.

The repository template `configs/filters/motionless.yaml` does not contain `inputs`: `inputs` must be
given in the filter YAML, or overridden through the dataset YAML's `filter_overrides`, the run
YAML's `overrides`, or the command-line dotlist (for example `filter_overrides.motionless.inputs` in
`configs/datasets/example_synth.yaml`). For how overriding works, see
[Configure a dataset](../configuration.md).

## Edge-case behavior

### Input too short

When `T < min_kept_frames`, the head/tail pass returns `NOT_APPLICABLE` (`na_reason=too_short`)
without any scoring. In `physical_window` mode the input must also cover one whole window. The
static span pass reports an input that does not cover one whole window as
`na_reason=too_short_for_physical_window`.

### Entirely static

In the default score mode, when all real transitions are below `static_abs_floor`:

- `drop_all_static: false` → `NOT_APPLICABLE` (`na_reason=all_static`);
- `drop_all_static: true` → `FILTER` with `filter_reason=all_static`.

With `scope: full_episode` and `drop_all_static: false`, an episode that is entirely static by the
physical tolerances is `NOT_APPLICABLE` with `na_reason=all_static_kept_by_policy`, and `FILTER` with
`filter_reason=all_static` otherwise. This also catches an episode in which the adaptive score
scales sensor noise up to activity, because no joint ever leaves its tolerance.

### Low motion contrast

In the default score mode, if the score distribution does not separate low motion from high motion clearly,
the head/tail pass returns `NOT_APPLICABLE` (`na_reason=low_motion_contrast`) instead of trimming on an
unstable threshold. The static span pass still runs on the whole episode, so waits of
`min_static_seconds` or more are removed at the head, at the tail and inside.

When there is no active run whose length reaches `min_active_run`, the filter likewise returns
`NOT_APPLICABLE`: `na_reason=no_sustained_activity` in the default mode and
`na_reason=no_sustained_physical_activity` in `physical_window` mode.

### Candidate segment too short

In the default score mode, if the length after the head/tail trim is below `min_kept_frames`:

- `drop_too_short_after_trim: false` → an explicit `PASS` that keeps `[0,T)`;
- `true` → a whole-episode `FILTER` with `filter_reason=too_short_after_trim`; `trimmed_head` /
  `trimmed_tail` are `null` in this case.

Note that the first case is a pass, not NA, because the algorithm has already obtained sufficient
evidence and made the decision "do not trim"; the metrics then record
`too_short_after_trim_kept: true`, and `trimmed_head`/`trimmed_tail` are 0.

With `physical_window` only the first case exists: the episode is kept as a whole with
`too_short_after_trim_kept: true`, whatever `drop_too_short_after_trim` is set to.

### Complete set of NA reasons

| `na_reason` | Trigger condition |
| --- | --- |
| `too_short` | The input is shorter than `min_kept_frames`; with `physical_window` in the head/tail pass also when it is shorter than one window |
| `too_short_for_physical_window` | Static span pass: the kept interval does not cover one whole window |
| `invalid_dimensions` | No dimension satisfies the real-transition requirement |
| `all_static` | All real differences are below `static_abs_floor` and `drop_all_static: false` |
| `all_static_kept_by_policy` | Static span pass: every frame of the kept interval is static and `drop_all_static: false` |
| `low_motion_contrast` | The score distribution does not satisfy `min_range` / `min_high` |
| `no_sustained_activity` | No active run reaches the length `min_active_run` |
| `no_sustained_physical_activity` | `physical_window` mode in the head/tail pass: no run of active windows reaches the length `min_active_run` |

## Output metrics

The metrics of the head/tail pass:

- `threshold`: the activity threshold computed adaptively for this episode (written once scoring
  is complete, so it is present in the `low_motion_contrast` and `no_sustained_activity` NA results
  and in pass/filter results alike); fixed at `1.0` in `physical_window` mode;
- `diagnostic.<signal>.score_q50` / `score_q90`: score quantiles of each signal in
  `inputs.diagnostic`; when that signal is too short or has no valid dimension,
  `{"skipped": "too_short"}` or `{"skipped": "no_valid_dims"}` is recorded (not evaluated in
  `physical_window` mode);
- `first_active` / `last_active`: the first and last active transition positions when the head and
  tail active runs are found, or the first and last active window starts in `physical_window` mode;
  `candidate_trimmed_head` / `candidate_trimmed_tail`: the candidate trim amounts after the minimum
  trim guard is applied;
- `score_mode`, `window_frames`, `position_threshold_m`, `rotation_threshold_rad`,
  `gripper_threshold`: `physical_window` mode only; the mode it ran with, the window length in
  frames (`lag + 1`) and the three tolerances of that mode;
- `assessed_windows`: `physical_window` mode only; the number of windows whose frames were all finite;
- `filter_reason`: present only for `FILTER` (`all_static` or `too_short_after_trim`);
- `preprocessing`: injected uniformly by the framework; Motionless does not interpolate, so it is
  always `{"interpolation": "none"}`.

With `scope: full_episode` the metrics also contain:

- `scope`: `full_episode`;
- `head_tail_na_reason`: present when the head/tail pass returned `NOT_APPLICABLE` and its reason
  is not the `na_reason` of the result;
- `static_spans`: the metrics of the second pass, with frame numbers in whole-episode frames:
  - `interval`: the frames the pass looked at, `[start, end)`, after the head/tail trim;
  - `window_frames`, `min_static_seconds`, `boundary_keep_seconds`, `boundary_keep_frames`,
    `joint_threshold_rad`, `position_threshold_m`, `rotation_threshold_rad`, `gripper_threshold`:
    the parameters it ran with; `boundary_keep_frames` is the margin rounded up to frames;
  - `static_candidates`: one entry per removed span with `start_frame` / `end_frame` (the frames
    covered by the run of static windows), `seconds`, `rejected_start` / `rejected_end` (the frames
    actually removed after the margin) and, under `signals`, the largest excursion of every signal
    over the span in units of its tolerance (`ratio`);
  - `protected_candidates`: the spans kept because a signal's cumulative excursion reached its
    tolerance, with the same fields and a `reason`;
  - `rejected_frames`, `rejected_segments`, `evaluated_segments`: the number of frames removed,
    the frame ranges removed, and the frame ranges that could be judged.

## Events

| `event_type` | Trigger condition | Covered range |
| --- | --- | --- |
| `motionless_trim_head` | The head/tail pass trims frames at the head | `[0, trimmed_head)` |
| `motionless_trim_tail` | The head/tail pass trims frames at the tail | `[T - trimmed_tail, T)` |
| `motionless_episode_filter` | The head/tail pass filters the whole episode (`filter_reason` is `all_static` or `too_short_after_trim`) | `[0, T)` |
| `motionless_full_static_span` | The static span pass removes a span, or filters an entirely static episode | The removed frames `[rejected_start, rejected_end)` |

The events of one result together cover exactly the frames that are not kept. The reason of the
first two ends with the score mode's parameters; the reason of a static span names the tolerances.
When NA is returned, the framework appends an `evaluation_unavailable` event (see
[How filters combine](index.md)).

## Example

A 100-frame episode has 20 static frames at each end; the first active transition is 20, the last is
78, and the pre/post roll are both 2. The head/tail pass alone keeps:

```json
{
  "first_active": 20,
  "last_active": 78,
  "candidate_trimmed_head": 18,
  "candidate_trimmed_tail": 18,
  "trimmed_head": 18,
  "trimmed_tail": 18
}
```

`keep_segments=[[18,82]]`. Active transition `t` denotes the frame step `t → t+1`, so the
tail computation includes the frame corresponding to `last_active + 1`.

With `score_mode: physical_window` at 30 fps the window spans 13 frames. In a 160-frame episode
whose end-effector moves 0.02 m per frame from frame 40 to 119 and is otherwise still, the first
active window starts at 28 and the last one at 118, with tolerances of 8 mm and 3 degrees:

```json
{
  "score_mode": "physical_window",
  "window_frames": 13,
  "first_active": 28,
  "last_active": 118,
  "candidate_trimmed_head": 26,
  "candidate_trimmed_tail": 27,
  "trimmed_head": 26,
  "trimmed_tail": 27
}
```

`keep_segments=[[26,133]]`: the kept interval ends after the whole last active window
(`118 + 13`) plus the 2 post-roll frames.

With the defaults, a 420-frame episode at 30 fps is still for 80 frames, moves for 80, is still for
120, moves for 60 and is still for the last 80 frames. The head/tail pass keeps `[77,342)`; the
static span pass finds the 4 s pause inside it:

```json
{
  "trimmed_head": 77,
  "trimmed_tail": 78,
  "scope": "full_episode",
  "static_spans": {
    "interval": [77, 342],
    "window_frames": 13,
    "boundary_keep_frames": 3,
    "static_candidates": [
      {
        "start_frame": 159,
        "end_frame": 280,
        "seconds": 4.0,
        "rejected_start": 162,
        "rejected_end": 277,
        "signals": {"ee": {"excursion_m": 0.0, "excursion_rad": 0.0, "ratio": 0.0}}
      }
    ],
    "protected_candidates": [],
    "rejected_frames": 115,
    "rejected_segments": [[162, 277]],
    "evaluated_segments": [[77, 342]]
  }
}
```

The final `keep_segments=[[77,162],[277,342]]`, with the events `motionless_trim_head` on
`[0,77)`, `motionless_trim_tail` on `[342,420)` and `motionless_full_static_span` on `[162,277)`.
A run of static windows starts on the last moving frame and ends on the first one after the span,
so the interior run covers frames 159 to 279; three frames are kept on both sides of it.
