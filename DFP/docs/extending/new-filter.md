[English](new-filter.md) | [简体中文](new-filter.zh.md)

# Implementing a new filter

A filter is more than `evaluate()`. To take part in deterministic execution, it must also provide a
configuration schema, static/runtime validation and registration information.

This page implements a frame-level `PositionEnvelopeFilter`: it removes the frames in which the
absolute value of any valid dimension exceeds the upper limit.

## 1. Define the schema

Create `dfp/filters/position_envelope.py`:

```python title="dfp/filters/position_envelope.py"
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from omegaconf import MISSING

from ..utils.segments import flags_to_keep_segments
from ..utils.validation import is_strict_int_at_least, require
from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)


@dataclass
class PositionEnvelopeSchema:
    type: str = "PositionEnvelopeFilter"
    not_applicable_policy: str = "keep"
    input: str = MISSING
    max_abs: float = MISSING
    min_episode_len: int = 1
```

The schema is the strict boundary of every configuration layer: the filter YAML,
`dataset.filter_overrides`, the `overrides` of the run and the dotlist are four layers that are
**each** validated against the same schema; an unknown key in any layer fails, and `int` does not
accept bool. Besides scalars, the schema also supports nested dataclasses (such as the `inputs` of
Motionless) and typed mappings (such as `dict[int, int]`). Do not use an untyped arbitrary
dictionary in place of explicit fields.

Note that `MISSING` is **not** enforced by the merge stage: for a `MISSING` field that no layer
provides, `strict_merge` resolves it to the literal `'???'` instead of raising an error. Required
fields must be checked explicitly in `validate_config` (see below); otherwise `'???'` flows into
the algorithm as a string and raises a `TypeError` that is hard to locate.

## 2. Static validation

Static validation may rely only on the resolved configuration and the signal declarations; it
cannot assume that the dataset is already open:

```python
def _validate_config(stage_name, config, signals) -> None:
    validate_not_applicable_policy(stage_name, config)
    # strict_merge resolves an omitted MISSING field to the literal '???'
    # sentinel, so required fields must be rejected here explicitly.
    require(
        type(config["input"]) is str and config["input"] != MISSING,
        f"{stage_name}: input is required",
    )
    if config["input"] not in signals:
        raise ValueError(
            f"{stage_name}: unknown signal {config['input']!r}"
        )
    require(config["max_abs"] != MISSING, f"{stage_name}: max_abs is required")
    require(config["max_abs"] > 0, f"{stage_name}: max_abs must be > 0")
    require(
        is_strict_int_at_least(config["min_episode_len"], 1),
        f"{stage_name}: min_episode_len must be int >= 1",
    )
```

If the validation needs the final number of dimensions after preprocessing or the orientation
layout, also implement the `validate_runtime(stage_name, config, layouts)` hook. Runtime validation
takes place before the manifest is published.

## 3. Implement evaluate

```python
class PositionEnvelopeFilter(BaseFilter):
    unit = "frame"

    def evaluate(self, episode) -> StageResult:
        cfg = self.config
        length = episode.length
        if length < cfg["min_episode_len"]:
            return StageResult.na("too_short", length)

        name = cfg["input"]
        values = episode.signals[name]
        finite = episode.finite_mask[name]
        valid = episode.valid_dims[name]
        if not valid.any():
            return StageResult.na("invalid_dimensions", length)

        # Canonical values preserve NaN/Inf; finite_mask keeps original
        # missing samples explicit regardless of the numeric predicate.
        active_values = values[:, valid]
        active_finite = finite[:, valid]
        flags = (np.abs(active_values) > float(cfg["max_abs"])).any(axis=1)
        flags |= (~active_finite).any(axis=1)
        segments = flags_to_keep_segments(flags)
        metrics = {
            "input": name,
            "max_abs": float(cfg["max_abs"]),
            "flagged_frames": int(flags.sum()),
        }
        if not segments:
            return StageResult(StageStatus.FILTER, [], metrics)
        return StageResult(StageStatus.PASS, segments, metrics)
```

### When dense input is needed

If the algorithm must obtain dense arrays before smoothing or differencing, create the filled
values inside the filter, for this evaluate call only:

```python
import numpy as np

from dfp.filters.base import (
    BaseFilter,
    StageResult,
    StageStatus,
    interpolate_stage_signal,
)


class DenseInputFilter(BaseFilter):
    unit = "frame"
    INTERPOLATION = "linear_nonfinite"

    def evaluate(self, episode):
        filled, audit = interpolate_stage_signal(episode.signals["state"])
        original_mask = episode.finite_mask["state"]
        valid_dims = episode.valid_dims["state"]
        metrics = {
            "preprocessing": {
                "interpolation": self.INTERPOLATION,
                "signals": {"state": audit},
            },
            "original_finite_values": int(original_mask[:, valid_dims].sum()),
        }
        if not valid_dims.any():
            metrics["na_reason"] = "invalid_dimensions"
            return StageResult(
                StageStatus.NOT_APPLICABLE,
                [[0, episode.length]],
                metrics,
            )
        metrics["filled_abs_max"] = float(
            np.max(np.abs(filled[:, valid_dims]))
        )
        return StageResult(
            StageStatus.PASS,
            [[0, episode.length]],
            metrics,
        )
```

`metrics["preprocessing"]` can be generated directly with the ready-made
`self.preprocessing_metrics(signals)` helper (the built-in filters all do this). Even when a filter
does not write this entry at all, the framework adds `preprocessing.interpolation` to the slice
metrics automatically (taken from the class attribute `INTERPOLATION`), so the audit field is never
missing.

Any configurable interpolation strategy is part of the filter behavior and must be an explicit
field of the resolved config: it takes part in the rerun consistency comparison of
`run`/`aggregate` together with the rest of the configuration.

### Return value contract

| `unit` | status | `keep_segments` |
| --- | --- | --- |
| `frame` | `PASS` | Non-empty, sorted, non-overlapping `[start,end)` |
| `frame` | `FILTER` / `FAILED` | `[]` |
| `frame` | `NOT_APPLICABLE` | `[[0,T]]`; prefer `StageResult.na()` |
| `episode` | Any | `None` |

Do not modify `episode.signals`; these arrays are read-only. An exception raised by a filter is
converted into a failed stage by the framework, but branches that are expected in the domain should
return structured metrics on their own.

If you output events, every event must contain all the prefix fields used for deterministic
ordering:

```python
{
    "episode_index": episode.index,
    "frame_index": int(frame),
    "stage": self.stage_name,
    "signal": name,
    "dim": int(dim),
    "event_type": "position_envelope_flag",
}
```

The framework validates events strictly: `episode_index` must equal the current `episode.index`,
`stage` must equal `self.stage_name`, and `frame_index` must fall in `[0, T)`; `episode_index`,
`frame_index` and `dim` must be strict ints (bool is rejected), and `signal` and `event_type` must
be strings.

`T` is the length of the current slice, and `frame_index` is likewise a
**relative index within the slice**. The `episode` that the filter receives is an object rebuilt
for the current slice: `episode.frame_offset` records its start in the original episode, and
`episode.index` keeps the number of the original episode. Before writing to disk, the framework
adds `frame_offset` to the `frame_index` of every event, so the frame numbers in the artifacts are
all in original-episode coordinates and the filter does not need to convert them itself.

Besides the prefix fields, there are a few optional fields that must satisfy the following when
given:

| Field | Requirement |
| --- | --- |
| `length` | Strict int, ≥ 1, and `frame_index + length <= T`; treated as 1 when omitted |
| `error_reason` | Non-blank string; when omitted, the framework fills in `<stage>: <event_type>` |
| `video_key` / `video_uri` | Non-empty string, or `null` |
| `video_time_range` | A list of two finite numbers satisfying `0 <= first <= last`; or `null` |

When validation fails, the slice is handled as an exception and recorded as `failed`.

The built-in filters all build their events with `review_event` from `dfp/filters/events.py`, which
fills in the prefix fields, `length` and the three review fields (`video_uri`, `video_key`,
`video_time_range`) in one go:

```python
from .events import review_event

event = review_event(
    episode,
    self.stage_name,
    "position_envelope_flag",   # event_type
    f"{name}[{dim}] exceeds ±{cfg['max_abs']} at frame {frame}",  # error_reason, for humans to read
    start=frame,                # first frame within the slice, 0 by default
    length=1,                   # number of frames involved; when omitted it extends to the slice end
    signal=name,
    dim=int(dim),
)
```

`number()` in the same module formats numbers as stable short strings. `video_key` and
`video_time_range` are filled in by the framework for all events after the filter returns, so a
filter usually does not need to set them itself.

In addition, when a filter returns `NOT_APPLICABLE` for a slice without attaching any event, the
framework adds an `evaluation_unavailable` event automatically; it covers the whole slice and its
`error_reason` is "Unable to complete a valid decision: <na_reason>; this is not a confirmed
quality anomaly.". It serves as evidence for human review and takes no part in resolving
`not_applicable_policy`.

### When video or row timestamps are needed

When you set the class attribute `REQUIRES_MEDIA` to `True` (the default is `False`), the runner
injects `self.media` (a `MediaSource`) into this filter and has the reader additionally read the
`timestamp` and `task_index` columns of the data into `episode.row_times` and
`episode.task_indices` respectively. In this case the timestamp sequence must be finite and
non-decreasing; otherwise the episode fails to read. The commonly used methods of `MediaSource`:

| Method | Purpose |
| --- | --- |
| `media.times(episode, video_key)` | The per-frame timestamps of the episode on a given video stream; returns `(ref, times)` |
| `media.frame_urls(episode, video_key, indices, cfg)` | Decodes the specified frames, scales them and encodes them as JPEG data URLs |
| `media.rgb_frames(episode, video_key, indices, cfg)` | Decodes the specified frames and returns RGB at the original resolution |
| `media.quality_features(episode, video_key, cfg)` | Per-frame brightness and inter-frame difference features; the result is cached |
| `media.instruction(episode)` | The task text of the episode |

Pass `self.config` as `cfg`; fields such as its `cache_dir` decide where the cache lives. Reference
implementations are `dfp/filters/video_quality.py` and `dfp/filters/instruction_consistency.py`.

A filter that reads no video and only wants its events to carry the review perspective does not
need `REQUIRES_MEDIA`: the runner sets `self.review_media` and `self.review_video_key` on every
filter and, after the filter returns, adds `video_key` and `video_time_range` to the events
automatically.

## 4. Declare the FilterDefinition

```python
FILTER_DEFINITION = FilterDefinition(
    filter_class=PositionEnvelopeFilter,
    schema=PositionEnvelopeSchema,
    validate_config=_validate_config,
)
```

The variable name `FILTER_DEFINITION` is a mandatory convention: the registration mechanism reads
it through `getattr(module, "FILTER_DEFINITION")`, and any other name raises `AttributeError` at
load time.

All fields of `FilterDefinition`:

| Field | When it is used | Description |
| --- | --- | --- |
| `filter_class` / `schema` | Registration and the validation of every configuration layer | The filter implementation and its configuration schema; required |
| `resolve_config(config, source_path)` | After the layers are merged, before static validation | Resolves inherited values, fallbacks and the like into one explicit behavior; external resources can also be read and pinned here. `source_path` is the path of the filter YAML, used to resolve paths relative to it |
| `bind_dataset(config, dataset)` | After `resolve_config`, before `validate_config` | Binds resources that depend on the dataset. `dataset` is the resolved dataset configuration, and the hook returns a new config. The `dataset.root_uri` override injected by `dfp collection process` is already in effect at this point |
| `validate_config(stage_name, config, signals)` | When the configuration is resolved | May rely only on the resolved configuration and the signal declarations |
| `validate_runtime(stage_name, config, layouts)` | After the dataset is opened, before the manifest is published | Validates the final signal layout and dataset-related facts |

Apart from `filter_class` and `schema`, the remaining hooks all have default implementations (they
do nothing); provide them as needed.

The resolved config output by `resolve_config` and `bind_dataset` is written to
`manifest.json`/`config.json` after redaction: values whose key name looks like a credential are
replaced with `<redacted>`, and so are credential assignments inside strings, Bearer tokens, and
the userinfo and query string of URLs. It is also what the rerun consistency comparison examines:
two calls are judged to be the same result as long as their resolved configs are identical field
by field (via `canonical_json`, insensitive to key order). Therefore do not put anything that
changes from run to run (timestamps, random numbers) into the config.

## 5. Register the built-in

Add the mapping in `dfp/filters/registry.py`:

```python
BUILTIN_FILTERS = {
    # ...
    "PositionEnvelopeFilter": "dfp.filters.position_envelope",
}
```

Registration is explicit; no arbitrary modules are scanned or executed. The mapping key must match
`filter_class.__name__` exactly.

## 6. Add the YAML

```yaml title="configs/filters/position_envelope.yaml"
type: PositionEnvelopeFilter
not_applicable_policy: keep
input: state
max_abs: 3.2
min_episode_len: 1
```

Then write the run YAML. `dataset`, `output_root`, `partition`, `executor` and `pipeline` are all
required top-level keys:

```yaml title="configs/runs/my_run.yaml"
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}
pipeline:
  - group: quality
    stages:
      position_envelope:
        type: PositionEnvelopeFilter
        config: ../filters/position_envelope.yaml
min_slice_frames: 1
```

| Key | Description |
| --- | --- |
| `dataset` | Path of the dataset YAML, relative to the directory of the run YAML. `input: state` in the filter YAML above refers to a signal name declared there |
| `output_root` | Required non-empty string. The directory that `dfp run` actually writes to is decided by `--output` or `--work` on the command line |
| `partition.num_shards` | Number of shards, must be ≥ 1; the `--output` direct-output mode requires 1 |
| `executor` | `kind` is `serial` or `pool`, `workers` ≥ 1. `--executor` and `--workers` on the command line can override them |
| `pipeline` | At least one group, and at least one stage in each group; `config` is resolved relative to the directory of the run YAML |
| `min_slice_frames` | Slices shorter than this value are not handed to the filter for evaluation and are recorded directly as `skipped_short_slice`. Default 1, must be ≥ 1 |

Group names are unique within one run and stage names are globally unique across groups; both must
match `[A-Za-z0-9_-]+`, because the dotlist locates a stage with `pipeline.<stage>.<parameter>`. The
supported forms for overriding parameters with a dotlist at run time are
`pipeline.<stage>.<parameter>` (filter layer) and `dataset.<field>` (dataset layer); all other keys
go to the run layer, for example `min_slice_frames=2`. Rewriting the order or the members of groups
through a dotlist is not supported; they are declared only in the YAML.

The `type` in the filter YAML must match the `type` of the pipeline stage declaration, and the
merged, resolved `type` is validated once more; a mismatch raises an error directly at
configuration resolution.

## 7. Tests and the output schema

The minimum test set should cover:

- Missing configuration fields, unknown signals and invalid values;
- A normal pass, some frames removed, and all frames removed;
- The NA policy for no valid dimensions and for short episodes;
- The behavior of NaN/Inf with `finite_mask`;
- The ordering and boundaries of the returned segments;
- Identical output from the serial executor and the process pool.

Changes to the algorithm of a filter do not require a behavior version. For `dfp run` and
`dfp aggregate`, the code implementation takes no part in the rerun consistency comparison (what is
compared is the resolved config, not the code itself); `dfp run-files` writes a digest of the
installed source code into the config and takes part in the comparison. If you change
`episodes.jsonl`, `events.jsonl` or the related serialization conventions, bump
`OUTPUT_SCHEMA_VERSION` in `dfp/io/results.py`.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest
python scripts/check_version_guard.py --base origin/main
```

If you add the new filter to the default golden pipeline, use `pytest --update-golden` to generate
the expected files explicitly, review the JSON diff before you commit, and bump the output schema
version as well.

## Completion checklist

- [ ] The configuration schema is complete and relies on no implicit type conversion
- [ ] Static and runtime validation fail before the manifest is published
- [ ] The `frame` or `episode` unit is chosen correctly
- [ ] Every NA branch has a stable `na_reason`
- [ ] metrics / events contain only JSON-serializable data
- [ ] `finite_mask` is used to tell locally filled values from real samples
- [ ] The resolved config contains only the parameters that actually affect the behavior
- [ ] Unit tests are in place
