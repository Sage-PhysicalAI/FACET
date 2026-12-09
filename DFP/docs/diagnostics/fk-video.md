[English](fk-video.md) | [简体中文](fk-video.zh.md)

# FK diagnostic videos

`dfp diagnose-fk` picks representative episodes from a completed result and renders diagnostic
videos (the `video_key` in the camera YAML specifies which recorded stream provides the view): each
frame overlays the axis triplets of the logged EE pose and the FK EE pose, together with the
wireframe of the whole arm computed by FK.

It is an out-of-band tool for use after a run: it takes no part in filtering and changes no
decisions. The decision criteria are read from the final result directory that `--result` points
to, but rendering also needs to be able to open the **original dataset storage** (to read the
meta, the data parquet files and the video files): by default it uses the `dataset.root_uri`
recorded in the snapshot, and when you move to another machine you redirect it with `--root-uri`
(see the next section). The output is written to a separate `--output` directory.

```bash
pip install -e '.[diagnostics]'
# also needed when the fk_consistency stage uses an MJCF model:
pip install -e '.[mjcf]'

dfp diagnose-fk \
  --result /path/to/outputs/<dataset> \
  --camera configs/cameras/<camera>.yaml \
  --output /path/to/fk-videos \
  --top-k 3
```

## Options

For the complete option table, see the [CLI reference](../reference/cli.md#diagnose-fk); only
the meaning of each option is given here:

| Option | Default | Meaning |
| --- | --- | --- |
| `--result` | Required | A fully written final result directory |
| `--camera` | Required | Camera configuration YAML (see below) |
| `--output` | Required | Output directory for the videos and the diagnostic manifest |
| `--stage` | `fk_consistency` | Name of the stage being diagnosed; it may point to any FK stage in the pipeline, and pointing it at a non-FK stage raises an error that names the actual filter type of that stage |
| `--top-k` | `3` | The number of episodes taken from each end in automatic selection |
| `--episodes` | None | Comma-separated episode indexes; fully overrides the automatic selection |
| `--root-uri` / `--model-path` | None | Redirection for another machine (see the next section) |
| `--axis-length` | `0.05` | Arm length of the coordinate axis triplet, in meters |
| `--crf` | `20` | libx264 CRF of the output mp4 |

The global `--debug` (`dfp --debug diagnose-fk ...`) prints a redacted traceback when an error is
raised; it is the most useful aid when you troubleshoot a failed diagnosis.

!!! warning
    The three numeric options are not validated for their values: `--top-k 0` renders 0 episodes,
    writes an empty manifest and exits with 0; a negative `--top-k` behaves close to "rendering
    everything", because the selection is cut with Python slicing semantics.

On success, `diagnostics written: <output directory>` is printed to stdout and the exit code is 0.
Any failure prints `error: <redacted message>` to stderr and exits with code 1. The command has no
`--force`.

`--result` must point to a fully written final result directory. The concrete requirements are:

- It contains a readable `manifest.json`; otherwise the error is
  `<directory>: not a complete dfp result directory`;
- Its `schema_version` equals the `OUTPUT_SCHEMA_VERSION` of the current dfp; otherwise the error
  is "this is not a result directory written by the current dfp version", and you need to rerun with
  the current version;
- `manifest.json` contains the resolved config snapshot (the `config` key): a manifest that another
  tool has overwritten is rejected here by name (`no resolved config snapshot`);
- The stage that `--stage` points to exists in the snapshot; otherwise the error is
  `no stage named '<stage>' in the result config snapshot`;
- The directory contains `episodes.jsonl` (both the episode selection and the HUD read it).

How the output relates to the result directory: an `--output` that falls inside
**this `--result`** is rejected outright, because the `manifest.json` of a result directory is also
its completion marker, and once it is overwritten there is no second copy of that resolved config
snapshot. The check covers only this one case: pointing `--output` at **another** result directory
is not intercepted, yet the diagnosis also writes its own `manifest.json` there, which destroys
the completion marker of that directory in the same way, so take care to avoid this yourself.

An existing `--output` directory is not emptied: this run rewrites the `manifest.json` in it so
that it lists only the episodes rendered this time; an `episode_NNNNNN.mp4` with the same name as
one of this run's episodes is overwritten, while the other mp4 files left by the previous run stay
in the directory but are no longer recorded in the manifest. To make the directory correspond to
the manifest exactly, use a new `--output` for each diagnosis.

## Diagnosing on a different machine

The filter parameters (thresholds, the `arms` definitions) are read from the `manifest.json` of
`--result`, so the videos cannot be inconsistent with the decisions they are meant to explain. But
two values in the snapshot are **local to the producing side**: `dataset.root_uri` and the
`model_path` of the FK stage. When you copy a result produced on k8s to a workstation for
diagnosis, these two absolute paths usually do not exist; in addition, a `root_uri` that carries a
query string is stored as `...?<redacted>` because of redaction.

Use these two options to point the locating information at what actually exists locally; they only
replace "where to look" and do not change the decision criteria:

```bash
dfp diagnose-fk \
  --result /path/to/copied-out/<dataset> \
  --camera configs/cameras/<camera>.yaml \
  --output /path/to/fk-videos \
  --root-uri /path/to/datasets/<dataset> \
  --model-path /path/to/models/<robot>_fk.xml
```

When they are not given, the values in the snapshot are used; when `root_uri` has been redacted and
`--root-uri` is not given, the command fails immediately instead of opening the storage at a path
that the operator never configured.

That the decision criteria stay unchanged is backed by two checks rather than by convention:

- The file that `--model-path` points to is hashed again byte by byte, and any mismatch with the
  `model_sha256` in the snapshot raises an error immediately. For URDF, `model_sha256` is the
  SHA-256 of the file itself; for MJCF, `model_sha256` is obtained by hashing, in turn, the main
  XML and every file reached through its recursive `<include>`, each as "path length, path,
  content length, content"; it is not the ordinary SHA-256 of a single XML file, and the two are
  not interchangeable. When the local checkout holds another version of the model, the tool does
  not silently use a model that never produced that decision to draw the axes and the HUD values.
  Note that the bytes of meshes and textures are not covered by the hash, so a changed mesh still
  cannot be detected. Two preconditions apply: the snapshot must record `model_sha256` (without
  it, `--model-path` is rejected outright, because there is nothing to verify against), and the
  file it points to must be in the format that matches the stage's `model_format` (passing a URDF
  off as an MJCF is rejected).
- The dataset that `--root-uri` points to first goes through signal validation: when a
  `source_key` used by the decision is missing, or a feature shape does not match, the error names
  the signal and the missing key instead of raising a bare KeyError.

## Episode selection

By default, the episodes are sorted by their `trans_l2_max` (the maximum over all slices and all
arms that have evidence), and `--top-k` episodes are taken from each end. This lets you compare in
one go "what a filtered episode looks like" and "what a clean one looks like". The final number of
videos is **at most** 2×`top_k`: when there are not enough episodes, the two ends overlap, and
when the same episode enters both worst and best it is rendered only once and recorded as `worst`;
ties in the score are resolved by `episode_index` in ascending order.

`--episodes 3,7,12` fully overrides the automatic selection. Empty items between commas are
ignored (`3,,7` equals `3,7`), but an error is raised immediately when the whole string yields no
index at all (for example, when it contains only commas) or contains a non-integer; an error is
also raised when a specified index does not exist in `episodes.jsonl`, rather than silently
rendering fewer videos.

## Reading the picture

| Element | Meaning |
| --- | --- |
| Solid thick triplet | Logged EE pose |
| Dashed thin triplet | EE pose computed by FK |
| Grey-white polyline | Wireframe of the arm computed by FK |
| HUD `kept` | The frame is inside the final `keep_segments` (one of the two, with `trimmed`) |
| HUD `trimmed` | The frame was trimmed by an upstream group and is not inside `keep_segments` |
| HUD `sampled` | The frame is one that `sample_indices` would select in some **evaluated** slice (`pass`/`filter`/`not_applicable`) |

The axes are colored X red, Y green and Z blue.

The HUD, line by line:

- The first line is always `frame {i}/{total}  kept|trimmed [sampled]` (`sampled` appears only
  when it applies);
- Then one line per arm: `{name} trans=<translation error> rot=<rotation error>`, where the
  translation is the L2 norm in meters (4 decimal places) and the rotation is in degrees (2 decimal
  places), computed with the same error calculation that the filter decision uses; when the arm is
  invalid in the current frame, this line becomes `{name} invalid` and no axes or wireframe are
  drawn for it;
- `verdict=<top-level status of the stage>`, shown as `unknown` when the stage does not exist in
  this episode;
- The last line is `reasons=<deduplicated and sorted filter_reasons>`; the whole line is omitted
  when it is empty.

The video is rendered frame by frame, and FK is recomputed for every frame, whereas the filter
decision uses only the frames sampled according to `frame_stride` and `max_samples`. The `sampled`
marker is there to show what sampling missed: when the error exceeds the threshold on an unsampled
frame, even `threshold_statistic: max` cannot detect it.

**`sampled` does not mean "took part in the pass/filter decision"**; three cases make the two
diverge:

- The slice raised an exception (`status: failed`) or was skipped for being too short
  (`status: skipped_short_slice`): these two kinds of slices were never actually evaluated, and
  `sampled_frame_indices` skips them entirely without marking any of their frames.
- At the single-frame level: when `fk_consistency` records a frame as `invalid_samples` and skips
  it (with `filter_on_invalid_samples: false` in the stage configuration, such frames do not take
  part in the filter decision), the frame is still marked `sampled`, because `episodes.jsonl` does
  not record per-frame validity and information at this granularity cannot be recovered from the
  artifacts; all that can be done here is to point it out: when you see `sampled`, it means
  "`sample_indices` would select this frame from this slice", not "this frame actually determined
  the decision".

## Rendering behavior

- **Frames are matched by decoded PTS**, not derived from the frame number: after a single seek,
  the whole segment is decoded in order, and a row counts as matched only when the difference
  between the row time and the decoded timestamp is within the `0.5 / fps` tolerance; rows that
  cannot be matched are counted in `unmatched_frames`. This does not rely on the assumption of
  "a constant frame rate, one row per frame".
- But **a wholesale timebase offset is a hard failure**: when the time of the last row goes beyond
  the `to_timestamp` of the video index by more than the one-frame tolerance, an error is raised
  directly (pointing at `from_timestamp` being applied twice or lost, or at the `timestamp` column
  not being episode-relative), instead of producing an empty video with a huge `unmatched_frames`.
- **Odd resolutions are padded**: libx264 + yuv420p requires even dimensions, so when the width
  or height is odd it is rounded up to an even number and black bars are added on the right or at
  the bottom (no scaling; the intrinsics still describe the pixels inside the padding), so each
  dimension of the output mp4 can be 1 px larger than the `width`/`height` declared by the camera.
- **Remote datasets occupy temporary disk space, and a single video must not exceed 2 GiB**: a
  video object in remote storage such as S3 is first read into memory as a whole, then written to
  the system temporary directory (deduplicated by file; one video file usually carries several
  episodes, so it is downloaded only once) and deleted when the run ends. The size limit of a
  single object is 2 GiB (`MAX_OBJECT_BYTES`): above it, the error
  `<object path>: size <byte count> exceeds max_object_bytes 2147483648` is raised directly, the
  corresponding episode cannot be diagnosed, and the only remedy is to split the video into
  smaller files first. A local dataset uses the video files on disk directly and is not subject to
  this limit. Before you diagnose long videos, make sure the temporary directory has enough space.

## Camera configuration

The camera configuration is a separate configuration type that lives under `configs/cameras/` and
takes **no part** in the rerun consistency comparison of `run`/`aggregate`. The following are all
the fields of the `configs/cameras/abc_yam_top_224.yaml` shipped with the repository (comments
omitted):

```yaml
video_key: observation.images.top
world_pos: [0.08600512, 0.0, 1.70432053]
world_quat: [0.68301290, 0.18301197, -0.18301197, -0.68301290]
width: 224
height: 224
fx: 150.6380
fy: 150.6380
cx: 112.0
cy: 111.5
arm_bases:
  left:
    pos: [0.2525, 0.31, 0.76]
    quat: [1.0, 0.0, 0.0, 0.0]
  right:
    pos: [0.2525, -0.31, 0.76]
    quat: [1.0, 0.0, 0.0, 0.0]
```

These fields are all the fields, and all of them are required. The camera configuration goes
through the same loading stack as the run/dataset/filter YAML (`CameraSchema` +
`load_yaml`/`validate_layer`), so it likewise forbids `${...}` interpolation, rejects unknown keys
(`ccy` raises `<config file path> has unknown keys: ['ccy']` directly instead of turning into
"cy missing") and rejects credential-shaped key names. Beyond the schema there is one more
value-level validation: `width`/`height` must be positive integers, `fx`/`fy` must be > 0, and
`cx`/`cy` must be finite; every quaternion must have unit norm (tolerance 1e-6; anything that
deviates more is rejected as a typo); the keys of `arm_bases` must **exactly match** the arm names
in the FK configuration, and one key more or less raises an error that lists the missing/extra
keys.

`world_pos` / `world_quat` are the pose of the camera in the world frame of the scene, using the
MuJoCo/OpenGL convention (the camera looks along its own -Z, and +Y points up). These two values
are usually obtained by composing the pose of the camera body in the robot scene model (for
example, a MuJoCo scene XML) along the parent chain; the values in `abc_yam_top_224.yaml` were
computed this way from the scene it corresponds to.

`arm_bases` are the poses of the **comparison frame** of each arm in the world frame. With
`logged_frame: base`, the comparison frame is `base_link`; with `logged_frame: world`, it is the
world frame of the model. The keys must exactly match the arm names in the FK configuration.

### How to derive the intrinsics

**The intrinsics cannot be derived from `fovy` alone**; they depend on how that recorded stream
was cropped and scaled. Let the nominal sensor height be `H0` and the vertical field of view
`fovy`; then `f0 = (H0/2) / tan(fovy/2)`, and the pixels on the sensor are square
(`fx0 = fy0 = f0`).

| Recording mode | `fx` | `fy` | `cx` | `cy` |
| --- | --- | --- | --- | --- |
| Full frame, no cropping | `f0` | `f0` | `W/2` | `H/2` |
| Anisotropic scaling to `W×H` | `f0 · W/W0` | `f0 · H/H0` | `W/2` | `H/2` |
| Center crop, then uniform scaling | `f0 · s` | `f0 · s` | `W/2` | `H/2` |
| Letterbox (aspect ratio kept, black bars added top and bottom) | `f0 · h/H0` | Same as `fx` | `W/2` | `(top + bottom)/2` |

In the letterbox row, `h` is the actual height of the picture content, and `top`/`bottom` are the
row numbers of the first and the last content row. The quickest way to measure it is to scan the
maximum pixel value of each row:

```python
import numpy as np
from PIL import Image

rows = np.asarray(Image.open("frame.png").convert("RGB")).max(axis=(1, 2))
content = np.where(rows > 12)[0]
print(content.min(), content.max())
```

`configs/cameras/abc_yam_top_224.yaml` was measured this way: the content occupies rows 28–194
(167 rows), so `fy = (167/2)/tan(58°/2) = 150.638` and `cy = 111.5`. Deriving it from the full
224 rows would shift every point by about 20 px.

### First-run checklist

| Symptom | Most likely cause |
| --- | --- |
| `decoded frame is AxB, camera declares CxD` is reported | The camera configuration is for the wrong stream |
| The first frame contains two identical scenes side by side | This is a side-by-side stereo pair: halve `width` and re-center `cx` |
| The wireframe has the right shape but is shifted as a whole | The camera `world_pos` or `arm_bases` does not match the scene of the task |
| The wireframe fits the real arm, but only the tip triplet drifts | `ee_rotation_offset` or `tcp_offset_fk` is misconfigured |
| The picture is mirrored vertically | The OpenGL→OpenCV Y flip is missing |
| Only the HUD is drawn; no axes or wireframe at all | The orientation of the camera `world_pos`/`world_quat` is reversed: points that fall behind the pinhole (depth ≤ 1e-6) are culled entirely instead of raising an error |

**The size check cannot catch a stereo pair**, so on the first run make sure to look at the first
frame with your own eyes.

The repository also ships `configs/cameras/abc_yam_top_1920x1200.yaml`, the 1920×1200 version for
the same stream, whose intrinsics are derived from "the full sensor picture without cropping"
(`f = (1200/2)/tan(58°/2) = 1082.4287`). If that stream is actually a side-by-side stereo pair,
handle it as in the second row of the table above.

## Calibration error is common-mode

The logged and the FK pose are projected through **the same camera model**, so a calibration error
shifts both triplets by the same amount;
**the relative deviation between the two is therefore independent of the calibration**, and that
is exactly the quantity to be diagnosed. The calibration only affects the absolute position of the
triplets relative to the real objects in the picture.

## Dependencies

`av` (decoding and encoding) and `pillow` (drawing) are optional dependencies, installed with
`pip install -e '.[diagnostics]'`. Both are loaded lazily, and the other `dfp` commands work as
usual when they are missing.

`run_fk_diagnostic` also constructs a real `FKConsistencyFilter` from the stage configuration and
recomputes the FK of every frame with its own model and context, so that the poses drawn in the
video can never be inconsistent with the filter decision. Therefore, whenever the stage has
`model_format: mjcf`, you also need `pip install -e '.[mjcf]'` to install MuJoCo;
`model_format: urdf` does not need it.

PyAV is the only workable decoder: OpenCV can open AV1 files and report the correct frame count,
but every frame read fails without raising an exception.

## manifest.json

Each run writes `<out_dir>/manifest.json`, which documents the diagnostic artifacts of this run
itself and has nothing to do with the rerun comparison of `run`/`aggregate`:

```json
{
  "schema_version": 1,
  "result_dir": "/path/to/outputs/<dataset>",
  "stage": "fk_consistency",
  "camera": {"path": "...", "sha256": "...", "video_key": "observation.images.top"},
  "selection": {"mode": "auto", "top_k": 3, "score": "max trans_l2_max over slices and arms"},
  "episodes": [
    {
      "episode_index": 12,
      "bucket": "worst",
      "score": 0.031,
      "verdict": "filter",
      "frames": 900,
      "unmatched_frames": 0,
      "row_time_source": "timestamp_column",
      "output": "episode_000012.mp4"
    }
  ],
  "skipped": [{"episode_index": 4, "reason": "no_fk_evidence"}]
}
```

| Field | Meaning |
| --- | --- |
| `schema_version` | The schema version **of the diagnostic manifest itself** (currently 1); it and the `schema_version` of the result directory `manifest.json` are two unrelated namespaces |
| `result_dir` | The `--result` directory this diagnosis read, which marks the run whose artifacts this batch of videos corresponds to |
| `stage` | Name of the FK stage being diagnosed |
| `camera` | Path of the camera configuration, content hash (`sha256`) and `video_key` |
| `selection.mode` | `auto` (`top_k` taken from each end of the score) or `explicit` (specified with `--episodes`) |
| `selection.top_k` / `selection.score` | The `--top-k` that was passed and a description of how the selection score is defined; note that both are written in `explicit` mode as well, in which case neither relates to the actual selection |
| `episodes[].bucket` | `worst` / `best` / `explicit` |
| `episodes[].score` | The `trans_l2_max` the selection is based on; `null` under `explicit` selection |
| `episodes[].verdict` | The top-level `status` of the stage in this episode; the string `"unknown"` when no stage record exists |
| `episodes[].frames` | The number of rows of the episode, that is, the number of query frames |
| `episodes[].unmatched_frames` | The number of rows that have a query time but cannot be matched to a frame in the video. **A non-zero value means the timebase is wrong**: most often the `frame_index_over_fps` fallback was hit, `from_timestamp`/`to_timestamp` were computed wrongly, or the video file itself is missing frames. The other kind of timebase problem, a wholesale offset beyond the one-frame tolerance, never gets here but raises an error directly (see "Rendering behavior") |
| `episodes[].row_time_source` | The source of the row times of this segment: `timestamp_column` (preferred, from the `timestamp` column of the parquet) or `frame_index_over_fps` (fallback, `frame_index / meta.fps`); the latter appears on datasets without a `timestamp` column |
| `episodes[].output` | The video file name relative to `out_dir`; when no frame was matched at all, a `.mp4` name that was never created is still written here |
| `skipped[]` | Episodes skipped in automatic selection because no score could be obtained; the reason is uniformly recorded as `no_fk_evidence`. This actually covers several situations: the stage has no slice record in this episode (stage missing, `upstream_failed`, `upstream_filtered`), the metrics contain no valid `arms`, every arm is `not_applicable`, or the arms that have evidence lack a finite `trans_l2_max`; they cannot be told apart from the reason string |
