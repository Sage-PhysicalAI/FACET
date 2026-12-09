[English](tutorial.md) | [简体中文](tutorial.zh.md)

# End-to-end example

This page walks through one complete workflow: install the environment, prepare the data, check the input,
compute the quantiles and pin the digest, run the filters, and validate the artifacts. The first half needs
only a public sample dataset; the quantile statistics, extreme value, video filters and FK need your own
dataset. Those steps give YAML with placeholders; replace the fields marked "Required" with your actual
values.

First, a few terms. A dataset consists of **episodes**. DFP runs a set of **filters** on each episode; the
filters run **group** by group, each filter in a group is called a **stage**, and the span of frames a stage
actually processes is called a **slice**. The result of filtering is `keep_segments` for each episode, that
is, the half-open frame intervals `[start, end)` that are kept. For the meaning of the fields in all
artifacts, see [Understanding the outputs](outputs.md).

## 1. Environment and installation

Use Linux or macOS with Python 3.10 or later. Create a dedicated virtual environment for DFP; Python 3.12 is
used below as an example. Do not copy over a virtual environment built elsewhere, and do not install the
project dependencies into the system Python or the Conda base environment.

DFP is a command-line batch tool; no service needs to be started to run it. From the repository root, run:

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[download,mjcf,diagnostics]'
python -m pip check
dfp --help
```

The role of each of the three optional dependency groups:

| Dependency group | Contents | When it is needed |
| --- | --- | --- |
| `download` | `huggingface_hub` | Downloading the sample dataset in step 2 |
| `mjcf` | MuJoCo | When the FK consistency filter uses an MJCF robot model |
| `diagnostics` | PyAV (video decoding and encoding) and Pillow (drawing) | The video quality, instruction consistency and video-state consistency filters, and `dfp diagnose-fk` |

The purely numerical filters also run with only the core dependencies installed. The video-related
dependencies are loaded lazily, so the other commands work as usual when they are not installed. The
video-state consistency filter additionally needs the `video-state` dependency group (SAM3 segmentation
model inference); see [Video-State Consistency](filters/video-state-consistency.md). The official PyAV
wheel usually bundles the required FFmpeg libraries; when your platform can only install it from source,
first prepare the FFmpeg development libraries as required by the PyAV build.

Development, testing and previewing the documentation need additional optional tools:

```bash
python -m pip install -e '.[dev,docs,mjcf,diagnostics]'
python -m pytest
python -m mkdocs build --strict
# Preview the documentation site locally
python -m mkdocs serve --dev-addr 127.0.0.1:8000
```

## 2. Prepare the sample dataset

You can skip this step if you already have a LeRobot V3 dataset. If not, the repository ships a script that
downloads a small official dataset:

```bash
python scripts/download_sample_dataset.py   # downloads to datasets/ in the current directory by default
```

The script tries several official datasets in a fixed order (`lerobot/svla_so101_pickplace`,
`lerobot/record-test-so101`, `lerobot/pusht`) and downloads only the first one that has `meta/info.json`
with `codebase_version` v3, writing it to `datasets/<dataset name>/` (use `--dest` for another directory). It downloads only `meta/*` and
`data/*`, not the videos, so the sample can only be used to run the purely numerical filters. When `--dest`
is omitted, the environment variable `DFP_DATA_ROOT` is used; when that is not set, the default is
`datasets/` in the current directory, which matches `root_uri` in the example configuration, so nothing
needs editing when commands run from the repository root. The download needs access to the Hugging Face Hub; when none of the candidates is
available, the script exits with exit code 1.

Use the following command to confirm which dataset was actually downloaded:

```bash
cat datasets/dfp_sample_manifest.json
```

The remaining steps on this page use `svla_so101_pickplace` as the example. Its `state` and `action` are both
six-dimensional joint-space signals: five joints plus one gripper, with no pose components. If the manifest
shows that one of the last two candidates was downloaded, their data layout may not match this
configuration; in that case, go straight to step 6 and write a configuration for your own dataset.

`root_uri` in `configs/datasets/svla_so101_pickplace.yaml` already points at the download directory:

```yaml
root_uri: datasets/svla_so101_pickplace
```

Change it only when the data lives elsewhere.

## 3. Credentials file (needed only for object storage datasets)

Local datasets (including the sample from the previous step) need no credentials, so you can go straight to
step 4.

When reading a dataset on S3 or a compatible object storage service, DFP reads the access key, secret and
endpoint only from an INI-format **S3 credentials file**. Its default path is `~/.petreloss.conf`; the
environment variable `PETRELOSS_CONF` can point to a different file. Do not write credentials into YAML,
source code or commit history.

```ini title="S3 credentials file"
[mys3]
access_key = YOUR_S3_ACCESS_KEY
secret_key = YOUR_S3_SECRET_KEY
host_base = https://s3-endpoint.example.com
verify_ssl = true

[vlm]
deep_infer_api_key = YOUR_VLM_API_KEY
deep_infer_host = https://your-vlm-endpoint.example.com
```

- `mys3` in square brackets is a section. When the dataset's `root_uri` is written as
  `mys3:s3://your-bucket/prefix`, the `mys3:` prefix means that the `[mys3]` block of the file is used; when
  the prefix is omitted (written as `s3://your-bucket/prefix`), the `DEFAULT` section of the file is used.
  Name the section as you like, as long as it matches the prefix of `root_uri`.
- `host_base` (or `endpoint`) is the service address of the object storage. When no scheme is written, the
  connection is made over `https://`; write `http://...` only when the service itself offers only HTTP.
  `verify_ssl` controls HTTPS certificate verification and defaults to `true`.
- Do not quote values in the INI file.
- `[vlm]` is needed only when the instruction consistency filter (`InstructionConsistencyFilter`, step 6) is
  enabled. It sends the first frame and the task text of each episode to a remote VLM (vision-language
  model) service. `deep_infer_host` must be an `https://` address; do not add a `Bearer` prefix to the API
  key, DFP adds it itself when sending the request.
- Reading a dataset needs only read and list permission on the target prefix.

```bash
# Use a credentials file other than the default path
export PETRELOSS_CONF=/path/to/dfp-credentials.conf
chmod 600 /path/to/dfp-credentials.conf
```

## 4. Understand the configuration

The DFP configuration has three layers: `configs/filters/` holds the algorithm defaults of the filters,
`configs/datasets/` describes where the data is and what each signal column means, and `configs/runs/`
describes which stages a run uses and how it is sharded. For how the three layers are merged, see
[Configure a dataset](configuration.md).

The sample needs only two ready-made files, neither of which has to be modified:

| File | Contents |
| --- | --- |
| `configs/datasets/svla_so101_pickplace.yaml` | The data root directory, the mapping of the two signals `state` and `action`, and the override parameters specific to each stage |
| `configs/runs/20260721_so101.yaml` | Three stages in the same group (`default`): `motionless`, `sudden_change`, `trend_alignment` |

Before you write a configuration for your own dataset, first understand three conventions that run through
the whole process.

**Statistics and filtering share one dataset YAML.** The thresholds of the extreme value filter come from
the quantile statistics over the whole dataset, and statistics and filtering read the same signal mapping
and conversion rules. After you change the mapping, you must recompute the statistics; otherwise the filter
raises an error during configuration resolution.

**Put the checking stages in the same group.** Each stage in the same group independently evaluates the same
input slices, and the frame-level keep regions of the stages are intersected only at the end of the group,
so the trimming done by one stage does not change the evidence another stage sees. Only when you really
need to "trim first, then check" should you put the trimming stage in an earlier group of its own. The order
of the groups is part of the behavior; for details, see [How filters combine](filters/index.md).

**`report_only` only affects whether frames are removed; a failure is still a failure.** `report_only: true`
on the video quality and instruction consistency filters means that only events are written and that no
frames are removed because of a quality decision. Network errors and execution failures are treated neither
as a quality verdict nor as a pass: the corresponding slice is recorded as `failed`, the episode is recorded
as `failed`, and the other episodes continue to be processed.

There is no universal value for the thresholds; adjust them together with spot checks of the events in the
artifacts.

## 5. Check the real input first

Before you run any filter, confirm that the data DFP sees matches what you expect. `dfp inspect` resolves
the configuration, opens the dataset, and prints the episode count, the FPS, the final dimension names and
roles of each signal, and the complete configuration of each stage:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp inspect --config configs/runs/20260721_so101.yaml --episode 0
```

The second command additionally reads episode 0 and prints the shape and valid dimensions of each signal.

The output of `inspect` answers the two questions that most often go wrong. First, parameters such as `dims`
use the **final dimension indices** after preprocessing, not the original column indices. Second, roles are
inferred from the dimension names by default, and the inferred result is listed as well. When the
configuration is wrong, for example when a signal refers to a column that does not exist in the dataset,
`inspect` raises an error directly and exits with exit code 1.

To look at the dataset's own declaration directly, read `meta/info.json` with a few lines of Python. This
step calls no model and downloads no video:

```bash
python - <<'PY'
from pathlib import Path
from dfp.config.source import load_yaml
from dfp.storage import open_storage

cfg = load_yaml(Path('configs/datasets/svla_so101_pickplace.yaml'))
info = open_storage(cfg['root_uri']).get_json('meta/info.json')
for key in ('codebase_version', 'total_episodes', 'total_frames', 'fps'):
    print(key, info.get(key))
for key, spec in info['features'].items():
    if key in ('observation.state', 'action') or key.startswith('observation.images.'):
        print(key, spec.get('shape'), spec.get('dtype'))
PY
```

The major version of `codebase_version` must be 3. The video directory may be absent; the purely numerical
filters do not read video.

## 6. Prepare a configuration for your own dataset

The sample has only six-dimensional joint signals and no video files, so it cannot run the extreme value,
video or FK stages. These stages need you to prepare a configuration for your own dataset. The example
below is a single-arm dataset with a top camera: indices 0–6 of `observation.state` are 6 joint
positions and the gripper position (indices start at 0), indices 7–9 are the XYZ of the end-effector (EE)
position, and indices 10–12 are the roll, pitch and yaw of the EE; `action` uses the same layout. Fields carrying a
"Required" comment must be changed to match your actual situation.

### Dataset YAML

```yaml title="configs/datasets/my_dataset.yaml"
name: my_dataset                                    # Required: also the name used under the result directory OUT/
root_uri: /path/to/datasets/my_dataset              # Required: a local directory, or mys3:s3://your-bucket/prefix
duplicate_episode_policy: error
review_video_key: observation.images.top            # Review camera; must be a video feature declared in meta/info.json

signals:
  joint_position:
    source_key: observation.state                   # Required: the feature name in meta/info.json
    include_dims: [0, 1, 2, 3, 4, 5]                # Required: the original dimension indices this signal contains
    dim_names: [joint1, joint2, joint3, joint4, joint5, joint6]
    roles: [joint, joint, joint, joint, joint, joint]
  gripper_position:
    source_key: observation.state
    include_dims: [6]
    dim_names: [gripper]
    roles: [gripper]
  ee_position:
    source_key: observation.state
    include_dims: [7, 8, 9]
    dim_names: [ee.x, ee.y, ee.z]
    roles: [ee_pos, ee_pos, ee_pos]
  ee_pose:                                         # Used only by the FK consistency filter
    source_key: observation.state
    include_dims: [7, 8, 9, 10, 11, 12]
    dim_names: [ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw]
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        output_name: ee.orientation
  action_joint_position:
    source_key: action
    include_dims: [0, 1, 2, 3, 4, 5]
    dim_names: [joint1, joint2, joint3, joint4, joint5, joint6]
    roles: [joint, joint, joint, joint, joint, joint]
  action_gripper_position:
    source_key: action
    include_dims: [6]
    dim_names: [gripper]
    roles: [gripper]
  action_ee_position:
    source_key: action
    include_dims: [7, 8, 9]
    dim_names: [ee.x, ee.y, ee.z]
    roles: [ee_pos, ee_pos, ee_pos]
```

- A **signal** is the name the dataset YAML gives to a set of original dimensions. Filter parameters and the
  statistics configuration both refer to the data by this name. `include_dims` can pick non-contiguous
  dimensions out of the same feature, and several signals can come from the same feature.
- `roles` explicitly declares the role of each dimension, for example `joint`, `gripper` or `ee_pos`. When it
  is omitted, DFP infers the roles from the dimension names: names containing `gripper` are grippers, names
  containing `joint` or `.pos` are joints, and names ending in `.x`, `.y` or `.z` are EE positions. Grippers
  take no part in the quantile statistics, so the roles must be correct. For dimension selection and
  orientation normalization, see [Signal preprocessing](signals.md).
- `review_video_key` specifies the review camera; the `video_key` of events and the `video_segments` of
  episodes are both located in this camera's video. When it is omitted, the camera is selected
  automatically only when the run configuration has exactly one video view, or the dataset declares only one
  video view; when it is ambiguous, the video location is left empty and the reason is written to the
  episode's `video_error`.
- The `orientation` group in `ee_pose` normalizes the three orientation dimensions into a continuous
  rotation vector for the FK consistency filter. `dims` holds the relative indices within this signal.

### Run YAML

```yaml title="configs/runs/my_dataset.yaml"
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs                   # Required; the directory that dfp run actually writes to is decided by --output or --work
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}

pipeline:
  - group: quality
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
        overrides:
          inputs:
            score: [joint_position, gripper_position]
            diagnostic: [ee_position, action_joint_position, action_gripper_position, action_ee_position]
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
        overrides:
          inputs: [joint_position, gripper_position, ee_position, action_joint_position, action_gripper_position, action_ee_position]
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
        overrides:
          comparisons:
            - name: joint
              state_signal: joint_position
              action_signal: action_joint_position
              dims: [0, 1, 2, 3, 4, 5]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: [0, 1, 2, 3, 4, 5]
              optional_dims: []
              skip_dims: []
              gripper_dims: []
            - name: gripper
              state_signal: gripper_position
              action_signal: action_gripper_position
              dims: [0]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: []
              optional_dims: [0]
              skip_dims: []
              gripper_dims: [0]
            - name: ee
              state_signal: ee_position
              action_signal: action_ee_position
              dims: [0, 1, 2]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: [0, 1, 2]
              optional_dims: []
              skip_dims: []
              gripper_dims: []
      extreme_value:
        type: ExtremeValueFilter
        config: ../filters/extreme_value.yaml
        overrides:
          statistics_uri: /path/to/statistics/q1_q99.json   # The artifact of step 7
          statistics_sha256: ''                             # Left empty on purpose; passed through a dotlist at run time
      video_quality:
        type: VideoQualityFilter
        config: ../filters/video_quality.yaml
        overrides:
          video_keys: [observation.images.top]
          cache_dir: /path/to/cache/media
          motion_signals: [joint_position, gripper_position, action_joint_position, action_gripper_position]
      instruction_consistency:
        type: InstructionConsistencyFilter
        config: ../filters/instruction_consistency.yaml
        overrides:
          video_keys: [observation.images.top]
          cache_dir: /path/to/cache/media
min_slice_frames: 1
```

What each stage checks:

| Stage | Filter | What it checks |
| --- | --- | --- |
| `motionless` | `MotionlessTrimFilter` | Trims the static waiting at the head and tail of an episode, then the long static spans inside it |
| `sudden_change` | `SuddenChangeFilter` | Removes frames where a sudden change occurs: the residual exceeds its limit and the acceleration difference or the jerk difference exceeds its limit |
| `trend_alignment` | `TrendAlignmentFilter` | Checks comparison by comparison whether the action is aligned with the state and whether the action leads the state |
| `extreme_value` | `ExtremeValueFilter` | Removes frames outside the q1/q99 range allowed over the whole dataset |
| `video_quality` | `VideoQualityFilter` | Black frames, missing or undecodable intervals, and static candidates at the boundaries; `report_only: true` |
| `instruction_consistency` | `InstructionConsistencyFilter` | Whether the first-frame scene contradicts the task text; `report_only: true` |

Note four points when writing this YAML:

- The `dims` in `comparisons` are the final dimension indices within the signal. Within each comparison,
  `mandatory_dims`, `optional_dims` and `skip_dims` must not overlap, and together they must equal `dims`
  exactly.
- When the `statistics_sha256` of `extreme_value` is left empty, `inspect` and `run` raise the error
  `statistics_uri and pinned statistics_sha256 are required` during configuration resolution. This is
  intentional: it prevents a reference to a statistics artifact that has not been confirmed.
- When `instruction_consistency` is declared in the pipeline, `inspect` and `run` already need the `[vlm]`
  section of the credentials file when they resolve the configuration. For all the parameters of each
  filter, see the corresponding filter page, reachable from [How filters combine](filters/index.md).
- Video quality and instruction consistency download and decode video. The media object cache has a default
  limit of 20 GiB (`cache_max_bytes`); the video feature cache and the VLM response cache take additional
  space.

FK consistency (`FKConsistencyFilter`) compares the EE pose recorded in the data with the pose obtained by
forward kinematics from the joint positions. It needs the model of the target robot (URDF or MJCF) and a
joint/EE mapping. Copy `configs/filters/fk_consistency.example.yaml`, fill it in for your robot, and append
it as the last group:

```yaml
pipeline:
  # ... the existing groups
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.yaml
```

For the meaning of the parameters, see [FK Consistency](filters/fk-consistency.md); for the diagnostic
videos, see [FK diagnostic videos](diagnostics/fk-video.md).

## 7. Compute the quantiles over the full dataset and pin the digest

The extreme value filter compares each dimension against the q1/q99 range of the whole dataset. The
quantiles are the values at the 1% and 99% positions once the values of all frames are sorted. The
statistics must cover **all** the data you intend to filter and must be finished before filtering; once
they are computed, pin the digest of the file into the configuration.

Statistics, filtering and output each use a separate directory. This page uses absolute paths throughout: a
relative path in a YAML file is resolved against the directory that holds that YAML file, and absolute
paths avoid the ambiguity that comes with the working directory.

```yaml title="configs/statistics/my_dataset.yaml"
dataset_name: my_dataset                         # Required: recorded in the artifact and part of the fingerprint
dataset: ../datasets/my_dataset.yaml             # Required: the same dataset YAML used for filtering
worklist: null                                   # Change to a worklist path when the data is spread over several root directories
output_uri: /path/to/statistics/q1_q99.json      # Required: a local artifact path, or mys3:s3://your-bucket/prefix/q1_q99.json
grouping:
  mode: single
expected_rows: 2000000                           # Expected total frame count; decides the candidate capacity of each column. Fill it in for the size of your data
tail_fraction: 0.02
batch_size: 65536
cache_dir: /path/to/cache/statistics
cache_max_bytes: 21474836480
columns:                                         # Required: the signals that take part in the statistics and their dimension indices
  joint_position: [0, 1, 2, 3, 4, 5]
  ee_position: [0, 1, 2]
  action_joint_position: [0, 1, 2, 3, 4, 5]
  action_ee_position: [0, 1, 2]
```

The indices in `columns` are dimension indices within the signal, not original column numbers. Grippers take
no part in the statistics: the statistics job rejects dimensions whose role is `gripper`.

```bash
set -o pipefail
mkdir -p /path/to/statistics
dfp compute-quantiles --config configs/statistics/my_dataset.yaml \
  2>&1 | tee /path/to/statistics/statistics.log
```

`set -o pipefail` ensures that `tee` does not mask a failure of `dfp`. The statistics job scans all episodes
in the input range; it calls no VLM and reads no video. After each root directory is scanned, stdout prints
one line, `Quantile computation scanned <frame count> group frames: <root_uri>`; on success the last two
lines are `statistics_sha256: <64 hexadecimal digits>` and `quantiles complete: <output_uri>`. When you run
it again with unchanged input and parameters, the job does not rescan: it only verifies the existing file
and then prints its `statistics_sha256` directly. When the input or the parameters changed but `output_uri`
did not, it raises the error `statistics output differs; use a new output_uri`.

`expected_rows` is only an estimate of the candidate capacity, not an upper limit on the scan. The number of
actual valid values determines the quantiles; when the data is far larger than the estimate, the job fails
explicitly with the message `tail capacity insufficient for actual count`. Increase the value and compute
again.

The digest is simply the SHA-256 of all the bytes of the file and can be read from the file again at any
time:

```bash
DFP_STATS_SHA=$(python - <<'PY'
import hashlib
from pathlib import Path
p = Path('/path/to/statistics/q1_q99.json')
print(hashlib.sha256(p.read_bytes()).hexdigest())
PY
)
echo "$DFP_STATS_SHA"
```

When you distribute the execution over several machines, pin this verified file and its digest. Do not let
each worker recompute the statistics or the digest on its own to bypass verification. For the format of the
statistics artifact, the reuse rules and grouping across multiple devices, see
[Global quantile statistics](statistics/quantile-statistics.md).

## 8. Run the filters

First pin the digest and check the resolved result. `inspect` reads the statistics artifact and verifies the
digest during configuration resolution; when the statistics and the signal definitions in the dataset YAML
do not match, the error shows up at this step:

```bash
dfp inspect --config configs/runs/my_dataset.yaml \
  "pipeline.extreme_value.statistics_sha256=$DFP_STATS_SHA"
```

Then run:

```bash
dfp run --config configs/runs/my_dataset.yaml \
  --output /path/to/outputs \
  --progress log --progress-interval 30 \
  "pipeline.extreme_value.statistics_sha256=$DFP_STATS_SHA" \
  2>&1 | tee /path/to/run.log
```

- This is a synchronous batch process that runs until it finishes. Put long jobs in a `tmux` or `screen`
  session.
- `pipeline.<stage>.<parameter>` is the form used to override a parameter on the command line, also called a
  dotlist. It takes effect after all the YAML layers.
- When the pipeline contains video stages, the first run needs to download and decode the video. Several
  episodes can share one video file, so you cannot estimate the download volume from the episode count.
- For multiple processes on one machine, add `--executor pool --workers N`. To split the dataset into
  several shards and run them in parallel on multiple machines, use `--work` with `dfp aggregate` instead;
  see [Running, sharding and aggregation](running.md). For multi-GPU queue execution, see
  [File queue and resume](file-queue.md).

On success, stdout prints:

```text
run complete: /path/to/outputs/my_dataset
```

The result directory `/path/to/outputs/my_dataset/` takes its name from the `name` in the dataset YAML and
contains four files: `episodes.jsonl`, `events.jsonl`, `summary.json` and `manifest.json`.

Running the same command again is idempotent: when the target directory already holds complete artifacts and
the configuration, the dataset counts and the schema version all match, DFP prints
`results already up to date, skipping: <directory>`, then prints `run complete:` as usual, and the exit code
is 0. To force a recomputation, add `--force`, which overwrites the target directory. After the
configuration changes (including the statistics digest or the thresholds), the same directory is judged
inconsistent and an error is raised: switch to a new `--output` directory, or add `--force` after you have
confirmed. When only the code changed and the configuration did not, running the command again still skips;
to make the new code take effect you likewise need `--force` or a new directory. For the complete rules, see
[Understanding the outputs](outputs.md).

The sample dataset has no extreme value stage and needs no dotlist; the two commands are:

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs
```

The artifacts are in `/path/to/outputs/svla_so101_pickplace/`.

## 9. Validate the artifacts

The presence of `manifest.json` only shows that the run finished successfully; it does not mean that there
are no `failed` episodes. The script below checks that the stages are all present and that nothing failed to
execute, and lists the distribution of events:

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

root = Path('/path/to/outputs/my_dataset')      # For the sample, change to /path/to/outputs/svla_so101_pickplace
episodes = [json.loads(s) for s in (root / 'episodes.jsonl').read_text().splitlines()]
events = [json.loads(s) for s in (root / 'events.jsonl').read_text().splitlines()]
manifest = json.loads((root / 'manifest.json').read_text())

# 1. Completeness: schema version, episode count and indices
assert manifest['schema_version'] == 9 and manifest['partition']['complete']
assert len(episodes) == manifest['dataset']['episodes']
assert len({e['episode_index'] for e in episodes}) == len(episodes)

# 2. Every episode has a record for all declared stages
declared = {name for group in manifest['config']['groups'] for name in group['stages']}
assert all(set(e['stages']) == declared for e in episodes)
print('episodes:', len(episodes), dict(Counter(e['status'] for e in episodes)))
for stage in sorted(declared):
    print(stage, dict(Counter(e['stages'][stage]['status'] for e in episodes)))
print('events:', len(events), dict(Counter(e['stage'] for e in events)))

# 3. failed is an execution failure, not a quality verdict; the count must be 0
failed = [e['episode_index'] for e in episodes if e['status'] == 'failed']
assert not failed, ('failed episodes', failed[:10])

# 4. Video location: the address is in video_segments[].uri in episodes.jsonl; events carry only video_key and the time range
with_video = [e for e in episodes if e.get('video_segments')]
print('episodes with video:', len(with_video), '/', len(episodes))
print('video_error:', dict(Counter(e.get('video_error') for e in episodes)))
if with_video:
    print('video uri example:', with_video[0]['video_segments'][0]['uri'])
if manifest['config']['dataset'].get('review_video_key'):
    segments = [s for e in episodes for s in e.get('video_segments', [])]
    assert all(s.get('uri') for s in segments), 'segment without uri'
    missing = [e['episode_index'] for e in episodes if not e.get('video_segments')]
    assert not missing, ('episodes without video_segments', missing[:10])
    # A failed lookup does not change the filtering decision, but error_reason states that video location is unavailable
    unlocated = [e for e in events if e.get('video_time_range') is None]
    assert all('视频定位不可用' in (e.get('error_reason') or '') for e in unlocated), unlocated[:3]
print('OK')
PY
```

`kept` does not mean that nothing was trimmed or flagged: as long as a keep region remains, the episode
status is `kept`, and the trimmed head and tail and the anomaly checkpoints are all recorded in
`events.jsonl`; `filtered` means that all frames were filtered out. Human review events are not the same as
the final discard result either.

When human review is needed, hand `episodes.jsonl` and `events.jsonl` from the same run to your review tool
together (a script, a notebook or a review interface). The former provides the complete episodes, the keep
regions and the source video segments; the latter provides the anomaly checkpoints, the actual thresholds
and the times in the original video; the two are linked by `episode_index`. Data frame ranges are all in the
coordinate system of the original episode; the time range of an episode video segment is closed on the left
and open on the right, and the time range of an event includes its first and last frames. Do not take the
position of the last anomaly as the end of the episode, and do not assume that the video frame rate equals
the data sampling rate. The current reader accepts only a scalar video index (one video file per episode)
and does not infer relationships across files. For the complete contract, see
[Understanding the outputs](outputs.md).

## 10. Common failures

- **S3 connection failure or 502**: check `host_base` in the credentials file, the path of the credentials
  file (`PETRELOSS_CONF`), the endpoint, and the proxy settings of the runtime environment (such as
  `NO_PROXY`). The error message indicates that the credentials file or the section cannot be found. Do not
  print the access key or secret to the log.
- **The VLM returns 401/403, times out or gives an invalid response**: check the `[vlm]` section of the
  credentials file, the model permissions and the network. `failed` is not a quality verdict; after fixing
  the problem, rerun with a new output directory. Responses that already succeeded are cached and can be
  reused.
- **statistics SHA/spec mismatch**: confirm that the statistics configuration and the run configuration
  reference the same dataset YAML. Recompute the statistics and pin the new digest; do not remove the digest
  verification.
- **`statistics_uri and pinned statistics_sha256 are required`**: the digest of the extreme value stage is
  empty. Compute the statistics as in step 7, then pass the digest through a dotlist.
- **`tail capacity insufficient for actual count`**: the data is far larger than `expected_rows`. Increase
  it and compute the statistics again.
- **MuJoCo/PyAV is missing**: install `.[mjcf,diagnostics]` in the project's virtual environment; do not
  change the system environment.
- **pip reports `from versions: none`**: first check the HTTP status of the package index and the
  compatibility of the Python version. A 403 means access was denied, not that the package does not exist.
  Do not solve network problems by turning off TLS verification.
- **Video is unavailable**: first look at the episode's `video_error`, `review_video_key` and the time
  boundaries of the video index. Purely numerical filtering is not affected.
- **The download script reports `no v3 candidate dataset available`**: Hugging Face Hub cannot be reached,
  or none of the candidate datasets is v3. Check the network and retry, or write a configuration for your
  own dataset as in step 6.
