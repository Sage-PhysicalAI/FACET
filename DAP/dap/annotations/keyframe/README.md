[English](README.md) | [简体中文](README.zh.md)

# Keyframe · subtask segmentation

Native Flora splits the episode video into subtask intervals and generates text captions: TempSeg does the temporal segmentation, and the Captioner generates one caption per segment.

## Processing steps

TempSeg samples source frames on a fixed 4 Hz model clock and outputs non-overlapping event intervals; adjacent events are selected and merged until the whole episode is covered. The Captioner samples the preceding, following and target frames for each event and generates a caption. Finally, the video frame intervals are converted to numeric frames and published as Parquet.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-keyframe
pyenv activate dap-keyframe
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r dap/annotations/keyframe/requirements-flora.txt
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.keyframe.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks.

### Obtaining the full runtime sources and models

The runtime sources and the TempSeg weights use different pinned revisions; downloading only the weights does not give you the `batch_utils` runtime code. Run the script below in the Keyframe environment, replacing the paths with the actual asset directories. Downloading the models requires the corresponding access authorization; if the fixed assets already exist, they do not need to be downloaded again. Keep their licenses and third-party notices.

```python
from pathlib import Path
from huggingface_hub import snapshot_download

runtime = Path('/path/to/assets/flora/runtime')
models = Path('/path/to/assets/flora/models')
snapshot_download(
    'nvidia/Flora-TempSeg',
    revision='78a0e4ac75d33509f077fdf985ebb51153920e7c',
    local_dir=runtime,
    allow_patterns=['batch_utils/**', 'infer.py', 'README.md', 'LICENSE*', 'third_party/**'],
    max_workers=4,
)
for name, repository, revision in (
    ('tempseg', 'nvidia/Flora-TempSeg', '114a1076f70eb53f4a58ac045505db3087e79347'),
    ('tempseg_base', 'Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
    ('captioner', 'nvidia/Flora-Captioner', 'fef0bbfe11829ca7f3539d58da7a6a2c2f109dc6'),
):
    snapshot_download(
        repository, revision=revision, local_dir=models / name,
        allow_patterns=['*.safetensors', '*.json', '*.jinja', 'SOURCE_MANIFEST.sha256',
                        'README.md', 'LICENSE*'],
        max_workers=4,
    )
```

Set `FLORA_RUNTIME_ROOT` and `FLORA_MODEL_CACHE` in the environment YAML. The runtime `identity` should include the source manifest identity, the model revisions and the dependency versions. The environment preflight verifies the runtime source manifest, not only whether the directory exists.

Each worker needs at least 2 GPUs: the first runs TempSeg, and the others run the Captioner.

## Inputs and scheduling

LeRobot v3 RGB videos and `meta/tasks.parquet` (which provides the task text when present). Scheduling is by **episode × primary viewpoint**; when `camera_keys` lists the three viewpoints (primary viewpoint, left wrist and right wrist), the three viewpoints are the joint input of the same task.

The model input is always physical video frames. For datasets whose numeric rows do not map one-to-one to video frames, declare `source.time_policy` in the dataset YAML; when it is not declared, a frame-by-frame correspondence is required.

## Output contract

```text
<root>/keyframe/<dataset_key>/meta/subtasks_flora/chunk-000/file-000.parquet
<root>/keyframe/<dataset_key>/review/<primary_camera>/episode_NNNNNN/flora/*.json
```

The Parquet schema is `keyframe_subtasks_flora`. **Each dataset is assembled into one file**, regardless of the chunk numbers of the source data.

| Column | Arrow type | Content |
| --- | --- | --- |
| episode_index | int64 | Source episode ID |
| label | string | Subtask caption |
| start_frame | int64 | Numeric start frame, inclusive |
| subtask_index | int64 | Numbered from 0 within the episode |
| end_frame | int64 | Numeric end frame, exclusive |

Within the same dataset, `(episode_index, subtask_index)` identifies a row; multiple rows for one episode are a normal segmentation, and the assembler rejects duplicate episodes.

`start_frame` and `end_frame` are the `frame_index` of numeric rows. When `source.time_policy` is declared, each numeric row is matched to a video frame within a tolerance, and the subtask that frame belongs to is then looked up; all numeric rows that share one image are kept, and unmatched rows form holes. A hole is not an error; `numeric-mapping.json` (in the review directory) records the matching result row by row, and `require_complete_coverage: true` turns holes into failures.

With `frame_count_source: container`, the length read by the model follows the video container, and one frame fewer than planned is allowed; `tail_label_policy: extend_last` further extends the label of the last subtask to this final row when this missing frame is confirmed by both the container and the sidecar and all the numeric rows before it matched exactly. The inferred frame is marked as `inferred_tail_label` in `numeric-mapping.json`.

When the actual auxiliary-viewpoint segment is shorter, the part beyond it shows `VIEW UNAVAILABLE`; `camera-alignment.json` records the segment range and the number of missing frames.

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model, the parameters or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/keyframe tests/dap/test_keyframe_subtasks.py tests/dap/test_keyframe_primary_camera.py tests/dap/test_episode_concurrency.py
```

See the [node YAML](../../../configs/nodes/keyframe.yaml) for parameters; for implementation details, see [segmentation](flora.py), [captions](flora_caption.py), [pipeline](flora_pipeline.py) and [numeric frame labels](subtasks.py).
