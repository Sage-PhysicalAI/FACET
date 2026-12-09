[English](README.md) | [简体中文](README.zh.md)

# Robot Camera Calibration · camera and end-effector calibration

The node estimates the extrinsics of the selected camera relative to the robot reference frame and projects the robot end-effector into every frame. The node itself is generic orchestration; the robot, the intrinsics source and the computation method are selected by three options in the node YAML.

| Option | Value | Meaning |
| --- | --- | --- |
| `method` | `silhouette_fit` | Segment the robot silhouette with SAM 3.1, then fit a camera pose shared by the whole episode |
| | `source_export` | No fitting; publish the per-frame camera pose and end-effector position provided by the data source |
| `robot` | `yam_scene` | YAM forward kinematics, reconstructed from the MuJoCo task scene |
| | `g1_urdf` | G1 forward kinematics, reconstructed from the URDF, the visual mesh archive and the contact-surface pad sites |
| `intrinsics` | `episode_json` | One JSON export per episode, containing `episode_uuid` and `calibration_topics` |
| | `scene_camera` | Derived from the vertical field of view of the MuJoCo scene camera |
| | `episode_parameters` | Per-episode camera parameter files bundled with the data source |

`yam_scene` can be combined with `episode_json` or `scene_camera`, and `g1_urdf` uses `episode_parameters`. Path templates can use fields of the episode: the columns of `meta/episodes`, the columns of the tables declared in the dataset's `source.episode_tables`, and the value that `episode_id` refers to (aliased as `episode_uuid`).

## Processing steps

`silhouette_fit`: read the robot state and intrinsics of the episode, sample the low-velocity frames and decode the corresponding images, segment them in a SAM subprocess, then search for and refine the camera pose with easyhec and nvdiffrast; finally project the end-effector in every frame and write the results. `source_export`: convert the coordinate frames directly after checking that the source manifest is consistent with the data.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-calibration
pyenv activate dap-calibration
python -m pip install -r dap/annotations/robot_camera_calibration/requirements.txt
python -m pip install --no-build-isolation --no-deps -e third_party/nvdiffrast
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.robot_camera_calibration.python` in the environment YAML, and set `working_dir` to the repository path. Switch back to the controller environment before you run tasks.

`silhouette_fit` also needs the sources of simple-easyhec, nvdiffrast and sam3 (`easyhec_root`, `nvdiffrast_root`, `sam3_root`), the SAM 3.1 weights (`sam3_checkpoint`), and a separate environment that runs SAM (`sam3_python`). Depending on `robot`, prepare the scene and meshes, or the URDF, the visual mesh archive and the pad sites. `source_export` does not need these model assets.

See [requirements.txt](requirements.txt) for dependencies. The node only checks that the robot model assets it uses exist and are consistent with their state at preparation time; it does not provide downloads for these assets.

## Inputs and scheduling

LeRobot v3 RGB videos, robot state columns and episode metadata. Scheduling is by **episode**; only the single camera selected in `selection.cameras` is calibrated at a time; the episodes in the same data file are inferred separately first, then assembled into one paired file on the CPU.

`expect_info` lists the values that the dataset `meta/info.json` must satisfy, for example the robot type or the coordinate conversion convention; planning fails when they are not satisfied.
For datasets whose numeric rows do not map one-to-one to video frames, declare `source.row_mapping` in the dataset YAML; invalid rows are kept in the output but are not used as fitting samples.

## Output contract

```text
<root>/camera_calibration/<dataset_key>/data/…parquet
<root>/ee_calibration/<dataset_key>/data/…parquet
<root>/robot_camera_calibration/runs/<dataset_key>/episode_NNNNNN/…
```

Both Parquet sets keep the five source indexes and the row order, and each has its own `meta/info.json` and `meta/qa.json`; the diagnostics tree is published only when `publish_diagnostics: true`. With a custom prefix, route the two namespaces separately; they must not overwrite each other.

- `observation.camera_pose.<camera>`: 16 float32 values, a row-major camera-to-world matrix. For `yam_scene` it is a static pose in the robot model reference frame; for `g1_urdf` and `source_export` it is a per-frame pose.
- `observation.ee_trace.<camera>`: records for the left and right arms, track_id 0 / 1. The 3D coordinates are in meters and centroid is in original video pixels; `in_frame` only means that the point lies inside the image and does not guarantee that it is visible.
- OpenCV axes: X right, Y down, Z forward. Points behind the camera keep their 3D coordinates and have null 2D coordinates; for rows that are not selected, the camera matrix is 16 NaNs and EE is null.

The fit results come with quality metrics: with `enforce_quality: false`, episodes below the threshold are still published, together with the prior pose and the failure reason; with `true`, these episodes fail. The rigidity check of the pose matrix is controlled by `pose_validation`. Results from different sources or methods must not be written to the same output location.

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model, the parameters or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/calibration tests/dap/test_calibration_files.py
```

See the comments in the [node YAML](../../../configs/nodes/robot_camera_calibration.yaml) for the parameters and how to write the three adapters; for implementation details, see [adapters](adapters.py), [fitting](fit.py), [the YAM model](yam_model.py), [the G1 model](g1/geometry.py) and [source geometry export](source_export.py).
