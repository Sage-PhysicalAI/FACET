[English](troubleshooting.md) | [简体中文](troubleshooting.zh.md)

# FAQ and troubleshooting

This page organizes common errors by command stage: first find the stage the error belongs to, then look for the matching row. The error texts are taken from the code, so you can search for them.

## Configuration and planning stage

`dap plan` (or `scripts/check_environment.py`) fails while reading the configuration and metadata; no model is run.

| Error | Cause | Fix |
| --- | --- | --- |
| `Duplicate or non-string YAML key` | The same YAML level has duplicate keys | Remove the duplicate keys; DAP refuses to silently pick one of them |
| `Expected mapping with schema_version: 1 in …` | The file is not a YAML mapping, or `schema_version: 1` is missing | Add `schema_version: 1` and check the indentation |
| `<context>: unknown=[…], missing=[…]` | The configuration has unknown fields or lacks required fields | Look up the field names in the error in the [configuration reference](configuration.md) |
| `Unknown annotation node '<name>'; available: …` | The node `type` is misspelled | Run `dap list` to see the available nodes |
| `Unknown runtime: <name>` | The node's `runtime` does not exist in the environment's `runtimes` | Check that the names match in both places |
| `Unknown storage profile: <name>` | The profile referenced by `storage` is not defined | Define it in `storage_profiles` |
| `Source and output roots must be separate` or `Source, result and execution-state roots must be separate` | The data, output or state directories are the same or nested | Choose locations for output and state outside the data source |
| `scan_uri must be inside source.root_uri` | The scan range is not inside the data root | Adjust `root_uri` or `scan_uri` |
| `A single dataset at source.root_uri needs an explicit dataset_key` | The data root is itself a single dataset | Fill in `dataset_key` in the dataset |
| `No LeRobot datasets found` | There is no directory containing `meta/info.json` in the scan range | Check the path; confirm that the data has been converted to LeRobot v3 |
| `Only lerobot_v3 is supported` | `format` is written incorrectly | Change it to `lerobot_v3` |
| `Missing meta/episodes Parquet files` | The dataset lacks episode metadata | The data is incomplete; prepare it again |
| `Dataset has no RGB video cameras` | `features` has no video feature of the form `observation.images.*` | Check `meta/info.json` |
| `Unknown episode selection in <dataset_key>` / `Unknown camera selection` | A nonexistent episode or camera is selected | Change `selection` against the metadata |
| `Selection produced no annotation tasks` | The selection is empty (for example `episodes: []`) or there is no usable camera | Correct the selection |
| `<node>: physical video length differs from the data rows; declare source.<adapter> for unaligned datasets` | The number of episode rows differs from the number of video frames, and no adapter is declared | When dataset rows are duplicated or missing, declare `row_mapping` or `time_policy`; see the [configuration reference](configuration.md#mapping-rows-to-frames) |
| `<node> requires meta/tasks.parquet` | The node needs the task text | Add `meta/tasks.parquet` to the dataset |
| `<node> requires num_gpus >= N per worker` / `supports at most N GPUs per worker` | The node's GPU count is not valid | At least 2 for keyframe, 0 or 1 for other nodes |
| `File tasks cannot enable max_in_flight_per_worker > 1; select episode tasks` | An in-flight limit greater than 1 is set while a video node is scheduled by file | Set `video_task_granularity: episode` |
| `keyframe.primary_camera must be a full RGB feature key: observation.images.<camera>` | `primary_camera` is not a complete feature key | Write it as `observation.images.<camera name>` |
| `Episode metadata has no field '<name>' for the template …` | The path template refers to a column that does not exist in the episode metadata | Check the column name; columns of auxiliary tables must be declared in `source.episode_tables` |
| `Scene not found for episode …` / the file that `calibration_json` points to does not exist | The per-episode assets for calibration are missing | Prepare the assets as described in the [calibration README](../dap/annotations/robot_camera_calibration/README.md) |
| `One node instance per output namespace is required` | The same node appears more than once in the same dataset | Run the second set of parameters with another dataset and run configuration |

## Environment and model startup

`dap run` has started, but the worker fails when it starts the model.

| Error | Cause | Fix |
| --- | --- | --- |
| `Executable code changed since planning; build a new plan` | The code changed after the plan was generated | Run `dap plan` again |
| `Model process code differs from controller checkout` | The `working_dir` of the model process is not the same code | Point the `working_dir` of every runtime to the same repository |
| `Patch not applied: …; run python scripts/setup_third_party.py in …` | A submodule patch is missing | Run the preparation script in `working_dir` (or in the directory that `ANNO_RESOURCE_ROOT` points to) |
| `Missing pinned source manifest: …` | There is no `third_party/manifest.json` under `working_dir`, commonly because the working directory of the model process is set wrong | Set `working_dir` to the repository root; for a custom location, set `ANNO_RESOURCE_ROOT` |
| The model process logs contain `ModuleNotFoundError` | The node environment lacks a dependency, or `working_dir`/`PYTHONPATH` does not point to the repository | Install as described in the README in that node environment; use `check_environment.py` to locate the problem |
| `ImportError: libGL.so.1` / `libxcb.so.1: cannot open shared object file` | An OpenCV with GUI dependencies is used, while the host or container does not have the corresponding system libraries | Install `opencv-python-headless` for the controller (already included in `.[controller]`); use the headless version in the node environment as described in its README |
| `undefined symbol` or a CUDA version mismatch | The Torch, CUDA runtime and compiled extensions of the node environment are inconsistent | Rebuild the environment strictly with the versions in the node README |
| `A runtime must inherit scheduler-assigned GPU masks` / `runtime cannot override scheduler device mask` | `CUDA_VISIBLE_DEVICES` is set in the environment's `env` | Remove it; GPU visibility is assigned by Ray |
| `CUDA unavailable` | The node process cannot see a GPU | Check that Ray started with GPUs and that the node's `resources.num_gpus` is greater than 0 |
| `No cluster capacity matches node <id> and its runtime capability` | No host in the cluster satisfies the CPU, GPU and `worker_capability` requirements at the same time | Check `ray status`, the custom resource declarations and the amount of resources requested |
| `Pending tasks cannot fit the cluster resource budget` | Resources are occupied during the run, and the remaining tasks cannot be allocated | Free resources, then resume with `dap run` |
| `Native Flora requires at least two assigned GPUs per worker` | keyframe's `num_gpus` is less than 2 | Set it to 2 or more |
| `Local Flora Captioner assets are missing or have a different revision` | The assets that `FLORA_MODEL_CACHE` points to do not match the configured revision | Prepare the assets as described in the [keyframe README](../dap/annotations/keyframe/README.md#environment-and-assets) and check the revision |
| `out of memory` | Not enough GPU memory or host memory | Reduce `max_workers` or the concurrency per GPU; confirm that host memory meets the needs of model loading |

## During the run

| Error | Cause | Fix |
| --- | --- | --- |
| `Pinned source video changed while processing episode` | The modification time of a local source file changed during the task, common with network mounts that rewrite timestamps | Switch to an object storage address, or copy the data to local disk; see the [deployment guide](deployment.md#local-path-requirements) |
| `Physical video does not match the planned frame coverage/geometry/FPS` | The video file differs from planning time | Re-run `plan` after the data is replaced |
| `ffmpeg is not available on PATH` | ffmpeg is missing | Install it and add it to `PATH` |
| `Model process exceeded its task timeout` / `Ray work exceeded deadline` | The task timed out | Check whether it is a long video or a first-time compilation; increase `task_timeout_seconds` if necessary |
| `Annotation failed after N attempts: <unit_id>` | The task used up its attempts | Locate the error for that `unit_id` in the logs; after fixing, resume with `dap run` |
| `Worker model failed; replace this worker` | The shared model process failed | The worker is replaced; if it happens again, check the model environment |
| `Truncated video at frame …` / `Cannot decode video …` | The source video is corrupted or incomplete | Re-run `plan` after fixing the source data |

## Publishing stage

Inference has been `Accepted`, and the failure happens during assembly or upload.

| Error | Cause | Fix |
| --- | --- | --- |
| `Model/configuration differs from published results; select a new output version` | The output location already holds results of a different computation | Use a new output location |
| `Delivery belongs to different computation; use a new output version` | Same as above, with a different signature of the delivery record | Same as above |
| `Incremental annotation would replace existing output: <path>` | The appended results would overwrite published files | Use a new output location, or check whether the selection was widened |
| `Output was modified: <key>` / `Output was removed: <key>` | The official output was changed externally | Restore the files, or publish again to a new output location |
| `Unmanaged or modified native output: <key>` | A file with the same name that was not written by DAP exists at the output location | Clean up and retry |
| `Execution state is not shared on this Ray host …` | The state directory is not visible or not consistent across hosts in a multi-host run | Put `output.state_uri` on a shared file system |
| `Inference cache is incomplete; run the missing tasks before publication` | Some tasks are still uncomputed when `dap publish` runs | Use `dap run` instead |
| `Concurrent publication exceeded retry limit; accepted results remain reusable` | Several publishers conflict concurrently | Confirm that no duplicate `run` is in progress; run `publish` again |

After fixing the problem, run `dap publish --plan …` to finish publishing the pending results only; no new inference is needed; see the [operations manual](operations.md#resume-and-result-delivery).

## Common questions

### Why are there more `accepted` than `published`?

The computation of the task has been accepted, but the official file it takes part in needs the results of the other tasks in the same group (for example one Parquet file is made up of several episodes). It is published automatically once the remaining tasks complete; you can check `pending_publication` with `dap progress`.

### Why does the plan contain several episodes or a whole video when only one episode is selected?

Video nodes are scheduled by complete physical video: when one MP4 holds several episodes, selecting any one of them processes the whole file (`video_selection: full`), so that the output video is complete. `shard_policy: expand_to_full_video` also adds every episode related to the selected video. Set `video_task_granularity: episode` when you need the output trimmed per episode.

### Why is the first run slower than later runs?

The first run includes model loading, compilation and autotuning for the Normal node, possible model downloads and input cache filling. Compare throughput after warm-up.

### Why are the results of two runs not byte-for-byte identical?

Inference and optimization on the GPU have numerical differences between runs (such as 1–2 levels in the depth quantization codes, or the third decimal place of a pose). DAP provides no determinism switch; allow for this kind of difference when comparing.

### How do `max_workers`, `max_in_flight_per_worker` and `max_in_flight` relate?

The first two are set on the node: `max_workers` is the upper limit on the number of workers, and `max_in_flight_per_worker` is the number of tasks each worker accepts at the same time; `max_in_flight` is the upper limit on unfinished tasks for the whole run. The actual concurrency is the minimum of the three, and is also limited by the number of tasks and the machine resources. For details see [System design](architecture.md#scheduling-policies-and-concurrency-settings).

### Large areas of the optical flow video are bright, and direction differences cannot be seen?

The displacement exceeds `flow_cap` (16 source pixels by default), so the brightness saturates. For fast-moving cameras such as wrist cameras, increasing `flow_cap` is recommended (128 is commonly used in production); this parameter is recorded in the output's `meta/info.json`.

### Can one worker use the GPUs of two machines?

No. The CPU, GPU and `worker_capability` of a worker must all be satisfied by the same host. The 2 GPUs per worker that keyframe needs can only land on a machine that has at least 2 idle GPUs.

### What credentials are needed for data on S3?

Define a profile in the environment's `storage_profiles` (`credential_profile`, `region`; S3-compatible storage also needs `endpoint_url` and `addressing_style`). The credentials file defaults to `.aws/credentials` in the repository root, or is specified with `AWS_SHARED_CREDENTIALS_FILE`. Credentials are not written into the YAML.

### Can several nodes be put in one environment?

DINOv2 and CLIP can share one environment (their dependencies are the same). The other nodes differ in Torch, CUDA and Diffusers versions, and mixing them is not recommended; the environment given in each node README is a verified combination.

### How do I add support for a new robot or a new dataset?

No change to the common code is needed: the row-to-frame mapping of the dataset, clock matching and auxiliary tables are declared in the dataset YAML; the robot model and the intrinsics source of the calibration node are selected by node parameters. Adding a new robot model requires adding an adapter module and registering it as described in the [calibration README](../dap/annotations/robot_camera_calibration/README.md). For adding a new annotation capability see the [development guide](development.md#adding-an-annotation-node).

### `tests`-related: `No module named 'tests.…'` when running the tests

A package named `tests` is installed in the environment and shadows the repository's test directory. Make sure you run from the repository root and keep `tests/__init__.py`.
