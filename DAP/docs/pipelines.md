[English](pipelines.md) | [简体中文](pipelines.zh.md)

# Pipelines

One row per node. The GPU count is what the node template requests per worker, not a guarantee of GPU memory; the Python version is the maintained deployment target, and the complete dependencies are in the README of each node.

| Node | Model / environment summary | Scheduling dimension | GPU / worker | Input → main output |
| --- | --- | --- | ---: | --- |
| [Depth](../dap/annotations/depth/README.md) | Depth Anything 3; Python 3.11, Torch / CUDA, 12-bit x265 | physical video × camera | 1 | RGB → depth video |
| [Optical Flow](../dap/annotations/optical_flow/README.md) | FreeFlow; Python 3.11, Torch / CUDA, x264 | physical video × camera | 1 | Adjacent RGB frames → color optical flow video |
| [Normal](../dap/annotations/normal/README.md) | TransNormal-2 + FLUX; Python 3.10, Diffusers / FlashAttention | physical video × camera | 1 | RGB → surface-normal visualization in camera coordinates |
| [Edge](../dap/annotations/edge/README.md) | SAM ViT-B + SAUGE; Python 3.10, Torch / CUDA | physical video × camera | 1 | RGB → grayscale edge video |
| [DINOv2](../dap/annotations/dinov2/README.md) | ViT-B/14 + 4M VQ; Python 3.11, feature environment | episode × camera | 1 | Sampled RGB → global features and patch token Parquet |
| [CLIP](../dap/annotations/clip/README.md) | ViT-B/16 + 4M VQ; Python 3.11, can share an environment with DINO | episode × camera | 1 | Sampled RGB → global features and patch token Parquet |
| [Instance Segmentation](../dap/annotations/instance_segmentation/README.md) | SAM 3.1 + Qwen3-VL; Python 3.12, SAM / VLM sub-environments | episode × camera by default; optional joint episode | 1 | RGB → mask / track; optional CPU ReID |
| [Keyframe](../dap/annotations/keyframe/README.md) | Flora-TempSeg + Captioner; Python 3.12 | episode × primary viewpoint, with joint multi-view input | ≥2 | Video → subtask text and numeric frame intervals |
| [Robot Camera Calibration](../dap/annotations/robot_camera_calibration/README.md) | SAM 3.1 + geometric fitting; Python 3.12 geometry environment + SAM environment | episode | 1 | RGB / state / robot assets → extrinsics and end-effector projection |

## Scheduling dimensions

The scheduling dimension expresses "how large a range of data one item of work processes once it is handed to a worker". An episode is one recorded trajectory, and a camera is one viewpoint; both are read from the dataset metadata.

| Dimension | What one task processes | Example |
| --- | --- | --- |
| physical video × camera | The complete MP4 file of one camera | One MP4 contains 5 episodes; when one of them is selected, the complete file is still processed, and the episode boundaries are kept inside the model |
| episode × camera | One viewpoint of one episode | 10 episodes and 3 viewpoints are usually split into 30 tasks that run separately |
| episode | The images, state and other inputs that one episode needs | 10 episodes are processed as 10 tasks, not split per frame |
| episode, joint multi-view | One episode, reading the selected viewpoints at the same time | 10 episodes and 3 viewpoints are processed as 10 tasks; the viewpoints are inputs of the same task |

The numbers in the table only illustrate how the split works; the plan is authoritative for the actual tasks. The input selection does not change a node's inherent scheduling dimension, and `shard_policy: strict` does not turn a complete-video node into an episode trimming mode either.

Tasks are executed by workers, and a worker occupies the configured CPU / GPU. For the relationship between resources and concurrency see [Scheduling configuration in Architecture](architecture.md#scheduling-policies-and-concurrency-settings).

## Input contract

All nodes take a LeRobot v3 dataset as input: `meta/info.json`, `meta/episodes/*.parquet`, and the relevant `data/` and `videos/`. Raw recordings, image directories or raw robot archives must be converted to this structure first.

| Input condition | Applicable nodes |
| --- | --- |
| Numeric rows correspond one to one to video frames | All nodes when no adapter is declared |
| Row mapping declared by `source.row_mapping` | Used for instance segmentation, DINOv2, CLIP and silhouette-fitting calibration when rows are duplicated or missing |
| Clock matching declared by `source.time_policy` | Used for the numeric frame labels of keyframe when the clocks of rows and frames differ |
| `meta/tasks.parquet` | Required by DINOv2 and CLIP; keyframe reads the task text if it is present |
| Auxiliary tables declared by `source.episode_tables` | Provide episode-level fields for path templates, for example the per-episode calibration file of the calibration node |

For how to declare dataset adapters see the [Configuration Reference](configuration.md#mapping-rows-to-frames).

## Output locations

For a summary of the paths and formats of each node see [Output Contracts](output_contracts.md); for how to read each node and what the fields mean see [Reading Outputs](reading_outputs.md) and the README of the corresponding node.
