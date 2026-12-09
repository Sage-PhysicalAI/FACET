[English](output_contracts.md) | [简体中文](output_contracts.zh.md)

# Output contracts

Official results are written to `output.root_uri`. The default path is `<root>/<node>/<dataset_key>/…`, where `dataset_key` is the location of the dataset relative to the data source root; `prefix_mapping` can adjust the output prefix. In the table below, `R` stands for the dataset_key and `C` for the camera name.

| Node | Main output path | Content |
| --- | --- | --- |
| [Depth](../dap/annotations/depth/README.md#output-contract) | `depth/R/videos/observation.depth.C/…mp4` | Depth video and the metadata needed to read it |
| [Optical Flow](../dap/annotations/optical_flow/README.md#output-contract) | `optical_flow/R/videos/observation.optical_flow.C/…mp4` | Optical flow visualization and source mapping |
| [Normal](../dap/annotations/normal/README.md#output-contract) | `normal/R/<source video path>` | Surface-normal video and processing report |
| [Edge](../dap/annotations/edge/README.md#output-contract) | `edge/R/<source video path>` | Edge video and source mapping |
| [DINOv2](../dap/annotations/dinov2/README.md#output-contract) | `dinov2/R/data/…parquet` | Image features, tokens and metadata of the sampled frames |
| [CLIP](../dap/annotations/clip/README.md#output-contract) | `clip/R/data/…parquet` | Image features, tokens and metadata of the sampled frames |
| [Instance Segmentation](../dap/annotations/instance_segmentation/README.md#output-contract) | `instance_segmentation/R/data/…parquet`; optional `instance_segmentation_reid/R/` | Segmentation, tracking and ReID results |
| [Keyframe](../dap/annotations/keyframe/README.md#output-contract) | `keyframe/R/meta/subtasks_flora/…parquet` | Subtask intervals and captions |
| [Robot Camera Calibration](../dap/annotations/robot_camera_calibration/README.md#output-contract) | `{camera_calibration,ee_calibration}/R/data/…parquet` | Camera extrinsics and end-effector projection |

## Reading the results

For per-node reading code, units and the meaning of empty values see [Reading Outputs](reading_outputs.md).

The correspondence between source files and outputs is determined by metadata and indexes; do not match by chunk/file numbers alone. For the specific fields, units, coordinates, interval endpoints and the meaning of empty values see the README of each node. `null`, empty lists and valid zero values should not be confused with one another; different nodes are not forced to use the same representation.

For datasets that declare `source.row_mapping`, each Parquet additionally keeps the declared row-mapping columns (source time, source frame number and validity), and source sidecars are delivered beside the videos.

## Completion and compatibility

`accepted` means the computed result has been accepted, and `published` means the required results have been officially delivered. Several tasks may together make up one file, so after the annotation is complete there may still be a wait for assembly. `_dap_delivery/` in the official output keeps the delivery records; it is the only proof of publication, and the appearance of a single file does not mean the whole group is complete.

Structural integrity, delivery success and model quality are judged separately. When you change the model, the processing method or the meaning of fields, use a new output location; results with a different computation signature are not merged into existing delivery records. For resume and result delivery see [Architecture](architecture.md#resume-and-result-delivery).
