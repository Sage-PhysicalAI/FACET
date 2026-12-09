[English](output_contracts.md) | [简体中文](output_contracts.zh.md)

# 输出契约

正式结果写到 `output.root_uri`。默认路径为 `<root>/<节点>/<dataset_key>/…`，其中 `dataset_key` 是数据集相对数据源根的位置；`prefix_mapping` 可以调整输出前缀。下表的 `R` 表示 dataset_key，`C` 表示相机名。

| 节点 | 主要输出路径 | 内容 |
| --- | --- | --- |
| [Depth](../dap/annotations/depth/README.zh.md#输出契约) | `depth/R/videos/observation.depth.C/…mp4` | 深度视频及读取所需 metadata |
| [Optical Flow](../dap/annotations/optical_flow/README.zh.md#输出契约) | `optical_flow/R/videos/observation.optical_flow.C/…mp4` | 光流可视化及来源映射 |
| [Normal](../dap/annotations/normal/README.zh.md#输出契约) | `normal/R/<源视频路径>` | 法线视频及处理报告 |
| [Edge](../dap/annotations/edge/README.zh.md#输出契约) | `edge/R/<源视频路径>` | 边缘视频及来源映射 |
| [DINOv2](../dap/annotations/dinov2/README.zh.md#输出契约) | `dinov2/R/data/…parquet` | 采样帧的图像特征、token 和 metadata |
| [CLIP](../dap/annotations/clip/README.zh.md#输出契约) | `clip/R/data/…parquet` | 采样帧的图像特征、token 和 metadata |
| [Instance Segmentation](../dap/annotations/instance_segmentation/README.zh.md#输出契约) | `instance_segmentation/R/data/…parquet`；可选 `instance_segmentation_reid/R/` | 分割、跟踪与 ReID 结果 |
| [Keyframe](../dap/annotations/keyframe/README.zh.md#输出契约) | `keyframe/R/meta/subtasks_flora/…parquet` | 子任务区间与描述 |
| [Robot Camera Calibration](../dap/annotations/robot_camera_calibration/README.zh.md#输出契约) | `{camera_calibration,ee_calibration}/R/data/…parquet` | 相机外参与末端投影 |

## 读取结果

逐个节点的读取代码、单位与空值含义见[读取结果](reading_outputs.zh.md)。

源文件与输出的对应关系由 metadata 和索引确定，不能只按 chunk/file 编号匹配。具体字段、单位、坐标、区间端点和空值含义见各节点 README。`null`、空列表和有效零值不应混为一谈；不同节点不强制使用同一表示。

声明了 `source.row_mapping` 的数据集，各 Parquet 另外保留声明的行映射列（源时间、源帧号和 validity），视频旁交付来源侧车。

## 完成与兼容

`accepted` 表示计算结果已验收，`published` 表示所需结果已正式交付。多个任务可能共同组成一个文件，因此标注完成后仍可能等待汇总。正式输出中的 `_dap_delivery/` 保存交付记录，它是发布的唯一凭据；单个文件出现不代表整组完成。

结构完整、交付成功和模型质量分别判断。改变模型、处理方式或字段含义时，使用新的输出位置；计算签名不同的结果不会被并入已有的交付记录。续跑与补传见[系统设计](architecture.zh.md#断点恢复与补传)。
