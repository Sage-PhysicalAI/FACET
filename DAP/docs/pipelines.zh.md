[English](pipelines.md) | [简体中文](pipelines.zh.md)

# 管线一览

一行对应一个节点。GPU 数是节点模板的每 worker 申请量，不是显存保证；Python 版本是维护的部署目标，完整依赖见各节点 README。

| 节点 | 模型 / 环境概述 | 调度维度 | GPU / worker | 输入 → 主要输出 |
| --- | --- | --- | ---: | --- |
| [Depth](../dap/annotations/depth/README.zh.md) | Depth Anything 3；Python 3.11，Torch / CUDA，12-bit x265 | 物理视频 × camera | 1 | RGB → 深度视频 |
| [Optical Flow](../dap/annotations/optical_flow/README.zh.md) | FreeFlow；Python 3.11，Torch / CUDA，x264 | 物理视频 × camera | 1 | 相邻 RGB 帧 → 彩色光流视频 |
| [Normal](../dap/annotations/normal/README.zh.md) | TransNormal-2 + FLUX；Python 3.10，Diffusers / FlashAttention | 物理视频 × camera | 1 | RGB → 相机坐标法线可视化 |
| [Edge](../dap/annotations/edge/README.zh.md) | SAM ViT-B + SAUGE；Python 3.10，Torch / CUDA | 物理视频 × camera | 1 | RGB → 灰度边缘视频 |
| [DINOv2](../dap/annotations/dinov2/README.zh.md) | ViT-B/14 + 4M VQ；Python 3.11，特征环境 | episode × camera | 1 | 采样 RGB → 全局特征与 patch token Parquet |
| [CLIP](../dap/annotations/clip/README.zh.md) | ViT-B/16 + 4M VQ；Python 3.11，可与 DINO 共用环境 | episode × camera | 1 | 采样 RGB → 全局特征与 patch token Parquet |
| [Instance Segmentation](../dap/annotations/instance_segmentation/README.zh.md) | SAM 3.1 + Qwen3-VL；Python 3.12，SAM / VLM 子环境 | 默认 episode × camera；可选 episode 联合 | 1 | RGB → mask / track；可选 CPU ReID |
| [Keyframe](../dap/annotations/keyframe/README.zh.md) | Flora-TempSeg + Captioner；Python 3.12 | episode × 主视角，多视角联合输入 | ≥2 | 视频 → 子任务文本与数值帧区间 |
| [Robot Camera Calibration](../dap/annotations/robot_camera_calibration/README.zh.md) | SAM 3.1 + 几何拟合；Python 3.12 几何环境 + SAM 环境 | episode | 1 | RGB / 状态 / 机器人资产 → 外参与末端投影 |

## 调度维度

调度维度表示“一项工作交给 worker 后，会处理多大范围的数据”。episode 是一条采集轨迹，camera 是一个视角；两者都从数据集 metadata 读取。

| 维度 | 一项任务处理什么 | 示例 |
| --- | --- | --- |
| 物理视频 × camera | 一个相机的完整 MP4 文件 | 一份 MP4 包含 5 条 episode，选中其中一条时仍处理完整文件；模型内部保留 episode 边界 |
| episode × camera | 一条 episode 的一个视角 | 10 条 episode、3 个视角通常拆成 30 项任务，各自执行 |
| episode | 一条 episode 所需的图像、状态等输入 | 10 条 episode 按 10 项任务处理，不按每帧拆分 |
| episode，多视角联合 | 一条 episode，同时读取所选视角 | 10 条 episode、3 个视角，按 10 项任务处理；视角是同一项任务的输入 |

表中的数量用于说明划分方式，实际任务以 plan 为准。输入选择不改变节点固有的调度维度，`shard_policy: strict` 也不会把完整视频节点改成 episode 裁剪模式。

任务由 worker 执行，worker 占用配置的 CPU / GPU。资源与并发数量的关系见[系统设计中的调度配置](architecture.zh.md#调度策略与并发配置)。

## 输入契约

所有节点以 LeRobot v3 数据集为输入：`meta/info.json`、`meta/episodes/*.parquet`、相关 `data/` 和 `videos/`。原始录制文件、图片目录或机器人原始归档需先转换为这一结构。

| 输入条件 | 适用节点 |
| --- | --- |
| 数值行与视频帧一一对应 | 未声明适配时的全部节点 |
| `source.row_mapping` 声明的行映射 | 行有重复或缺失时，用于实例分割、DINOv2、CLIP 和轮廓拟合标定 |
| `source.time_policy` 声明的时钟匹配 | 行与帧时钟不同时，用于 keyframe 的数值帧标签 |
| `meta/tasks.parquet` | DINOv2、CLIP 必需；keyframe 有则读取任务文本 |
| `source.episode_tables` 声明的附加表 | 为路径模板提供 episode 级字段，例如标定的每集标定文件 |

数据集适配的声明方式见[配置参考](configuration.zh.md#行与帧的对应关系)。

## 输出位置

各节点的路径和格式汇总见[输出契约](output_contracts.zh.md)，逐节点的读取方式与字段含义见[读取结果](reading_outputs.zh.md)和对应节点 README。
