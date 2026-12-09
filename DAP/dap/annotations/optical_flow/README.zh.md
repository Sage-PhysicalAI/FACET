[English](README.md) | [简体中文](README.zh.md)

# Optical Flow · 光流

使用 FreeFlow 计算 episode 内相邻帧的前向光流，输出原分辨率彩色视频。颜色表示方向和幅度，不能反算精确位移。

## 处理流程

在每个 episode 内对相邻 RGB 帧计算光流，将位移转换为颜色可视化并编码为 H.264 视频；不跨 episode 计算帧对。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-flow
pyenv activate dap-flow
python -m pip install -r docs/deployment/optical_flow.txt
git clone https://github.com/msu-video-group/freeflow.git scratch/sources/freeflow
git -C scratch/sources/freeflow checkout 9f14da84ab45a2992d4f231f0dabe091ac955d45
python -m pip install --no-deps -e scratch/sources/freeflow
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.optical_flow.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境；任务会自动使用这里的子环境加载模型。

目标 Python 3.11 / CUDA，固定 FreeFlow 源码与本地模型 snapshot；ffmpeg / ffprobe 需支持 libx264。
依赖见 [requirements.txt](requirements.txt)、[部署快照](../../../docs/deployment/optical_flow.txt)。运行时不隐式下载模型。

## 输入与调度

按 **物理视频 × camera** 调度，选择一个 episode 会处理其完整 MP4。一个 episode 必须位于单个物理视频中。
每个 episode 首帧为黑色零流哨兵，不计算跨 episode 帧对。

节点默认使用文件任务。若需要 episode 重叠，设置 `video_task_granularity: episode` 和 `max_in_flight_per_worker: 2`；文件任务的上限为 1。

## 配置

在[节点 YAML](../../../configs/nodes/optical_flow.yaml) 中设置以下参数；解释器和模型环境变量放在 environment 配置中。

| 参数 | 含义 |
| --- | --- |
| `model` / `model_revision` | 本地 snapshot 或 Hub 仓库与固定版本 |
| `batch_size` | 推理批次 |
| `flow_cap` | 最大亮度对应的原图像素位移，默认 16 |
| `crf` | H.264 质量，默认 23 |

## 输出契约

`optical_flow/<dataset_key>/videos/observation.optical_flow.<camera>/…mp4`，另有五索引 data、metadata 与 `.selection.json`。

长边缩放到 504，宽高对齐到 14 像素网格；dx/dy 分别换算成源宽高的像素单位，再插值到源分辨率。HSV 色相来自方向，亮度为 `sqrt(min(magnitude / flow_cap, 1))`。
编码采用 H.264 medium、GOP 30；奇数尺寸使用 yuv444p，避免裁剪源画面。有损的颜色视频不可当作数值光流读取。

## 执行与恢复

公共组装最多并发处理 4 个独立最终视频，同一组装调用共享最多 4 路片段 / 最终视频完整解码校验，每次解码使用 4 线程。片段按源时间顺序复制码流拼接，最终视频完整校验后才发布。

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/test_optical_flow.py tests/test_flow_visualization.py tests/test_flow_optimization.py
```

实现细节可查看 [推理后端](backend.py)、[编码](encoding.py)、[任务划分](jobs.py)。
