[English](README.md) | [简体中文](README.zh.md)

# Edge · 边缘

使用 SAM ViT-B 与 SAUGE matched 后端提取边缘，输出保留原视频尺寸和时间轴的灰度 HEVC 视频。

## 处理流程

结合 SAM 和 SAUGE 提取边缘，融合预测并应用阈值，输出灰度 HEVC 视频。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.10.16
pyenv virtualenv 3.10.16 dap-edge
pyenv activate dap-edge
EDGE_PYTHON="$(pyenv which python)" bash scripts/install_edge_env.sh
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.edge.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境；任务会自动使用这里的子环境加载模型。

Python 3.10，匹配 Torch / CUDA 的独立环境，需要 Triton 运行融合算子。可使用 [安装脚本](../../../scripts/install_edge_env.sh)。
需 `sam_ckpt`、`sauge_ckpt`、`matched_ckpt` 三份资产与 SAUGE 源码；[资产清单](../../../docs/deployment/edge-assets.yaml)记录校验值。

## 输入与调度

按 **物理视频 × camera** 调度。输入为 RGB 视频及 episode spans；数值行重复或缺失不改变完整视频帧序。选择一个 episode 仍会包含其所在整段 MP4。

节点默认使用文件任务。若需要 episode 重叠，设置 `video_task_granularity: episode` 和 `max_in_flight_per_worker: 2`；文件任务的上限为 1。

## 输出契约

`edge/<dataset_key>/videos/observation.images.<camera>/…mp4`，保留相机名、源 chunk/file 路径，并发布必要 info / episodes 和选择映射。

模型产生 uint8 边缘帧，直接编码 HEVC / yuv420p；正式文件是有损灰度可视化。metadata 标记 `is_edge_map`。不复制源 RGB、state/action 或 tasks 表。

## 执行与恢复

公共组装最多并发处理 4 个独立最终视频，同一组装调用共享最多 4 路片段 / 最终视频完整解码校验，每次解码使用 4 线程。片段按源时间顺序复制码流拼接，最终视频完整校验后才发布。

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/edge
```

参数见[节点 YAML](../../../configs/nodes/edge.yaml)；实现细节可查看 [推理](inference.py)、[编码](video.py)。
