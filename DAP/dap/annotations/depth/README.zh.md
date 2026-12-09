[English](README.md) | [简体中文](README.zh.md)

# Depth · 深度

使用 Depth Anything 3 为 RGB 视频估计深度。输出恢复源分辨率后量化为 12-bit 深度视频，不是普通 RGB 可视化。

## 处理流程

按 episode 运行 DA3 时序窗口，对窗口结果进行尺度对齐和重叠融合，再恢复源分辨率，将深度量化为 HEVC 视频。输出保留与源数据的对应关系。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-depth
pyenv activate dap-depth
python -m pip install -r docs/deployment/depth.txt
python -m pip install --no-deps -e third_party/Depth-Anything-3
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.depth.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境；任务会自动使用这里的子环境加载模型。

Python 3.11 / CUDA；DA3 源码和固定权重；ffmpeg / ffprobe 必须支持 12-bit libx265。
`DA3_REPO` 指向源码，`DA3_MODEL_DIR` 指向模型。后端有约 40 GiB 空闲显存预检，单卡资源配额不保证显存足够。
依赖参考 [depth.txt](../../../docs/deployment/depth.txt) 和[资产清单](../../../docs/deployment/depth-assets.yaml)。

## 输入与调度

LeRobot v3 RGB、episode 视频 spans 与源索引。按 **物理视频 × camera** 调度；选择一个 episode 会包含它所在完整视频内的其他 episode。
物理视频帧数独立于数值行数；内部按 episode 推理，跨文件的 episode 由适配层保留完整上下文。

节点默认使用文件任务。若需要 episode 重叠，设置 `video_task_granularity: episode` 和 `max_in_flight_per_worker: 2`；文件任务的上限为 1。

## 配置

在[节点 YAML](../../../configs/nodes/depth.yaml) 中设置以下参数；解释器和模型环境变量放在 environment 配置中。

| 参数 | 含义 |
| --- | --- |
| `model_revision` | 固定权重身份 |
| 环境 `DA3_*` | 源码、模型与后端选项，见环境模板 |

## 输出契约

`depth/<dataset_key>/videos/observation.depth.<camera>/chunk-*/file-*.mp4`，另有源五索引 data、必要 metadata 和视频选择映射。

DA3 在原生网格执行 32 帧窗口、4 帧重叠融合；以米为单位的 float32 深度先双线性恢复源宽高，再进行对数量化和 HEVC 无损编码。深度数值不乘图像缩放比例，量化码不参与插值。
无损编码保留量化后的码值，不代表无量化误差；按输出 metadata 的深度定义读取。完整源视频覆盖齐备后才发布。

组装时保留逐片段及最终 MP4 的完整解码计帧检查；同一视频的片段最多并发校验 4 路，按原始顺序拼接。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/depth
```

实现细节可查看 [后端](backend.py)、[推理](inference.py)、[组装](assembly.py)。配置字段的完整含义见[配置参考](../../../docs/configuration.zh.md)。
