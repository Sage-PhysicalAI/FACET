[English](README.md) | [简体中文](README.zh.md)

# Instance Segmentation · 实例分割与跟踪

使用 Qwen3-VL 从多帧生成物体清单，再用 SAM 3.1 做分割和 episode 内跟踪。可选的 ReID 结果在 CPU 上由另一套模型环境生成。

## 处理流程

对 episode 抽样若干帧，由 VLM 列出可见物体类别；每个类别作为文本提示交给 SAM，得到逐帧 mask 和 track。`reid: true` 时另行输出 episode 内的身份合并结果。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-sam-vlm
pyenv activate dap-sam-vlm
python -m pip install -r docs/deployment/sam_vlm.txt
python -m pip install --no-deps -e third_party/sam3
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.instance_segmentation.python`，`working_dir` 填仓库路径。SAM 与 VLM 各用独立子环境：`SAM3_PY`、`VLM_PY` 是它们的解释器，`ANNO_RESOURCE_ROOT` 是含固定版本清单与补丁的源码根，`SAM3_CKPT` 与 `VLM_MODEL_PATH` 是权重位置。运行任务前切回控制器环境。

模型资产和校验值见 [assets.yaml](../../../assets/assets.yaml)，依赖快照见 [sam_vlm.txt](../../../docs/deployment/sam_vlm.txt)。

## 输入与调度

LeRobot v3 RGB 视频。默认按 **episode × camera** 调度，每条 episode 的每个视角是一项独立任务，共同组成一个输出文件的任务一起发布。
`task_granularity: episode` 时改为联合多视角：一项任务先对所有视角做一次清单，再逐视角推理。

数值行与视频帧不一一对应的数据集，在数据集 YAML 中声明 `source.row_mapping`；节点在物理帧上推理，再把 mask 投影回数值行。

## 输出契约

```text
<root>/instance_segmentation/<dataset_key>/data/…parquet
<root>/instance_segmentation_reid/<dataset_key>/data/…parquet
```

两套结果都含 `observation.instance_segmentation.<camera>` 列：归一化 bbox、COCO mask RLE、类别与 track ID，并发布必要 metadata、task prompts 和 ReID 审计。

五个源索引值与行序不变；处理后无检测为 `[]`，未处理为 `null`。原生和 ReID 的 ID 不可混用，ID 的作用域为 episode × camera。
ReID 只调整身份与重复记录，不自动填补 mask 缺帧。已知条件帧丢失时可保留已经返回的 mask，不能把结构成功当作整段传播覆盖。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型、提示词或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/instance_segmentation tests/dap/test_instance_cameras.py
```

参数见[节点 YAML](../../../configs/nodes/instance_segmentation.yaml)；`inventory_prompt` 的作用见其注释。实现细节可查看 [推理](inference.py)、[多视角](multiview.py)、[规划](planning.py)。
