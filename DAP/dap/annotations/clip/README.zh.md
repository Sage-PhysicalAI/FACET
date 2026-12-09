[English](README.md) | [简体中文](README.zh.md)

# CLIP · 视觉特征

使用 CLIP ViT-B/16 提取图像特征，并用 4M VQ tokenizer 把 patch 特征量化为离散 token。输出按采样行保存的 Parquet，读取方式与 DINOv2 相同。

## 处理流程

按采样率从每条 episode 抽帧，保持长宽比并居中补边；模型输出全局特征和 patch token，未采到的行没有特征。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.11.11
pyenv virtualenv 3.11.11 dap-features
pyenv activate dap-features
python -m pip install -r dap/annotations/clip/requirements-cu128.txt
git clone https://github.com/apple/ml-4m.git scratch/sources/ml-4m
git -C scratch/sources/ml-4m checkout 6ab03b8d48fd62098e1c3fae8c2513a6e946338f
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.clip.python`，`working_dir` 填仓库路径，并用 `env.HF_HOME` 指定 Hub 缓存。运行任务前切回控制器环境；任务会自动使用这里的子环境加载模型。

目标 Python 3.11 / CUDA；视觉模型与 VQ 模型从 Hub 按固定 revision 解析到 `HF_HOME`，或使用本地目录。依赖见 [requirements.txt](requirements.txt)、[cu128 快照](requirements-cu128.txt) 和[部署快照](../../../docs/deployment/features.txt)。DINOv2 可与此环境共用。

## 输入与调度

LeRobot v3 RGB 视频与 `meta/tasks.parquet`。按 **episode × camera** 调度，一条 episode 的每个视角是一项独立任务。

节点默认 `max_in_flight_per_worker: 1`。数值行与视频帧不一一对应的数据集，在数据集 YAML 中声明 `source.row_mapping`；节点在声明的物理帧上推理，并把结果写回数值行。

## 输出契约

`clip/<dataset_key>/data/…parquet` 与 `meta/info.json`。列名 `observation.clip.<camera>`，保留采样行的五个源索引；缺失相机特征为 `[]`。

ViT-B/16 projected CLS 为**未经 L2 归一化**的 FP16[512]。448 输入有 28×28 patch，224 有 14×14；位置编码插值不增加原图细节。VQ 有效码 0–8191，完全 padding 为 8192，并保留 `padding_codes`。不要与 DINOv2 的维度混用。struct 字段由 [records](../visual_features/records.py) 定义。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型、参数或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/visual_features tests/dap/test_feature_publication.py
```

参数见[节点 YAML](../../../configs/nodes/clip.yaml)；实现细节可查看 [模型](model.py)、[VQ](vq.py)、[配置校验](config.py)。
