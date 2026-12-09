[English](README.md) | [简体中文](README.zh.md)

# Keyframe · 子任务分段

使用原生 Flora 把 episode 视频划分为子任务区间并生成文字描述：TempSeg 负责时间分段，Captioner 为每段生成一句描述。

## 处理流程

TempSeg 在固定的 4 Hz 模型时钟上采样源帧，输出互不重叠的事件区间；相邻的事件被选中、合并，直到覆盖整条 episode。Captioner 为每个事件采样前后与目标帧并生成描述。最后把视频帧区间换算到数值帧，发布为 Parquet。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-keyframe
pyenv activate dap-keyframe
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r dap/annotations/keyframe/requirements-flora.txt
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.keyframe.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境。

### 获取完整运行源码与模型

运行源码与 TempSeg 权重使用不同的固定 revision；只下载权重不会得到 `batch_utils` 运行代码。在 Keyframe 环境执行下面的脚本，路径替换为实际资产目录。模型下载需要相应的访问授权，已有固定资产时无需重复下载；保留其许可证和第三方声明。

```python
from pathlib import Path
from huggingface_hub import snapshot_download

runtime = Path('/path/to/assets/flora/runtime')
models = Path('/path/to/assets/flora/models')
snapshot_download(
    'nvidia/Flora-TempSeg',
    revision='78a0e4ac75d33509f077fdf985ebb51153920e7c',
    local_dir=runtime,
    allow_patterns=['batch_utils/**', 'infer.py', 'README.md', 'LICENSE*', 'third_party/**'],
    max_workers=4,
)
for name, repository, revision in (
    ('tempseg', 'nvidia/Flora-TempSeg', '114a1076f70eb53f4a58ac045505db3087e79347'),
    ('tempseg_base', 'Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
    ('captioner', 'nvidia/Flora-Captioner', 'fef0bbfe11829ca7f3539d58da7a6a2c2f109dc6'),
):
    snapshot_download(
        repository, revision=revision, local_dir=models / name,
        allow_patterns=['*.safetensors', '*.json', '*.jinja', 'SOURCE_MANIFEST.sha256',
                        'README.md', 'LICENSE*'],
        max_workers=4,
    )
```

在 environment YAML 中设置 `FLORA_RUNTIME_ROOT` 与 `FLORA_MODEL_CACHE`。runtime 的 `identity` 应包含源码 manifest 身份、模型 revision 和依赖版本。环境预检会核对运行源码 manifest，不只检查目录是否存在。

每个 worker 至少需要 2 个 GPU：第一块运行 TempSeg，其余运行 Captioner。

## 输入与调度

LeRobot v3 RGB 视频和 `meta/tasks.parquet`（有则提供任务文本）。按 **episode × 主视角** 调度；`camera_keys` 列出主视角、左腕和右腕三个视角时，三项视角作为同一项任务的联合输入。

模型的输入始终是物理视频帧。数值行与视频帧不一一对应的数据集，在数据集 YAML 中声明 `source.time_policy`；未声明时要求逐帧对应。

## 输出契约

```text
<root>/keyframe/<dataset_key>/meta/subtasks_flora/chunk-000/file-000.parquet
<root>/keyframe/<dataset_key>/review/<primary_camera>/episode_NNNNNN/flora/*.json
```

Parquet schema 为 `keyframe_subtasks_flora`。**每个数据集汇总为一个文件**，与源数据的 chunk 编号无关。

| 列 | Arrow 类型 | 内容 |
| --- | --- | --- |
| episode_index | int64 | 源 episode ID |
| label | string | 子任务描述 |
| start_frame | int64 | 数值帧起点，包含 |
| subtask_index | int64 | episode 内从 0 开始编号 |
| end_frame | int64 | 数值帧终点，不包含 |

同一数据集内 `(episode_index, subtask_index)` 标识一行；一个 episode 多行是正常分段，汇总器拒绝重复 episode。

`start_frame` 与 `end_frame` 是数值行的 `frame_index`。声明了 `source.time_policy` 时，每个数值行按容差匹配到视频帧，再查询该帧所属的子任务；共享一张图像的数值行全部保留，未匹配行形成空洞。空洞不是错误，`numeric-mapping.json`（位于 review 目录）逐行记录匹配结果；`require_complete_coverage: true` 可把空洞变成失败。

`frame_count_source: container` 时模型读取长度以视频容器为准，允许比计划少一帧；`tail_label_policy: extend_last` 进一步在这一缺帧被容器和侧车共同证实、且此前的数值行全部严格匹配时，把最后一个子任务的标签延续到末尾这一行。推断的帧在 `numeric-mapping.json` 中标记为 `inferred_tail_label`。

实际辅助视角片段较短时，超出部分显示 `VIEW UNAVAILABLE`；`camera-alignment.json` 记录片段范围与缺帧数。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型、参数或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/keyframe tests/dap/test_keyframe_subtasks.py tests/dap/test_keyframe_primary_camera.py tests/dap/test_episode_concurrency.py
```

参数见[节点 YAML](../../../configs/nodes/keyframe.yaml)；实现细节可查看 [分段](flora.py)、[描述](flora_caption.py)、[流水线](flora_pipeline.py)、[数值帧标签](subtasks.py)。
