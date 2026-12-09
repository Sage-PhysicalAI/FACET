[English](runtime_dependencies.md) | [简体中文](runtime_dependencies.zh.md)

# 环境、依赖与 release 核验

项目使用一套控制器环境和各节点独立的 Python 环境。全局环境可以是 Conda；模型环境按各节点 README 使用 pyenv。无需额外的环境管理服务。

## 安装顺序

面向用户的分步说明见[安装指南](installation.zh.md)。

1. 从完整源码检出开始，保留 Git submodule 信息；仅安装 wheel 不会带来模型源码、权重或主机工具。
2. 在全局环境安装 `python -m pip install -e '.[controller]'`。该环境负责 Ray、输入计划、存储和发布，不安装模型依赖。
3. 在该环境执行 `python scripts/setup_third_party.py`，再执行 `python scripts/setup_third_party.py --check`。这一步应用并核对仓库已有的正式补丁。
4. 按所需节点 README 创建独立环境，使用该环境的解释器安装对应 requirements 和本项目。不要把其他节点的依赖或整个开发机的 `pip freeze` 混装进去。
5. 准备固定模型版本和所需授权资产。在 environment YAML 中填写解释器路径、代码目录、必要环境变量以及真实的 `identity`。
6. 回到全局环境，先检查环境，再生成小样本计划，最后申请 GPU。

```bash
# 全局环境；替换为实际配置路径。
python scripts/setup_third_party.py --check
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`check_environment.py` 只检查所选节点：实际源码及补丁、解释器、必要库导入、`pip check`、模型和授权文件路径；实例分割和轮廓拟合标定还检查独立 SAM / VLM 子环境。报告保留实际解释器与依赖版本。

计划阶段验证数据选择和源映射，不是模型验证。生成计划后修改执行代码需要重新生成计划。

## 节点安装入口

各节点 README 是环境与模型安装的具体入口；这里仅列出职责，避免把不兼容的栈装进同一个环境。

| 节点 | Python / 安装入口 | 特殊依赖 |
| --- | --- | --- |
| Depth | 3.11；[README](../dap/annotations/depth/README.zh.md) | 固定 DA3 源码、兼容补丁、DA3 权重、12-bit libx265 |
| Normal | 3.10；[README](../dap/annotations/normal/README.zh.md) | 固定 Torch/CUDA、Diffusers、匹配 ABI 的 FlashAttention、FLUX / TransNormal 权重 |
| Edge | 3.10；[README](../dap/annotations/edge/README.zh.md) | SAUGE 源码和三个权重；独立的 Torch / CUDA 栈 |
| Optical Flow | 3.11；[README](../dap/annotations/optical_flow/README.zh.md) | 固定 FreeFlow 源码与本地模型 snapshot |
| DINOv2 / CLIP | 共用 3.11；[DINOv2](../dap/annotations/dinov2/README.zh.md)、[CLIP](../dap/annotations/clip/README.zh.md) | 固定 ml-4m 源码、视觉模型与 VQ 模型；Hub 缓存位置 |
| Instance Segmentation | 3.12；[README](../dap/annotations/instance_segmentation/README.zh.md) | SAM3 正式补丁、SAM 3.1 / Qwen 权重；`SAM3_PY` / `VLM_PY` 指定子环境 |
| Keyframe | 3.12；[README](../dap/annotations/keyframe/README.zh.md) | 至少双卡、完整固定的 Flora 运行源码与模型 |
| Robot Camera Calibration | 3.12；[README](../dap/annotations/robot_camera_calibration/README.zh.md) | 几何环境、SAM 子环境、nvdiffrast 补丁、所用机器人模型的资产；`source_export` 模式不需要 SAM 与拟合 |

主机还需准备 Git、ffmpeg/ffprobe、NVIDIA 驱动，以及编译原生扩展所需工具。Python requirements 不会安装驱动、视频编码器、模型权重或机器人资产。pip 的 CUDA wheel 与驱动、节点 README 列出的编码器版本需分别核对。

## 源码补丁是明确的依赖

`third_party/manifest.json` 固定上游 commit、补丁路径和 SHA-256，`patches/` 保存补丁，`setup_third_party.py` 负责可重复安装与只读核验：

| 源码 | 本项目所需补丁 |
| --- | --- |
| DA3 | 检查 xFormers 扩展是否匹配当前 Torch/Python/CUDA，避免导入不兼容二进制 |
| SAM3 | 支持 grounding batch 参数以及已有的 multiplex/tracking 行为修复 |
| nvdiffrast | 使用 PyTorch 返回的扩展模块，兼容不自动注册模块名的加载行为 |

应用正式补丁后，submodule 的工作区会显示修改；这与“混入未知本地修改”不同。不能为了让 `git status` 干净而清掉这些必要修改后直接运行。清理、重置或重新检出 submodule 后，必须重新执行准备和检查。

`dap run` 在确实需要新推理时、启动 Ray 前核验所选节点的这些源码；模型子进程在导入模型前再次核验。节点参数改写源码位置时（例如标定的 `sam3_root`），该位置同样必须满足固定版本约定。自定义 `ANNO_RESOURCE_ROOT` 必须指向含版本清单和补丁的完整准备目录。

## 哪些包应保留

- 运行直接依赖：由节点代码、实际执行的上游代码和 requirements 共同确认。
- 间接依赖：即使本项目不直接 import，也不能跳过模型库必需的依赖。
- 测试与开发工具：由 `requirements-test.txt` 提供，不进入节点的运行 requirements。

DA3 需要特别区分：当前上游 API 在导入时会连带导入部分导出功能，例如 `pycolmap`、MoviePy、trimesh 和 evo。因此它们不能仅因本项目只输出深度视频就直接删除。

`deployment/*.txt` 是观察到的环境快照，文件头已注明不是 hash lock 或干净安装认证。不要把全部快照包都称为最小依赖，也不要把 `pip check` 通过称为真实推理通过。

## Release 验收

从新的全局环境安装 controller / test 依赖，完成 CPU 回归；然后按节点 README 在独立环境检查依赖与小样本模型执行。至少保留解释器与包版本、源码/补丁身份、模型 revision、有界输入选择、命令和观察结果。

```bash
python -m pip install -e '.[controller,test]'
python -m pip check
python -m pytest -q tests
git diff --check
```

测试依赖只安装到测试环境。普通 CPU 测试不要求 GPU、生产数据或模型下载；真实模型与 Ray 集成验证另行显式执行。缺少模型或硬件时应记录未验证范围；失败和 OOM 不能记作通过。
