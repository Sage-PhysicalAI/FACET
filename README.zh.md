[English](README.md) | [简体中文](README.zh.md)


<div align="center">
  <h1>FACET</h1>
  <p><b>An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation</b></p>
  <p>
    <a href="https://arxiv.org/abs/2612.08839"><img alt="论文" src="https://img.shields.io/badge/Paper-B31B1B"></a>
    <a href="https://sage-physicalai.github.io/FACET-HOMEPAGE/"><img alt="主页" src="https://img.shields.io/badge/Homepage-1F64C8"></a>
    <a href="https://huggingface.co/datasets/InternRobotics/FACET"><img alt="数据集" src="https://img.shields.io/badge/Dataset-0E7490"></a>
  </p>
</div>

![FACET 在真实和仿真机器人数据上的标注模态](assets/figure1.png)

<p align="center"><i>论文 Figure 1：源观测与标注模态示意，虚线框表示被过滤的样本。</i></p>

FACET 是一个用于准备 **LeRobot v3** 机器人数据集的组合式工具包。它把数据准备拆成两条互相独立的流水线，两者都直接作用于未改动的原始记录：**DFP**（Data Filter Pipeline）判断哪些 episode 和帧值得用于训练；**DAP**（Data Annotation Pipeline）生成与源视频逐帧对应的多模态标注。

## 亮点

- **声明式配置，易于扩展。** 数据集、方法参数和执行设置都用 YAML 声明；每个标注节点运行在自己的模型环境里，依赖冲突的模型可以放进同一套流程。
- **从单机到集群。** DFP 可以在单机并行执行，也可以在多机分片后聚合；DAP 从单卡试跑扩展到多机 Ray 集群，并能在中断后从断点续跑。
- **过滤与标注相互独立。** DFP 和 DAP 没有代码依赖，可以单独安装和使用：收紧筛选规则时不必重新生成标注，新增监督模态时也不必重跑质量检查。
- **与源数据对齐。** 所有输出都与源 episode、帧一一对应，过滤结果和标注可以单独更新、复用并组合成训练视图，无需重建数据集。
- **不改动源数据。** 两条流水线都只读取原始 Parquet 和视频，所有结果写到独立的输出目录，源数据集既不修改也不重建。

## 两条流水线一览

两条流水线都从本地磁盘或 S3 读取 LeRobot v3 数据集。

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | **DFP** · [Data Filter Pipeline](DFP/README.zh.md) | **DAP** · [Data Annotation Pipeline](DAP/README.zh.md) |
| --- | --- | --- |
| 做什么 | 按规则判断每个 episode、每一帧是否保留 | 为每个 episode 计算 10 类标注 |
| 能力 | **10 个 Filter**：轨迹突变、静止裁剪、人体运动裁剪、state/action 对齐、极值、FK 一致性、指令一致性、视频质量、视频与状态一致性、episode 去重 | **10 类标注产品**：深度、表面法线、光流、边缘、DINOv2 与 CLIP 的特征和离散 token、实例分割与跟踪、子任务分段、相机位姿、末端执行器轨迹 |
| 输出 | 每个数据集一个结果目录：`episodes.jsonl`（去留决策与保留帧区间）、`events.jsonl`、`summary.json`、`manifest.json` | 每个节点每种数据一个发布目录：标注视频或 Parquet，与源 episode、帧一一对应 |
| 环境 | 一个 Python 3.10+ 环境；视频类 Filter 需要 GPU | 一个 Python 3.12 控制器环境，外加每个节点各自的模型环境；需要 GPU |
| 扩展 | 单机一步出结果；多机分片后聚合；GPU 文件队列断点续跑 | 单机 Ray 试跑；多机 Ray 集群；中断后按计划续跑 |

## 快速开始

DFP 和 DAP 各自独立安装，命令都在各自的目录下执行；子项目文档中所说的"仓库根目录"指的就是 `DFP/` 或 `DAP/`，不是 `FACET/`。下面是得到第一份结果的最短路径，完整流程见两条流水线各自的 README。

### DFP

需要 Python 3.10 或更高版本。示例配置在一个小型的官方数据集上运行三个数值类 Filter，不需要 GPU：

```bash
cd DFP
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py          # 默认下载到 DFP/datasets/
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

成功后标准输出打印 `run complete: outputs/so101/svla_so101_pickplace`，该目录就是最终结果。

### DAP

在一个独立的 Python 3.12 环境中安装。控制器环境只负责调度：

```bash
cd DAP
python -m pip install -e '.[controller]'
python -m dap.cli list                              # 列出 9 个标注节点
```

每个节点需要单独准备自己的模型环境和权重。[DAP README](DAP/README.zh.md) 以 depth 节点为例，走通了从配置模板到 `plan` 和 `run` 的完整过程。

## 组合使用

两条流水线通过 LeRobot v3 的数据格式衔接，也可以前后衔接：先过滤，再只标注保留下来的部分。

1. 运行 DFP，`episodes.jsonl` 中得到每个 episode 的 `status`（`kept`、`filtered` 或 `failed`）和保留帧区间 `keep_segments`。
2. 把 `status` 为 `kept` 的 episode 序号写进 DAP dataset YAML 的选择范围，让 DAP 只标注这些 episode：

   ```yaml
   selection:
     episodes: [0, 3, 7]   # 来自 DFP episodes.jsonl 中 status 为 kept 的 episode_index
   ```

3. 正常执行 `dap plan` 和 `dap run`。

## 文档

两条流水线各有一套文档，提供 English 和简体中文两个版本；用每页顶部的链接切换。

| 文档 | 内容 |
| --- | --- |
| [DFP 文档](DFP/docs/index.zh.md) | 安装与首次运行、配置、运行与分片、理解输出、10 个 Filter、CLI 参考 |
| [DAP 文档](DAP/docs/README.zh.md) | 快速开始、安装、端到端教程、配置、CLI 参考、输出契约、部署与运维 |

新增 Filter 或标注节点、运行测试，见 [DFP 开发与测试](DFP/docs/extending/development.zh.md)和 [DAP 开发指南](DAP/docs/development.zh.md)。

## 许可证与引用

FACET 自有代码采用 [CC BY-NC-SA 4.0](LICENSE) 许可证。如果你在研究中使用了 FACET，请引用[技术报告](https://arxiv.org/abs/2612.08839)。

商业使用需另行取得维护者的授权。FACET 依赖的第三方组件和模型各自保留自己的许可证，其中若干仅限非商用；完整的组件清单、各自的许可证以及能否商用，见 [THIRD_PARTY_LICENSES.zh.md](THIRD_PARTY_LICENSES.zh.md)。

```bibtex
@article{FACET,
    title={{FACET}: An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation},
    author={Yu Liu and Feng Jiang and Zhengbang Zhu and Yufei Xue and Yiming Sun and Yue Xin and Yang Tang and Zhe Cao and Zizun Li and Yingxian Xu and Tao Lu and Haoyu Guo and Weinan Zhang and Ming Zhou},
    journal={arXiv preprint arXiv:2612.08839},
    year={2026},
}
```
