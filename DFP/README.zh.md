[English](README.md) | [简体中文](README.zh.md)

# Data Filter Pipeline

`dfp` 是面向 **LeRobot v3 数据集**的确定性数据过滤流水线。它读取本地或 S3 上的数据集，按声明的顺序运行成组的 Filter，支持可复现的多进程执行和多机分片，为每个数据集发布一个干净的结果目录：episode 级的去留决策、与训练 horizon 无关的保留帧区间，以及可供复核的审计数据。

仓库不绑定任何数据集。信号列、存储路径和参数都在 YAML 中声明；公共层负责读取、调度、断点恢复和写出结果，各 Filter 负责自己的判断逻辑与输出指标。

- **十个内置 Filter**：覆盖轨迹突变、静止与人体运动裁剪、state/action 对齐、极值、FK 一致性、指令一致性、视频质量、视频与状态一致性和 episode 去重。
- **声明式配置**：run YAML 引用 dataset YAML 与各 Filter 的 YAML，命令行的 dotlist 覆盖最后生效；`dfp inspect` 在运行前打印完全解析后的配置和信号布局。
- **可复现**：数值 Filter 是确定性的，外部 VLM 的响应通过缓存复用；解析后的配置与数据集计数写入产物，重跑时逐字段比对。
- **从单机到集群**：`dfp run --output` 一步写出最终结果；多机按 shard 运行后用 `dfp aggregate` 合并；GPU 上的视频 Filter 用文件队列 `dfp run-files` 断点续跑。
- **只读源数据**：DFP 不修改原始 Parquet 和视频，结果写到独立的输出目录。

## Filter

| Filter | `type` | 做什么 | 判断单元 | 额外依赖 |
| --- | --- | --- | --- | --- |
| [Sudden Change](docs/filters/sudden-change.zh.md) | `SuddenChangeFilter` | 识别不符合局部趋势的孤立突变，只移除命中的帧 | 帧 | — |
| [Motionless Trim](docs/filters/motionless.zh.md) | `MotionlessTrimFilter` | 裁掉 episode 开头和结尾的静止等待帧，再删除 episode 内部较长的静止段 | 帧 | — |
| [Human Motion Trim](docs/filters/human-motion.zh.md) | `HumanMotionTrimFilter` | 按双手运动在 episode 开头定位操作起点，裁掉之前的部分 | 帧 | — |
| [Trend Alignment](docs/filters/trend-alignment.zh.md) | `TrendAlignmentFilter` | 检查 action 与 state 的相关性、时延和运动方向是否一致 | episode | — |
| [Extreme Value](docs/filters/extreme-value.zh.md) | `ExtremeValueFilter` | 用数据集全局 q1/q99 标记每个维度的极值区间 | 帧 | `compute-quantiles` 的统计产物 |
| [FK Consistency](docs/filters/fk-consistency.zh.md) | `FKConsistencyFilter` | 用关节角正运动学得到的末端位姿与记录值比对 | episode | MJCF 模型需 `[mjcf]` |
| [Instruction Consistency](docs/filters/instruction-consistency.zh.md) | `InstructionConsistencyFilter` | 用 VLM 判断首帧画面与任务指令是否一致 | episode | `[diagnostics]`、VLM 服务 |
| [Video Quality](docs/filters/video-quality.zh.md) | `VideoQualityFilter` | 找出黑屏、静止、缺帧和无法解码的视频片段 | 帧 | `[diagnostics]` |
| [Video-State Consistency](docs/filters/video-state-consistency.zh.md) | `VideoStateConsistencyFilter` | 检查机器人模型投影与视频实例分割的重叠是否一致 | episode | `[video-state]`、SAM3 权重 |
| [Episode Similarity](docs/filters/episode-similarity.zh.md) | `EpisodeSimilarityFilter` | 按全局特征找出并去掉重复的 episode | episode | `[similarity]`、`compute-similarity` 的产物 |

Filter 按 group 的声明顺序执行；同一 group 内的 stage 独立评估相同的输入，帧级保留区间在 group 末尾求交。规则见 [Filter 如何组合](docs/filters/index.zh.md)，每个 Filter 的参数、事件和指标见各自的页面。

## 快速开始

需要 Python 3.10 或更高版本。在独立环境中从本目录（`DFP/`）安装，并下载一个官方小数据集：

```bash
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py
```

默认下载 `svla_so101_pickplace` 到当前目录的 `datasets/`。`configs/runs/20260721_so101.yaml` 是与它匹配的配置（六维关节空间的 state/action），其中的 `root_uri` 已经指向该目录，不需要修改。先检查解析结果，再运行：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

`inspect` 只读取 metadata，不运行 Filter；`run` 成功后在标准输出打印 `run complete: outputs/so101/svla_so101_pickplace`。该目录就是最终结果，可以直接分发：

```text
outputs/so101/svla_so101_pickplace/
├── episodes.jsonl   # 每个 episode 的决策、keep_segments 与来源定位
├── events.jsonl     # 完全有序的诊断事件
├── summary.json     # 汇总计数
└── manifest.json    # 解析后的配置、数据集计数与完整性
```

`keep_segments` 是半开的帧区间，与训练 horizon 无关；训练侧结合自己的 prediction horizon、observation history 和 stride 在区间内计算样本起点。

处理自己的数据集时，复制一份 dataset YAML 和 run YAML，填写 `root_uri`、`signals` 与要运行的 Filter。完整流程见[安装与首次运行](docs/getting-started.zh.md)与[端到端示例](docs/tutorial.zh.md)；分片、文件队列和批量处理多个数据集见[运行、分片与聚合](docs/running.zh.md)。

## 文档

用户文档有简体中文和 English 两个版本：在仓库中阅读时用每页顶部的链接切换，在文档站点中用右上角的语言菜单切换。从 [docs/index.md](docs/index.zh.md) 进入。

| 文档 | 内容 |
| --- | --- |
| [安装与首次运行](docs/getting-started.zh.md) | 环境要求、样例数据、第一次运行 |
| [配置一个数据集](docs/configuration.zh.md) / [配置字段](docs/reference/config.zh.md) | 四层 YAML 的合并顺序；全部字段、类型与默认值 |
| [信号预处理](docs/signals.zh.md) | 维度选择、缩放、姿态规范化与 role 推断 |
| [端到端示例](docs/tutorial.zh.md) | 从凭据、统计到多 Filter 运行和产物校验的完整流程 |
| [运行、分片与聚合](docs/running.zh.md) / [文件队列与断点恢复](docs/file-queue.zh.md) | 单机、多 shard、k8s、批量处理数据集集合；GPU 文件队列 |
| [理解输出](docs/outputs.zh.md) / [示例结果](docs/examples.zh.md) | 结果目录的每个文件与字段；合成数据上的判断示例 |
| [Filter 如何组合](docs/filters/index.zh.md) | group 与 stage 的规则、状态优先级、全部十个 Filter 的页面 |
| [全局分位数统计](docs/statistics/quantile-statistics.zh.md) / [Episode 特征与去重](docs/statistics/episode-similarity.zh.md) | 两个统计命令及其产物 |
| [CLI 参考](docs/reference/cli.zh.md) | 全部子命令、参数、输出行与退出码 |
| [FK 诊断视频](docs/diagnostics/fk-video.zh.md) | 为 FK 结果渲染对比视频 |
| [实现新的 Filter](docs/extending/new-filter.zh.md) / [开发与测试](docs/extending/development.zh.md) | 新增 Filter 的步骤；开发环境、测试与文档站点 |
| [Self-host 部署](docs/self-hosting.zh.md) | 文档站点的预览、构建与容器部署 |

本地预览文档站点：

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve
```

## 仓库结构

```text
dfp/            源码：cli、config、LeRobot 读取与信号预处理、filters、runner、collection、statistics、diagnostics、storage
configs/        dataset、filter、run 与 statistics 的配置示例
scripts/        样例数据下载、worklist 拆分等工具，以及文档站点 hook
docs/           用户文档，同时是 MkDocs 站点的源目录（中英双语）
tests/          pytest：unit、integration 与 golden 基准
assets/robots/  机器人模型资产
Dockerfile.docs  compose.docs.yaml  deploy/   文档站点的镜像与部署配置
```

## 环境要求

Python 3.10+。核心依赖只有 NumPy、PyArrow、OmegaConf、boto3/botocore、tqdm 与 packaging。可选功能按需安装：

| extra | 用途 |
| --- | --- |
| `download` | 下载样例数据集 |
| `mjcf` | FK 的 MJCF 机器人模型（MuJoCo） |
| `diagnostics` | 读取视频的 Filter 与 FK 诊断视频（PyAV、Pillow） |
| `video-state` | 视频与状态一致性 Filter（PyTorch、Transformers、trimesh） |
| `similarity` | episode 去重（faiss） |
| `docs` | 文档站点 |
| `dev` | pytest 与 black |

S3 访问读取本地的凭据文件，路径由环境变量 `PETRELOSS_CONF` 指定；凭据不写进 YAML。

## 开发与测试

```bash
python -m pip install -e '.[dev,mjcf,diagnostics,video-state,similarity,download]'
python -m pytest
```

单元测试不需要真实数据、GPU 或网络。输出 schema 的版本约束、golden 基准和文档规则见[开发与测试](docs/extending/development.zh.md)。
