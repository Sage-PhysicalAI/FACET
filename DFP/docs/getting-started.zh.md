[English](getting-started.md) | [简体中文](getting-started.zh.md)

# 安装与首次运行

本页完成一条最短路径：安装 DFP、检查配置、一步跑出最终产物。

## 环境要求

- Python 3.10 或更高版本；
- 一个 LeRobot V3 数据集；
- 数据集所在的本地目录，或 S3 路径（写法见[配置一个数据集](configuration.zh.md)）。访问 S3 时，凭据来自一份 INI 格式的 **S3 凭据文件**，它的路径由环境变量 `PETRELOSS_CONF` 指定，默认是 `~/.petreloss.conf`；DFP 不使用 AWS 凭据链。

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DFP
python -m pip install -e .
```

开发和测试环境：

```bash
python -m pip install -e '.[dev]'
```

FK 一致性过滤只有在使用 MJCF 机器人模型时才需要 MuJoCo，它是可选依赖。缺少它时相关测试自动跳过，URDF 模型不受影响：

```bash
python -m pip install -e '.[dev,mjcf]'
```

仓库注册了十个内置 Filter。Sudden Change、Motionless Trim、Trend Alignment、Human Motion Trim、Extreme Value 只需要核心依赖，FK Consistency 在使用 URDF 模型时也一样。其余 Filter 需要的可选依赖如下：

| Filter | 可选依赖 | 说明 |
| --- | --- | --- |
| Video Quality | `diagnostics` | 解码视频帧，检测黑帧、缺帧与静止候选 |
| Instruction Consistency | `diagnostics` | 读取首帧并交给外部 VLM 服务，判断画面与指令是否冲突 |
| Video-State Consistency | `video-state` | 在 `diagnostics` 的依赖之外还需要 PyTorch 等包，用于机器人投影与 SAM3 分割 |
| Episode Similarity | 无 | 只读取 `dfp compute-similarity` 的产物；该命令默认使用 FAISS，需要 `similarity`（`backend: exact` 不需要） |

```bash
python -m pip install -e '.[diagnostics]'   # Video Quality、Instruction Consistency
python -m pip install -e '.[video-state]'   # Video-State Consistency
python -m pip install -e '.[similarity]'    # dfp compute-similarity 的默认后端
```

从安装到检查产物的完整流程见[端到端示例](tutorial.zh.md)。

## 准备数据

已有 LeRobot V3 数据集时，只需确认目录至少包含：

```text
my_dataset/
├── meta/
│   ├── info.json
│   └── episodes/**/*.parquet
└── data/**/*.parquet
```

也可以下载一个公开的小数据集用于 smoke test：

```bash
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py   # 默认下载到当前目录的 datasets/
```

脚本按固定顺序尝试几个公开的 LeRobot 数据集仓库，下载第一个同时满足两个条件的仓库：带有 `meta/info.json`，且 `codebase_version` 的主版本为 3。它只下载 `meta/*` 与 `data/*`，存到 `<dest>/<仓库名>`，并在 `<dest>` 下写出 `dfp_sample_manifest.json`，其中记录选中的 `repo_id` 和本地目录 `path`。想跳过候选列表时，用 `--repo-id` 指定仓库，例如 `--repo-id lerobot/svla_so101_pickplace`。目标目录无法创建时（例如没有写权限），脚本直接报错退出，不会开始下载。某个候选下载失败（网络错误等）时，脚本向 stderr 打印一行 `<repo>: <错误>` 并尝试下一个；全部失败时向 stderr 输出 `no v3 candidate dataset available`，退出码为 1。

`--dest` 省略时使用环境变量 `DFP_DATA_ROOT`；该变量未设置时，默认是当前目录下的 `datasets/`（仓库的 `.gitignore` 已忽略该目录）。从仓库根目录执行时不需要任何参数。integration 测试也从同一位置读取 `dfp_sample_manifest.json`，据此定位样例数据。

DFP 要求 `meta/info.json` 中的 `codebase_version` 解析后的主版本号为 `3`。判定方式与
LeRobot 上游一致（`packaging.version.parse` 后只比较主版本），因此 `v3.0`、`3.0`、`v3`、
`V3.0` 等价，`v2.1`、`v4.0` 和无法解析的值一律拒绝。

不含媒体类 Filter（Video Quality、Instruction Consistency、Video-State Consistency）时，数据集不需要视频目录，上面的脚本也不下载视频。pipeline 中含有这些 Filter 时，数据集必须带有视频文件，它们的位置由 `meta/info.json` 的 `video_path` 模板决定。

## 选择运行配置

仓库提供一套可以直接运行的示例，由两个文件组成：

- `configs/runs/20260721_so101.yaml`：六维关节空间的 run YAML，在一个 group 中配置 Motionless Trim、Sudden Change 与 Trend Alignment 三个 stage；
- `configs/datasets/svla_so101_pickplace.yaml`：与它配套的 dataset YAML。信号布局对应公开样例数据集 `lerobot/svla_so101_pickplace`：`observation.state` 与 `action` 都是六维，没有姿态分量，因此没有 orientation group。

仓库里还有一个 `configs/runs/example_synth.yaml`，是七维合成数据的示例：第 3–5 维是 RPY 姿态，会由 RPY 转成连续旋转向量。它描述的是测试套件合成 fixture 的数据布局；这份合成数据集不随仓库发布，也无法下载，所以该文件只用来说明配置结构，不能直接运行。

`configs/datasets/svla_so101_pickplace.yaml` 中的 `root_uri` 已经是 `datasets/svla_so101_pickplace`，与默认下载目录一致，所以按上面的命令从仓库根目录执行时不需要修改；数据放在别处时，把 `root_uri` 改成实际目录，或者像下面那样在命令行覆盖。run YAML 里的 `output_root` 字段是必填项，但实际产物写到哪里由下面 `dfp run` 的 `--output`/`--work` 决定。然后检查解析结果：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
```

不想修改 YAML 时，可以在命令末尾用 dotlist 覆盖。dotlist 是命令行末尾的 `a.b=value` 形式参数，应用在所有 YAML 层之后：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml \
  dataset.root_uri=/path/to/datasets/svla_so101_pickplace
```

输出会列出 episode 数量、FPS、每个信号的最终维度名和推断角色，以及每个 Filter 合并后的完整配置。`inspect` 不打印 `partition`、`executor`、`min_slice_frames` 与 `output_root`，也不检查分片参数。

检查一个具体 episode 的读取结果：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml --episode 0
```

`--episode` 的取值是数据集中实际存在的 `episode_index`。给出不存在的 index 时，`inspect` 在打印完配置后以一行 `error: `（错误信息为空）结束，退出码为 1。

!!! warning "先 inspect，再 run"

    Filter 配置中的 `dims` 使用的是**预处理后的最终维度索引**。姿态规范化可能把四维 quaternion 变成三维 rotvec，所以不要直接照搬原始 feature 索引。

## 运行过滤

单机、单 shard 时 `dfp run --output` 一步到位，不需要单独的 `aggregate` 调用：

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs
```

`--output` 要求 run YAML 的 `partition.num_shards` 为 1。成功后 stdout 打印：

```text
run complete: /path/to/outputs/<dataset>
```

`/path/to/outputs/<dataset>/` 就是最终产物：`episodes.jsonl`、`events.jsonl`、`summary.json`、
`manifest.json` 四个文件，可以直接打包分发。多机分片场景改用 `--work` 加 `dfp aggregate`，
见[运行、分片与聚合](running.zh.md)。

### 退出码与重复执行

`dfp run`、`dfp inspect` 与 `dfp aggregate` 共用下面的退出码；其余命令以及被信号中断时的退出码见 [CLI 参考](reference/cli.zh.md)：

| 退出码 | 含义 | 输出 |
| --- | --- | --- |
| `0` | 成功；目标已是最新而跳过时也是 `0` | stdout 打印 `run complete: <输出目录>`；跳过时先打印 `results already up to date, skipping: <输出目录>` |
| `1` | 运行错误 | stderr 打印 `error: <脱敏后的错误信息>` |
| `2` | 命令行用法错误，例如 `--episode abc` | stderr 打印 argparse 的用法提示 |

目标目录已有产物时，DFP 先比对配置、数据集计数与 schema 版本：一致就跳过；不一致时报错并指出具体字段，最后提示 `use a different target path, or pass --force to overwrite`。`--force` 无条件覆盖：

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs --force
```

可选 FK 清洗需要先为目标机器人准备本地 URDF、joint/EE signals 和映射配置。启用时在 run YAML 的 `pipeline` 末尾追加一个 group：

```yaml
pipeline:
  # ... 已有 group
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.example.yaml
```

不声明该 group 时不会执行 FK。`configs/filters/fk_consistency.example.yaml` 是需要按
目标机器人填写的模板（模型路径、joint 映射、EE link 等），不能直接照抄运行；填好后
建议另存为自己的文件名再在 `config:` 里引用。

随后查看概要：

```bash
cat /path/to/outputs/<dataset>/summary.json
```

`episodes.jsonl` 中的 `keep_segments` 是最终过滤契约。DFP 不计算训练样本
起点；训练仓库应结合自己的 prediction horizon、observation history 和
stride，在每个 kept segment 内独立生成可采样起点。

## 临时覆盖参数

命令末尾支持 OmegaConf dotlist。覆盖应用在所有 YAML 层之后：

```bash
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs \
  pipeline.trend_alignment.threshold=0.72 \
  pipeline.motionless.pre_roll=4
```

`pipeline.<stage>.<parameter>` 是受支持的 Filter 覆盖形式；通过 dotlist 改写 group 的顺序或成员不受支持。完整的路由规则见[配置一个数据集](configuration.zh.md)。

常用覆盖：

```bash
# 使用进程池
dfp run --config CONFIG --output OUT --executor pool --workers 8

# 两个 shard 中的第一个（分片模式用 --work，不是 --output）
dfp run --config CONFIG --work WORK partition.num_shards=2 --shard-index 0

# 打印经过脱敏的 traceback
dfp --debug run --config CONFIG --output OUT
```

下一步：了解[配置如何分层](configuration.zh.md)，或直接阅读[Filter 如何组合](filters/index.zh.md)。
