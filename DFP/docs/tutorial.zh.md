[English](tutorial.md) | [简体中文](tutorial.zh.md)

# 端到端示例

本页走完一次完整流程：安装环境、准备数据、检查输入、计算分位数并固定摘要、执行过滤、验证产物。
前半部分只需要一个公开的样例数据集；分位数、极值、视频类 Filter 和 FK 需要你自己的数据集，这些步骤
给出带占位符的 YAML，把标有"必填"的字段换成你的实际值即可。

先约定几个术语。数据集由一个个 **episode** 组成。DFP 对每个 episode 运行一组 **Filter**（过滤器）；
Filter 按 **group** 依次执行，group 里的每个 Filter 叫一个 **stage**，stage 实际处理的那段帧区间叫
**slice**。过滤结果是每个 episode 的 `keep_segments`，即保留下来的半开帧区间 `[start, end)`。
全部产物的字段含义见[理解输出](outputs.zh.md)。

## 1. 环境与安装

使用 Linux 或 macOS，Python 3.10 或更高版本。建议为 DFP 单独建一个虚拟环境，下面以 Python 3.12
为例。不要把别处建好的虚拟环境复制过来，也不要把项目依赖装进系统 Python 或 Conda 的 base 环境。

DFP 是命令行批处理工具，运行时不需要启动任何服务。从仓库根目录执行：

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[download,mjcf,diagnostics]'
python -m pip check
dfp --help
```

三个可选依赖组各自的作用：

| 依赖组 | 内容 | 什么时候需要 |
| --- | --- | --- |
| `download` | `huggingface_hub` | 第 2 步下载样例数据集 |
| `mjcf` | MuJoCo | FK 一致性 Filter 使用 MJCF 机器人模型时 |
| `diagnostics` | PyAV（视频解码与编码）和 Pillow（绘制） | 视频质量、指令一致性、视频状态一致性 Filter，以及 `dfp diagnose-fk` |

只装核心依赖也能运行纯数值的 Filter。视频相关依赖是懒加载的，没有安装时其它命令照常工作。视频状态一致性
Filter 另需 `video-state` 依赖组（SAM3 分割模型推理），见
[视频状态一致性](filters/video-state-consistency.zh.md)。PyAV 的官方 wheel 通常自带所需的 FFmpeg 库；平台
只能从源码安装时，先按 PyAV 的构建要求准备 FFmpeg 开发库。

开发测试与文档预览另需可选工具：

```bash
python -m pip install -e '.[dev,docs,mjcf,diagnostics]'
python -m pytest
python -m mkdocs build --strict
# 在本机预览文档站点
python -m mkdocs serve --dev-addr 127.0.0.1:8000
```

## 2. 准备样例数据集

已经有 LeRobot V3 数据集时可以跳过本步。没有的话，仓库附带一个下载官方小数据集的脚本：

```bash
python scripts/download_sample_dataset.py   # 默认下载到当前目录的 datasets/
```

脚本按固定顺序尝试几个官方数据集（`lerobot/svla_so101_pickplace`、`lerobot/record-test-so101`、
`lerobot/pusht`），只下载带 `meta/info.json` 且 `codebase_version` 为 v3 的第一个，写入
`datasets/<数据集名>/`（`--dest` 指定其他目录）。它只下载 `meta/*` 和 `data/*`，不下载视频，所以样例只能用来运行纯数值
的 Filter。`--dest` 省略时取环境变量 `DFP_DATA_ROOT`，未设置时为当前目录下的 `datasets/`，与示例配置中的
`root_uri` 一致，因此从仓库根目录执行时不需要修改配置。下载需要能访问
Hugging Face Hub；全部候选都不可用时脚本以退出码 1 结束。

用下面的命令确认实际下载的是哪一个数据集：

```bash
cat datasets/dfp_sample_manifest.json
```

本页接下来的步骤以 `svla_so101_pickplace` 为例。它的 `state` 与 `action` 都是六维关节空间信号：五个
关节加一个夹爪，没有姿态分量。如果 manifest 显示下载的是后两个候选，它们的数据布局未必与这份配置一致，
此时请直接按第 6 步为自己的数据集写配置。

`configs/datasets/svla_so101_pickplace.yaml` 中的 `root_uri` 默认指向下载目录，不需要修改：

```yaml
root_uri: datasets/svla_so101_pickplace
```

数据放在别处时，把它改成实际目录。

## 3. 凭据文件（仅对象存储数据集需要）

本地数据集（包括上一步的样例）不需要凭据，可以直接跳到第 4 步。

读取 S3 或兼容对象存储上的数据集时，DFP 只从一份 INI 格式的 **S3 凭据文件** 读取 access key、secret
和 endpoint。它的默认路径是 `~/.petreloss.conf`，也可以用环境变量 `PETRELOSS_CONF` 指向另一个文件。
凭据不要写进 YAML、源码或提交记录。

```ini title="S3 凭据文件"
[mys3]
access_key = YOUR_S3_ACCESS_KEY
secret_key = YOUR_S3_SECRET_KEY
host_base = https://s3-endpoint.example.com
verify_ssl = true

[vlm]
deep_infer_api_key = YOUR_VLM_API_KEY
deep_infer_host = https://your-vlm-endpoint.example.com
```

- 方括号里的 `mys3` 是一个 section。数据集的 `root_uri` 写成 `mys3:s3://your-bucket/prefix` 时，`mys3:`
  前缀表示使用文件的 `[mys3]` 这一块；省略前缀（写作 `s3://your-bucket/prefix`）时使用文件的 `DEFAULT`
  段。section 名随你取，只要和 `root_uri` 的前缀一致。
- `host_base`（或 `endpoint`）是对象存储的服务地址。没写协议时按 `https://` 连接；只有服务本身只提供
  HTTP 时才写成 `http://...`。`verify_ssl` 控制 HTTPS 证书校验，默认 `true`。
- INI 的值不加引号。
- `[vlm]` 只在启用指令一致性 Filter（`InstructionConsistencyFilter`，第 6 步）时需要。它把每个 episode
  的首帧和任务文本发给一个远端 VLM（视觉语言模型）服务。`deep_infer_host` 必须是 `https://` 地址；API
  key 不要加 `Bearer` 前缀，DFP 发请求时自己加。
- 读取数据集只需要目标前缀的读取和列举权限。

```bash
# 使用默认路径以外的凭据文件
export PETRELOSS_CONF=/path/to/dfp-credentials.conf
chmod 600 /path/to/dfp-credentials.conf
```

## 4. 理解配置

DFP 的配置分三层：`configs/filters/` 是 Filter 的算法默认值，`configs/datasets/` 描述数据在哪里、
各列信号是什么含义，`configs/runs/` 描述一次运行用哪些 stage、怎样分片。三层如何合并见
[配置一个数据集](configuration.zh.md)。

样例只需要两个现成的文件，都不需要修改：

| 文件 | 内容 |
| --- | --- |
| `configs/datasets/svla_so101_pickplace.yaml` | 数据根目录、两个信号 `state` 和 `action` 的映射，以及各 stage 专属的覆盖参数 |
| `configs/runs/20260721_so101.yaml` | 同一个 group（`default`）里的三个 stage：`motionless`、`sudden_change`、`trend_alignment` |

在为自己的数据集写配置之前，先理解三个贯穿全程的约定。

**统计和过滤共用一份 dataset YAML。** 极值过滤的阈值来自全数据集的分位数统计，统计与过滤读的是同一份
信号映射和转换规则。修改映射后必须重新计算统计，否则 Filter 会在配置解析阶段报错。

**检查类 stage 放在同一个 group。** 同一 group 里的每个 stage 独立评估同一批输入 slices，各 stage 的
帧级保留区间在 group 结束时才求交，所以某个 stage 的裁剪不会改变另一个 stage 看到的证据。只有确实需要
"先裁剪、再检查"时，才把裁剪 stage 单独放进更早的 group。group 的顺序是行为语义，详见
[Filters 如何组合](filters/index.zh.md)。

**`report_only` 只影响删不删帧，失败仍然是失败。** 视频质量和指令一致性 Filter 的 `report_only: true`
表示只写出事件、不因质量判定删除帧。网络错误或执行失败不会被当成质量结论，也不会被当成通过：对应的
slice 记为 `failed`，episode 记为 `failed`，其它 episode 继续处理。

阈值没有通用值，要结合对产物事件的抽查来调整。

## 5. 先检查真实输入

运行任何 Filter 之前，先确认 DFP 看到的数据和你预期的一致。`dfp inspect` 解析配置、打开数据集，打印
episode 数量、FPS、每个信号最终的维度名和角色，以及每个 stage 的完整配置：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp inspect --config configs/runs/20260721_so101.yaml --episode 0
```

第二条额外读取 episode 0，打印每个信号的形状和有效维度。

`inspect` 的输出回答两个最容易出错的问题。其一，`dims` 一类参数使用的是预处理之后的**最终维度下标**，
不是原始列下标。其二，角色（role）默认由维度名推断，推断结果会一并列出。配置出错时 `inspect` 直接
报错并以退出码 1 结束，例如信号引用了数据集里不存在的列。

想直接看数据集自身的声明，可以用几行 Python 读取 `meta/info.json`。这一步不调用任何模型，也不下载视频：

```bash
python - <<'PY'
from pathlib import Path
from dfp.config.source import load_yaml
from dfp.storage import open_storage

cfg = load_yaml(Path('configs/datasets/svla_so101_pickplace.yaml'))
info = open_storage(cfg['root_uri']).get_json('meta/info.json')
for key in ('codebase_version', 'total_episodes', 'total_frames', 'fps'):
    print(key, info.get(key))
for key, spec in info['features'].items():
    if key in ('observation.state', 'action') or key.startswith('observation.images.'):
        print(key, spec.get('shape'), spec.get('dtype'))
PY
```

`codebase_version` 的主版本必须是 3。视频目录可以不存在，纯数值的 Filter 不读视频。

## 6. 为自己的数据集准备配置

样例只有六维关节信号、没有视频文件，运行不了极值、视频类和 FK stage。这些 stage 需要你为自己的数据集
准备配置。下面以一个带顶部相机的单臂数据集为例：`observation.state` 的索引 0–6 是 6 个关节位置和夹爪
位置（下标从 0 开始），索引 7–9 是末端执行器（EE）位置的 XYZ，索引 10–12 是 EE 的 roll、pitch、yaw；`action` 采用相同
布局。带"必填"注释的字段必须按你的实际情况修改。

### Dataset YAML

```yaml title="configs/datasets/my_dataset.yaml"
name: my_dataset                                    # 必填：也是产物目录 OUT/ 下的名字
root_uri: /path/to/datasets/my_dataset              # 必填：本地目录，或 mys3:s3://your-bucket/prefix
duplicate_episode_policy: error
review_video_key: observation.images.top            # 复核相机；必须是 meta/info.json 里声明的视频 feature

signals:
  joint_position:
    source_key: observation.state                   # 必填：meta/info.json 里的 feature 名
    include_dims: [0, 1, 2, 3, 4, 5]                # 必填：这段信号包含的原始维度下标
    dim_names: [joint1, joint2, joint3, joint4, joint5, joint6]
    roles: [joint, joint, joint, joint, joint, joint]
  gripper_position:
    source_key: observation.state
    include_dims: [6]
    dim_names: [gripper]
    roles: [gripper]
  ee_position:
    source_key: observation.state
    include_dims: [7, 8, 9]
    dim_names: [ee.x, ee.y, ee.z]
    roles: [ee_pos, ee_pos, ee_pos]
  ee_pose:                                         # 只供 FK 一致性 Filter 使用
    source_key: observation.state
    include_dims: [7, 8, 9, 10, 11, 12]
    dim_names: [ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw]
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        output_name: ee.orientation
  action_joint_position:
    source_key: action
    include_dims: [0, 1, 2, 3, 4, 5]
    dim_names: [joint1, joint2, joint3, joint4, joint5, joint6]
    roles: [joint, joint, joint, joint, joint, joint]
  action_gripper_position:
    source_key: action
    include_dims: [6]
    dim_names: [gripper]
    roles: [gripper]
  action_ee_position:
    source_key: action
    include_dims: [7, 8, 9]
    dim_names: [ee.x, ee.y, ee.z]
    roles: [ee_pos, ee_pos, ee_pos]
```

- **信号（signal）** 是 dataset YAML 给一段原始维度起的名字。Filter 参数和统计配置都用这个名字引用数据。
  `include_dims` 可以从同一个 feature 里挑出不连续的维度，多个信号也可以来自同一个 feature。
- `roles` 明确声明每一维的角色，例如 `joint`、`gripper`、`ee_pos`。省略时 DFP 按维度名推断：名字里含
  `gripper` 的是夹爪，含 `joint` 或 `.pos` 的是关节，以 `.x`、`.y`、`.z` 结尾的是 EE 位置。夹爪不参与
  分位数统计，所以角色必须正确。维度选择与姿态规范化见[信号预处理](signals.zh.md)。
- `review_video_key` 指定复核相机，事件的 `video_key` 和 episode 的 `video_segments` 都从这一路视频定位。
  省略时，只有运行配置里恰好只有一个视频视角、或数据集只声明一个视频视角，才自动选用它；有歧义时视频
  定位留空，原因写在 episode 的 `video_error` 里。
- `ee_pose` 里的 `orientation` 组把三个姿态维度规范化成连续的旋转向量，供 FK 一致性 Filter 使用。
  `dims` 是这段信号内部的相对下标。

### Run YAML

```yaml title="configs/runs/my_dataset.yaml"
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs                   # 必填；dfp run 实际写入的目录由 --output 或 --work 决定
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}

pipeline:
  - group: quality
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
        overrides:
          inputs:
            score: [joint_position, gripper_position]
            diagnostic: [ee_position, action_joint_position, action_gripper_position, action_ee_position]
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
        overrides:
          inputs: [joint_position, gripper_position, ee_position, action_joint_position, action_gripper_position, action_ee_position]
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
        overrides:
          comparisons:
            - name: joint
              state_signal: joint_position
              action_signal: action_joint_position
              dims: [0, 1, 2, 3, 4, 5]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: [0, 1, 2, 3, 4, 5]
              optional_dims: []
              skip_dims: []
              gripper_dims: []
            - name: gripper
              state_signal: gripper_position
              action_signal: action_gripper_position
              dims: [0]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: []
              optional_dims: [0]
              skip_dims: []
              gripper_dims: [0]
            - name: ee
              state_signal: ee_position
              action_signal: action_ee_position
              dims: [0, 1, 2]
              action_semantics: absolute
              action_timing: leads_state
              mandatory_dims: [0, 1, 2]
              optional_dims: []
              skip_dims: []
              gripper_dims: []
      extreme_value:
        type: ExtremeValueFilter
        config: ../filters/extreme_value.yaml
        overrides:
          statistics_uri: /path/to/statistics/q1_q99.json   # 第 7 步的产物
          statistics_sha256: ''                             # 故意留空，运行时通过 dotlist 传入
      video_quality:
        type: VideoQualityFilter
        config: ../filters/video_quality.yaml
        overrides:
          video_keys: [observation.images.top]
          cache_dir: /path/to/cache/media
          motion_signals: [joint_position, gripper_position, action_joint_position, action_gripper_position]
      instruction_consistency:
        type: InstructionConsistencyFilter
        config: ../filters/instruction_consistency.yaml
        overrides:
          video_keys: [observation.images.top]
          cache_dir: /path/to/cache/media
min_slice_frames: 1
```

每个 stage 检查什么：

| stage | Filter | 检查内容 |
| --- | --- | --- |
| `motionless` | `MotionlessTrimFilter` | 裁掉 episode 首尾的静止等待，再删除中间较长的静止段 |
| `sudden_change` | `SuddenChangeFilter` | 删除出现突变的帧：残差超限，且加速度差分或 jerk 差分超限 |
| `trend_alignment` | `TrendAlignmentFilter` | 逐个 comparison 检查 action 与 state 是否对齐、action 是否领先于 state |
| `extreme_value` | `ExtremeValueFilter` | 删除超出全数据集 q1/q99 允许范围的帧 |
| `video_quality` | `VideoQualityFilter` | 黑帧、缺失或无法解码的区间、边界处的静止候选；`report_only: true` |
| `instruction_consistency` | `InstructionConsistencyFilter` | 首帧场景与任务文本是否矛盾；`report_only: true` |

写这份 YAML 时注意四点：

- `comparisons` 里的 `dims` 是信号内部的最终维度下标。每个 comparison 的 `mandatory_dims`、
  `optional_dims` 和 `skip_dims` 必须互不重叠，并且合起来正好等于 `dims`。
- `extreme_value` 的 `statistics_sha256` 留空时，`inspect` 和 `run` 在配置解析阶段报错
  `statistics_uri and pinned statistics_sha256 are required`。这是有意的：防止引用到没有经过确认的统计文件。
- pipeline 里声明了 `instruction_consistency` 时，`inspect` 和 `run` 在解析配置时就需要凭据文件里的
  `[vlm]` 一节。每个 Filter 的全部参数见对应的 Filter 页面，从[Filters 如何组合](filters/index.zh.md)进入。
- 视频质量和指令一致性会下载并解码视频。媒体对象缓存默认上限 20 GiB（`cache_max_bytes`），视频特征
  缓存和 VLM 响应缓存另外占空间。

FK 一致性（`FKConsistencyFilter`）比较数据里记录的 EE 位姿与由关节位置正解出来的位姿。它需要目标机器人
的模型（URDF 或 MJCF）和 joint/EE 映射，把 `configs/filters/fk_consistency.example.yaml` 复制一份按你的
机器人填好后，作为最后一个 group 追加：

```yaml
pipeline:
  # ... 已有的 group
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.yaml
```

参数含义见[FK 一致性](filters/fk-consistency.zh.md)，诊断视频见[FK 诊断视频](diagnostics/fk-video.zh.md)。

## 7. 全量计算分位数并固定摘要

极值过滤把每个维度与全数据集的 q1/q99 区间比较。分位数（quantile）是把所有帧的取值排序后位于 1% 和
99% 位置的值。统计必须覆盖你打算过滤的**全部**数据，并且先于过滤完成；算好后再把文件的摘要固定进配置。

统计、过滤和输出各自用独立的目录。本页统一使用绝对路径：YAML 里的相对路径是相对于该 YAML 文件所在
目录解析的，用绝对路径可以避免工作目录带来的歧义。

```yaml title="configs/statistics/my_dataset.yaml"
dataset_name: my_dataset                         # 必填：记录在产物里，并参与 fingerprint
dataset: ../datasets/my_dataset.yaml             # 必填：与过滤使用同一份 dataset YAML
worklist: null                                   # 数据分散在多个根目录时改为 worklist 路径
output_uri: /path/to/statistics/q1_q99.json      # 必填：本地产物路径，或 mys3:s3://your-bucket/prefix/q1_q99.json
grouping:
  mode: single
expected_rows: 2000000                           # 预计总帧数，决定每列的候选容量；按你的数据规模填写
tail_fraction: 0.02
batch_size: 65536
cache_dir: /path/to/cache/statistics
cache_max_bytes: 21474836480
columns:                                         # 必填：参与统计的信号及其维度下标
  joint_position: [0, 1, 2, 3, 4, 5]
  ee_position: [0, 1, 2]
  action_joint_position: [0, 1, 2, 3, 4, 5]
  action_ee_position: [0, 1, 2]
```

`columns` 的下标是信号内部的维度下标，不是原始列号。夹爪不参与统计：统计任务会拒绝角色为 `gripper`
的维度。

```bash
set -o pipefail
mkdir -p /path/to/statistics
dfp compute-quantiles --config configs/statistics/my_dataset.yaml \
  2>&1 | tee /path/to/statistics/statistics.log
```

`set -o pipefail` 保证 `tee` 不会掩盖 `dfp` 的失败。统计任务扫描输入范围内的全部 episode，不调用 VLM，
也不读视频。每扫完一个根目录，stdout 打印一行
`Quantile computation scanned <帧数> group frames: <root_uri>`；成功时最后两行是
`statistics_sha256: <64 位十六进制>` 和 `quantiles complete: <output_uri>`。
输入和参数都没有变化时再次执行，任务不会重新扫描，只校验已有文件后直接打印它的 `statistics_sha256`；
输入或参数变了而 `output_uri` 没变，则报错 `statistics output differs; use a new output_uri`。

`expected_rows` 只是候选容量的估计，不是扫描上限。实际有效值的数量决定分位数；数据量比估计大出太多时
任务会明确失败，提示 `tail capacity insufficient for actual count`，调大该值后重算。

摘要就是整个文件字节的 SHA-256，随时可以从文件重新读出：

```bash
DFP_STATS_SHA=$(python - <<'PY'
import hashlib
from pathlib import Path
p = Path('/path/to/statistics/q1_q99.json')
print(hashlib.sha256(p.read_bytes()).hexdigest())
PY
)
echo "$DFP_STATS_SHA"
```

分发到多台机器执行时，固定这份检查过的文件和它的摘要。不要让每个 worker 各自重算统计或摘要来绕过校验。
统计文件的格式、复用规则和多设备分组见[全局分位数统计](statistics/quantile-statistics.zh.md)。

## 8. 执行过滤

先固定摘要检查解析结果。`inspect` 在配置解析阶段读取统计文件并校验摘要；统计与 dataset YAML 的信号定义
不一致时，在这一步就会报错：

```bash
dfp inspect --config configs/runs/my_dataset.yaml \
  "pipeline.extreme_value.statistics_sha256=$DFP_STATS_SHA"
```

然后运行：

```bash
dfp run --config configs/runs/my_dataset.yaml \
  --output /path/to/outputs \
  --progress log --progress-interval 30 \
  "pipeline.extreme_value.statistics_sha256=$DFP_STATS_SHA" \
  2>&1 | tee /path/to/run.log
```

- 这是同步的批处理进程，会一直运行到结束。长作业可以放在 `tmux` 或 `screen` 会话里。
- `pipeline.<stage>.<参数>` 是命令行覆盖参数的写法，也叫 dotlist。它在所有 YAML 层之后生效。
- 含视频 stage 时，第一次运行需要下载并解码视频。多个 episode 可以共享同一个视频文件，不能按 episode
  数估计下载量。
- 单机多进程加 `--executor pool --workers N`。把数据集切成多个 shard（分片）在多台机器上并行时，改用
  `--work` 加 `dfp aggregate`，见[运行、分片与聚合](running.zh.md)；多 GPU 队列执行见
  [文件队列执行](file-queue.zh.md)。

成功后 stdout 打印：

```text
run complete: /path/to/outputs/my_dataset
```

产物目录 `/path/to/outputs/my_dataset/` 的名字来自 dataset YAML 的 `name`，里面有四个文件：
`episodes.jsonl`、`events.jsonl`、`summary.json`、`manifest.json`。

重复执行同一条命令是幂等的：目标目录已有完整产物，且配置、数据集计数和 schema 版本都一致时，DFP 打印
`results already up to date, skipping: <目录>`，随后照常打印 `run complete:`，退出码为 0。想强制重算就加
`--force`，它会覆盖目标目录。配置（包括统计摘要或阈值）变化后，同一目录会被判定为不一致而报错：换一个
新的 `--output` 目录，或确认后加 `--force`。只改了代码而配置不变时，重复执行仍然会跳过，想让新代码生效
同样需要 `--force` 或新目录。完整规则见[理解输出](outputs.zh.md)。

样例数据集没有极值 stage，不需要 dotlist，两条命令是：

```bash
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output /path/to/outputs
```

产物在 `/path/to/outputs/svla_so101_pickplace/`。

## 9. 验证产物

`manifest.json` 存在只说明这次运行成功结束，不代表没有 `failed` 的 episode。下面的脚本检查 stage 是否
齐全、有没有执行失败，并列出事件分布：

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

root = Path('/path/to/outputs/my_dataset')      # 样例改为 /path/to/outputs/svla_so101_pickplace
episodes = [json.loads(s) for s in (root / 'episodes.jsonl').read_text().splitlines()]
events = [json.loads(s) for s in (root / 'events.jsonl').read_text().splitlines()]
manifest = json.loads((root / 'manifest.json').read_text())

# 1. 完整性：schema 版本、episode 数量与编号
assert manifest['schema_version'] == 9 and manifest['partition']['complete']
assert len(episodes) == manifest['dataset']['episodes']
assert len({e['episode_index'] for e in episodes}) == len(episodes)

# 2. 每个 episode 都有全部已声明 stage 的记录
declared = {name for group in manifest['config']['groups'] for name in group['stages']}
assert all(set(e['stages']) == declared for e in episodes)
print('episodes:', len(episodes), dict(Counter(e['status'] for e in episodes)))
for stage in sorted(declared):
    print(stage, dict(Counter(e['stages'][stage]['status'] for e in episodes)))
print('events:', len(events), dict(Counter(e['stage'] for e in events)))

# 3. failed 不是质量结论，而是执行失败，数量必须为 0
failed = [e['episode_index'] for e in episodes if e['status'] == 'failed']
assert not failed, ('failed episodes', failed[:10])

# 4. 视频定位：地址在 episodes.jsonl 的 video_segments[].uri；事件只带 video_key 和时间范围
with_video = [e for e in episodes if e.get('video_segments')]
print('episodes with video:', len(with_video), '/', len(episodes))
print('video_error:', dict(Counter(e.get('video_error') for e in episodes)))
if with_video:
    print('video uri example:', with_video[0]['video_segments'][0]['uri'])
if manifest['config']['dataset'].get('review_video_key'):
    segments = [s for e in episodes for s in e.get('video_segments', [])]
    assert all(s.get('uri') for s in segments), 'segment without uri'
    missing = [e['episode_index'] for e in episodes if not e.get('video_segments')]
    assert not missing, ('episodes without video_segments', missing[:10])
    # 定位失败不改变过滤判定，但 error_reason 里会写明"视频定位不可用"
    unlocated = [e for e in events if e.get('video_time_range') is None]
    assert all('视频定位不可用' in (e.get('error_reason') or '') for e in unlocated), unlocated[:3]
print('OK')
PY
```

`kept` 不等于没有裁剪或异常：只要还剩保留区间，episode 的状态就是 `kept`，裁掉的首尾和异常检查点都
记录在 `events.jsonl` 里；`filtered` 表示所有帧都被过滤掉。人工复核事件也不等于最终的丢弃结果。

需要人工复核时，把同一次运行的 `episodes.jsonl` 和 `events.jsonl` 一起交给你的复核工具（脚本、notebook
或复核界面）。前者提供完整的 episode、保留区间和源视频分段，后者提供异常检查点、实际阈值与原视频时间，
两者用 `episode_index` 关联。数据帧区间都在原 episode 坐标系下；episode 视频片段的时间范围左闭右开，
事件的时间范围包含首末帧。不能把最后一个异常位置当作 episode 的终点，也不能假设视频帧率等于数据采样率。
当前 reader 只接受标量视频索引（每个 episode 对应一个视频文件），不推测跨文件的关系。完整契约见
[理解输出](outputs.zh.md)。

## 10. 常见故障

- **S3 连接失败或 502**：核对凭据文件里的 `host_base`、凭据文件的路径（`PETRELOSS_CONF`）、endpoint，以及
  运行环境的代理设置（如 `NO_PROXY`）。报错会指出凭据文件或 section 找不到。不要把 access key 或 secret
  打印到日志里。
- **VLM 返回 401/403、超时或响应不合法**：核对凭据文件的 `[vlm]` 一节、模型权限和网络。`failed` 不是质量
  结论；修复后用新的输出目录重跑，已经成功的响应有缓存，可以复用。
- **statistics SHA/spec 不匹配**：确认统计配置与 run 配置引用的是同一份 dataset YAML。重新计算统计并固定
  新的摘要，不要去掉摘要校验。
- **`statistics_uri and pinned statistics_sha256 are required`**：极值 stage 的摘要是空的。按第 7 步计算统计，
  再用 dotlist 传入摘要。
- **`tail capacity insufficient for actual count`**：数据量比 `expected_rows` 大出太多。调大后重新计算统计。
- **缺少 MuJoCo/PyAV**：在项目的虚拟环境里安装 `.[mjcf,diagnostics]`，不要改动系统环境。
- **pip 提示 `from versions: none`**：先检查包索引的 HTTP 状态和 Python 版本兼容性。403 表示访问被拒绝，
  不代表包不存在。不要用关闭 TLS 校验的方式解决网络问题。
- **视频不可用**：先看 episode 的 `video_error`、`review_video_key` 和视频索引的时间边界。纯数值的过滤不受
  影响。
- **下载脚本报 `no v3 candidate dataset available`**：无法访问 Hugging Face Hub，或候选数据集都不是 v3。
  检查网络后重试，或用自己的数据集按第 6 步写配置。
