[English](episode-similarity.md) | [简体中文](episode-similarity.zh.md)

# Episode 特征与相似度统计

本页介绍统计命令 `dfp compute-similarity`：它为每条 episode 提取固定长度的轨迹特征，在全部输入数据集上做全局去重，并把决策固定为带 SHA-256 的产物。决策由 pipeline 中的 `EpisodeSimilarityFilter` 应用，流程分两步：

1. `dfp compute-similarity` 保存特征和全局去重决策，输出 manifest 与 `similarity_sha256`；
2. 把 `similarity_sha256` 填入 Filter 配置，由 Filter 在 run 中应用决策，见 [Episode 相似过滤（Filter）](../filters/episode-similarity.zh.md)。

命令沿用 quantiles 的独立 statistics 机制、worklist、对象缓存、SHA-256 固定产物和 Filter 注册接口，不改变调度器。

## 运行

```bash
pip install -e '.[similarity]'
dfp compute-similarity --config /path/to/similarity.yaml
```

FAISS 只在本命令中需要；应用决策的 Filter 不需要它。统计配置示例（相对路径相对于该文件所在目录解析）：

```yaml
# /path/to/similarity.yaml
dataset: /path/to/datasets/my_dataset.yaml
worklist: null
output_uri: /path/to/outputs/similarity/statistics.json
```

只处理一个数据集时 `worklist` 留空（`null`），使用 `dataset` 指向的 dataset YAML 的 `root_uri`。处理整个 collection（多个 root）时，把 `worklist` 设为 `dfp collection discover` 生成的 worklist 路径，命令对 worklist 中的全部 root 共同检索；各 root 须使用同一种 state 布局，重复 ID 策略取自 dataset YAML。

命令成功时退出码为 0，标准输出包含每个 root 的 `Similarity features: <root>: <N> episodes`、`similarity_sha256: <64 位十六进制>`、`Similarity elapsed: <秒>s`，最后一行是 `similarity complete: <manifest 路径>`。出错时向标准错误打印 `error: <原因>`，退出码为 1。把打印的 `similarity_sha256` 填入 Filter 配置的 `statistics_sha256`。

## 参数

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dataset` | str | `""`（必填） | dataset YAML 的路径，相对路径相对于统计配置所在目录 |
| `worklist` | str / `null` | `null` | worklist 路径，相对路径同上；null 时只处理 `dataset` 的 root |
| `output_uri` | str | `""`（必填） | manifest 的输出位置，必须以 `.json` 结尾，且位于所有输入 root 之外；本地路径相对于统计配置所在目录，也可以是对象存储地址 |
| `state_key` | str | `observation.state` | 读取 20 维 state 的 LeRobot feature 名，shape 必须为 `[20]` |
| `valid_key` | str | `valid.state` | 有效性 feature 名；空字符串表示只使用数值和旋转合法性 |
| `alignment` | str | `none` | `none`（保留绝对位置）或 `translation`（减去双手初始中点） |
| `min_valid_ratio` | float | `0.95` | 有效帧比例低于此值的 episode 不参与检索，范围 `(0, 1]` |
| `max_gap_frames` | int | `5` | 最长连续无效段超过此值的 episode 不参与检索，`>= 0` |
| `distance_threshold` | float | `0.05` | 归一化特征距离阈值，越大删除越积极；必须有限且 `>= 0` |
| `candidate_k` | int | `20` | 每条 episode 检索的候选近邻数，`>= 1` |
| `backend` | str | `faiss` | `faiss`（近似检索）或 `exact`（精确检索，仅限小规模） |
| `workers` | int | `8` | 并发处理的 root 数，`>= 1` |
| `threads` | int | `8` | FAISS 查询线程数，`>= 1` |
| `batch_size` | int | `65536` | 读取 Parquet 的批大小（行），`>= 1` |
| `search_batch_size` | int | `2048` | 近邻检索的批大小（条），`>= 1` |
| `cache_dir` | str | `/tmp/dfp-object-cache` | 对象缓存目录，相对路径相对于统计配置所在目录 |
| `cache_max_bytes` | int | `21474836480`（20 GiB） | 对象缓存容量上限（字节），`>= 1` |

`output_uri` 也可以是对象存储地址：`s3://your-bucket/prefix/statistics.json`，或带 section 的 `mys3:s3://your-bucket/prefix/statistics.json`——`mys3` 是 section 名，对应 S3 凭据文件（INI 格式，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`）中的一个配置块。

校验规则：

- `dataset` 与 `output_uri` 必填；
- `alignment` 只接受 `none` / `translation`，`backend` 只接受 `faiss` / `exact`；
- `distance_threshold` 必须有限且 `>= 0`；`min_valid_ratio` 必须有限且在 `(0, 1]`；`max_gap_frames >= 0`；`candidate_k`、`workers`、`threads`、`batch_size`、`search_batch_size`、`cache_max_bytes` 均 `>= 1`；
- `state_key` 非空且不等于 `valid_key`；
- `backend: faiss` 要求已安装 FAISS，否则报错并提示安装 `data-filter-pipeline[similarity]`；`backend: exact` 在有效 episode 超过 10,000 条时报错；
- dataset YAML 按通用 dataset schema 校验；worklist 中的 root 规范化后必须非空且互不重复；
- 每个 root 的 `state_key` feature 的 shape 必须是 `[20]`（右手 10 维、左手 10 维），`valid_key` 非空时必须存在于 features 中；
- 扫描期间数据集元数据快照发生变化会报错（`dataset changed during similarity scan`）。

## 256 维特征

输入固定为右手 10 维、左手 10 维，每手 xyz、旋转矩阵前两行、夹爪角度。
位置单位为米，夹爪为弧度。通过 Gram-Schmidt 修正旋转行，退化旋转视为无效。
默认读取 `valid.state`，也支持 `[T,20]` 的逐维有效标记；空 `valid_key`
表示只使用数值和旋转合法性。

按帧时间线重采样为 128 点，以预计算的正交 DCT-II 基矩阵提取低频系数，
再除以 sqrt(128)，使恒定信号的零频系数保持原始物理尺度：

| 内容 | 维数 |
|---|---:|
| 双手位置：6 通道 × 16 系数 | 96 |
| 双手 rot6d：12 通道 × 8 系数 | 96 |
| 双手夹爪：2 通道 × 24 系数 | 48 |
| 时长、路径、净位移、速度、夹爪切换、双手距离、有效比例 | 16 |

`alignment: none` 保留绝对位置；`translation` 减去双手初始中点，保留手间关系。
不做逐 episode 幅度归一化，不做旋转或镜像对齐。夹爪切换采用 0.05 rad 滞回。
速度和路径统计在重采样轨迹上计算，不能用于高频运动质量检查。

低于 `min_valid_ratio`、最长连续无效段超过 `max_gap_frames` 或不足两个有效帧
的 episode 保留但不参与相似检索；短缺口插值，端点短缺口采用最近有效值。

## 全局选择和阈值

用最多约 5 万个确定性抽样的有效描述估计逐维 q1、median、q99。
中心化后除以 `max(q99-q1, 固定尺度下限)`；有效比例维置零，仅用于代表排序。
距离为归一化后的 256 维 RMS 欧氏距离，不是位置米数或概率，也不是 DTW。
`distance_threshold` 越大，删除越积极；默认值 0.05 只供实验，必须抽查校准。

默认 FAISS HNSW（M=16，efConstruction=80，efSearch=max(64,k+1)）分批召回
`candidate_k` 个候选。固定顺序、单线程建图，多线程查询。按有效比例降序、
root 和 episode 的稳定顺序选代表；每条删除记录直接满足与已保留代表的距离阈值，
不会沿相似关系链传递删除。相等距离以稳定 ID 顺序选择。

这是近似检索，候选数不足可能漏掉重复；低频描述也可能混淆不同动作。
不保证语义或任务相同，也不保证任意时间变速不影响距离。
`backend: exact` 只供不超过 10,000 条有效 episode 的小规模验证。

## 产物与复用

- manifest JSON：`format_version`、`method`（特征版本）、`extraction`（提取参数）、`analysis`（`distance_threshold`、`candidate_k`、`backend`）、`sources`（每个 root 的 `root_uri`、源快照摘要 `snapshot_sha256`、特征分片 `features_uri` / `features_sha256`、决策分片 `decisions_uri` / `decisions_sha256`）、归一化参数 `center` / `scale`，以及 `total_episodes`、`eligible_episodes`、`dropped_episodes` 计数。
- `episode-similarity-features/*.parquet`：每个源一个特征分片，含 ID（`episode_index`）、长度（`length`）、质量（`quality`）、是否参与检索（`eligible`）和固定长度 float32[256]（`feature`）。纯向量大小为每条 256 × 4 字节，不含索引和中间内存。
- `<manifest>.decisions/*/*.json`：每个源一个决策分片，`decisions` 以 episode index（字符串）为键，每条含 `keep`、`length`、`eligible`、代表 root/ID 和距离。

特征缓存键包含源快照和提取参数；重复执行可以跳过数值扫描。改变阈值、候选数时，
使用同目录下的新 manifest 文件名，可以复用特征分片。manifest 与决策分片只写一次：
目标位置已有内容完全相同的文件时视为成功重试，内容不同则报错，要求改用新的 `output_uri`。
源变化会在第二轮绑定时拒绝，完整性校验失败或决策缺失不会静默放行。

按数据文件读取一次，在不同 root 之间使用 `workers` 并发；单个 root 内沿用现有
statistics 的文件读取方式。ObjectCache 缓存整个 Parquet 对象，解码只选择必要列，
不是 S3 列级下载。没有全量 DTW 或全量两两距离矩阵。
