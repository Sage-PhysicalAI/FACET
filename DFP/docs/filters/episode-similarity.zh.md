[English](episode-similarity.md) | [简体中文](episode-similarity.zh.md)

# Episode 相似过滤

`EpisodeSimilarityFilter` 是 episode 级 Filter：它不自行计算相似度，而是读取 `dfp compute-similarity` 预先固定的全局去重决策，对每条 episode 应用“保留”或“作为重复剔除”。决策只计算一次并用 SHA-256 固定，因此相同输入永久得到相同输出。统计的计算方法见 [compute-similarity](../statistics/episode-similarity.zh.md)。

## 工作方式

1. **配置解析阶段**读取 manifest（`statistics_uri`，即 `compute-similarity` 输出的 JSON），校验其内容等于 `statistics_sha256`，并要求 `format_version` 为 `1`、`method` 与当前特征版本一致。
2. **绑定数据集时**做三项检查，任一失败即报错：
   - 数据集的 `root_uri` 必须恰好是统计产物中的一个 source；
   - 数据集元数据快照的摘要必须与统计时记录的 `snapshot_sha256` 一致，数据集在统计之后有变化会被拒绝；
   - 该 source 的决策分片（按 `decisions_sha256` 校验）必须覆盖数据集的全部 episode，且每条决策的 `length` 与 episode 长度一致。
3. 对每条 episode 按 `episode_index` 查决策：`keep: true` 为 `PASS`，否则为 `FILTER`（整条剔除，`keep_segments` 为 `null`）。

本 Filter 没有 `not_applicable_policy`：它从不返回 `NOT_APPLICABLE`，可评估的 episode 只有保留与剔除两种结果。

## 配置

仓库模板：`configs/filters/episode_similarity.yaml`。带占位符的示例：

```yaml
type: EpisodeSimilarityFilter
# compute-similarity 输出的 manifest；本地路径相对于本文件所在目录解析
statistics_uri: /path/to/outputs/similarity/statistics.json
# compute-similarity 打印的 similarity_sha256（64 位小写十六进制）
statistics_sha256: '<similarity_sha256>'
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `statistics_uri` | str | `""`（必填） | `compute-similarity` 生成的 manifest JSON。本地路径相对于 filter YAML 所在目录解析；也可以是对象存储地址 |
| `statistics_sha256` | str | `""`（必填） | manifest 内容的 SHA-256（64 位小写十六进制），必须显式固定；内容不符时拒绝运行 |

对象存储地址写成 `s3://your-bucket/prefix/statistics.json`；带 section 的形式是 `mys3:s3://your-bucket/prefix/statistics.json`，其中 `mys3` 是 section 名，对应 S3 凭据文件（INI 格式，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`）中的一个配置块。

## 声明位置

必须声明在任何会裁剪 episode 的 group 之前（通常是第一个 group）。Filter 只接受完整的 episode：若收到的 slice 不是从 episode 开头起（`frame_offset != 0`）、长度与决策记录不一致，或该 episode 没有决策，`evaluate` 会抛出异常，stage 记为 `failed`，整条 episode 为 `failed`，后续 group 记为 `upstream_failed`。

决策在统计时已经固定：若某条保留代表（representative，被保留并代表一组相似 episode 的那条）之后被其他 Filter 删除，本 Filter 不会把它的重复样本补回。因此应先确定有效的数据范围，再执行去重。

run YAML 示例（放在 `configs/runs/` 下，`dataset` 指向按[配置一个数据集](../configuration.zh.md)编写的 dataset YAML）：

```yaml
dataset: ../datasets/my_dataset.yaml
output_root: /path/to/outputs/my_dataset_similarity
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}
pipeline:
  - group: deduplicate
    stages:
      episode_similarity:
        type: EpisodeSimilarityFilter
        config: /path/to/filters/episode_similarity.yaml
min_slice_frames: 1
```

```bash
dfp run --config configs/runs/similarity.yaml --output /path/to/outputs/my_dataset_similarity
```

对 worklist（`dfp collection discover` 生成的数据集清单）中的多个数据集执行第二轮时，使用 `dfp collection process`，传入与统计时相同的 worklist 和 run 配置，用法见 [CLI 参考](../reference/cli.zh.md)。

## 指标与事件

每条 slice 的 metrics 是该 episode 的决策记录加上 `statistics_sha256`：`keep`、`length`、`eligible`（统计时是否参与相似检索）、`representative_root`、`representative_episode_index`、`distance`。

| `event_type` | 触发条件 | 说明 |
| --- | --- | --- |
| `episode_similarity_duplicate` | `keep: false` | 覆盖整条 episode：`frame_index=0`、`length` 为 episode 帧数，事件不表示每一帧都存在质量异常。附加字段 `representative_root`、`representative_episode_index`、`distance`、`distance_threshold`、`statistics_sha256` |

被剔除的 episode 在 `episodes.jsonl` 中以 `status=filtered`、`keep_segments=[]` 表达，该 stage 之后的 group 记为 `skipped`（原因 `upstream_filtered`）；保留的 episode 不产生该事件。结果文件的格式见[理解输出](../outputs.zh.md)。
