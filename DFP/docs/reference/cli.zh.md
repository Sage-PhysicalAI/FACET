[English](cli.md) | [简体中文](cli.zh.md)

# CLI 参考

入口命令是 `dfp`。所有子命令成功时退出码为 `0`；失败时向 stderr 输出一行 `error: <原因>`
并返回 `1`（例外是 `collection process` 的单数据集失败，见该节）；命令行用法错误由 argparse
报告并返回 `2`。成功路径的收尾信息（如 `run complete: <目录>`）写到 stdout。完整列表见
[退出码](#退出码)。

## 全局选项与错误输出

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--debug` | 开关 | 关 | 出错时在 `error:` 行之前额外打印 traceback |

`--debug` 是顶层选项，必须写在子命令之前：`dfp --debug run --config CONFIG --output OUT`。
写在子命令之后（`dfp run --debug …`）会被当成未知参数，以退出码 `2` 结束。

`error:` 行只有异常的文字内容，不带异常类型。例如 worklist（工作清单，
`collection discover` 的输出文件）已存在时，`dfp collection discover` 只输出
`error: /path/to/worklist.json`；`--debug` 打印的 traceback 里才有异常类型和出错位置。

**脱敏。** `error:` 行和 `--debug` 的 traceback 都经过脱敏，规则只有四类：

- 形如 `key=value` 或 `key: value`、且 key（忽略大小写）含有 `access_key`、`api_key`、
  `secret`、`token`、`password`、`authorization` 或 `credential` 的赋值：带引号的值替换为
  `"<redacted>"`，不带引号的值连同其后的全部文本一起替换为 `<redacted>`；
- `Bearer <token>`；
- URL 中的 userinfo（`scheme://user:pass@host` 里的 `user:pass`）；
- 字符串中 `?` 之后、直到下一个空格或引号之前的内容（URL 的 query）。

主机名、bucket 名、路径和数据集名不会被脱敏，会原样出现在错误信息里。落盘的内容
（resolved config 快照、`episodes.jsonl`、`events.jsonl`、文件队列检查点）使用同一套规则，
另外键名本身形如凭据的字段，其值整体替换为 `<redacted>`。这样的键不能写进 YAML 或
dotlist（命令行上的 `a.b.c=value` 覆盖）：加载配置时会报错
`credential-like key forbidden in config: <路径>`。

## inspect

```text
dfp inspect --config CONFIG [--episode INDEX] [OVERRIDES ...]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | run YAML |
| `--episode` | int | 不指定 | 只解码这一个 episode |
| `OVERRIDES` | dotlist | 无 | 最后应用的 OmegaConf dotlist，见 [Dotlist 路由](#dotlist-路由) |

解析所有配置，打开数据集并执行运行时校验，但不创建输出。打印到 stdout：

- 数据集 episode 数和 FPS；
- 每个 signal 的最终维度名、role 与 orientation group 映射；
- 每个 stage 的 resolved config（合并全部 YAML 层与 dotlist 之后得到的最终配置）；
- 给了 `--episode` 时：该 episode 每个 signal 的 shape 与有效维度。

`--episode` 指向数据集中不存在的 index 时以退出码 `1` 结束，`error:` 行没有文字内容。
指定 episode 读取失败时打印 `episode <N>: read failed: <原因>`，退出码仍为 `0`。

## run

```text
dfp run --config CONFIG
        (--output OUT | --work WORK)
        [--shard-index INDEX]
        [--force]
        [--executor serial|pool]
        [--workers N]
        [--progress auto|bar|log|off]
        [--progress-interval SECONDS]
        [OVERRIDES ...]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | run YAML |
| `--output` | path | 与 `--work` 必选其一 | 单机直出模式：最终产物根目录，结果写到 `OUT/<dataset>/`。要求 config 里 `partition.num_shards == 1`，否则报错而不是静默只跑 shard 0 |
| `--work` | path | 与 `--output` 必选其一 | 分片模式：work root（工作根目录），产物写到 `WORK/<dataset>/shards/shard_NNNN/`，之后还需要 `dfp aggregate` |
| `--shard-index` | int | `--work` 模式必填 | 当前 shard（分片）的编号，范围 `[0, partition.num_shards)`。`--output` 模式下忽略，内部固定为 0 |
| `--force` | 开关 | 关 | 无条件覆盖已存在的目标，跳过幂等短路与不一致检查 |
| `--executor` | `serial` 或 `pool` | 沿用 run YAML | 覆盖 run YAML 的 executor kind |
| `--workers` | int ≥ 1 | 沿用 run YAML | 覆盖 worker 数。argparse 只检查是整数，`>= 1` 在配置解析时校验 |
| `--progress` | `auto` / `bar` / `log` / `off` | `auto` | 进度显示模式，见下 |
| `--progress-interval` | float | `60` | `log` 模式的心跳间隔秒数。必须是有限正数，在任何模式下都会在开始工作前校验；`bar`、`off` 以及显示进度条的 `auto` 不使用这个值 |
| `OVERRIDES` | dotlist | 无 | 最后应用的 OmegaConf dotlist，见 [Dotlist 路由](#dotlist-路由) |

`--output` 与 `--work` 互斥，必须给且只能给其中一个。`--work` 模式下即使
`partition.num_shards == 1` 也必须显式给 `--shard-index 0`。此外输出/工作目录与本地
数据集根目录不得互相包含，`--work` 也不能指向一个已发布的产物目录，违反时直接报错。
路径重叠保护的细节见[理解输出](../outputs.zh.md#路径不能重叠)。

进度按当前 shard 的 episode 计数并写入 `stderr`，成功路径最后向 `stdout` 打印
`run complete: <目标目录>`。四种进度模式分别为：

- `auto`：根据 `stderr.isatty()` 自动选择 `bar` 或 `log`；
- `bar`：强制使用父进程持有的 tqdm 动态进度条；
- `log`：启动、每隔 `--progress-interval` 秒及结束时各输出一条普通记录；
- `off`：关闭进度显示和相关进程间通信。

`log` 模式的记录以 `dfp progress state=` 开头，`state` 取 `start`、`running`、`complete`
或 `failed`（异常结束时）；速率还是 0 时 `eta=-`。字段含义见[运行进度](../running.zh.md#运行进度)。

进度模式仅影响本次调用的显示，不写入产物、不参与重跑比对。

目标目录已有完成标记、且配置、数据集计数与 schema 版本都一致时，先向 stdout 打印
`results already up to date, skipping: <目标目录>`，再打印 `run complete:`，退出码为 `0`。
目标目录已存在时的其余行为见[理解输出](../outputs.zh.md#覆盖跳过与---force)的四种情况：
不一致就报错，提示换目标路径或加 `--force`。

## run-files

```text
dfp run-files --config CONFIG --work WORK --output OUT
              [--devices DEVICES] [--force] [OVERRIDES ...]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | run YAML，与 `dfp run` 相同 |
| `--work` | path | 必填 | 文件队列的 work root，检查点写在 `WORK/<dataset>/` 下 |
| `--output` | path | 必填 | 最终产物根目录，结果写到 `OUT/<dataset>/` |
| `--devices` | string | `cpu` | 逗号分隔的设备列表，每一项是物理 CUDA 设备编号（如 `0`）、以 `GPU-` 或 `MIG-` 开头的 UUID，或 `cpu`。`cpu` 只能单独出现，列表不能为空或有重复。worker 数等于列表长度 |
| `--force` | 开关 | 关 | 允许替换配置或数据集计数与本次不一致的已有 `--output` 目标 |
| `OVERRIDES` | dotlist | 无 | 最后应用的 OmegaConf dotlist，见 [Dotlist 路由](#dotlist-路由) |

单机多 GPU 的动态文件队列：每个设备一个 worker 进程，按数据文件写检查点，中断后重新
执行同一条命令续跑，恢复时可以改变 GPU 数。没有 `--shard-index`、`--executor`、
`--workers`、`--progress`。stdout 依次是 `file queue:` 汇总行、各 worker 的 `file start:`
行和 `file progress:` 行，成功时最后一行是 `run complete: <OUT>/<dataset>`。有 `failed`
episode 时先发布产物，再以退出码 `1` 结束。完整说明见[文件队列与断点恢复](../file-queue.zh.md)。

## aggregate

```text
dfp aggregate --work WORK
              --output OUT
              [--force]
              [--allow-incomplete]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--work` | path | 必填 | `dfp run --work` 写入的 work root |
| `--output` | path | 必填 | 最终产物根目录，结果写到 `OUT/<dataset>/`。不能与 `WORK/<dataset>` 互相包含 |
| `--force` | 开关 | 关 | 无条件覆盖已存在的 `--output` 目标 |
| `--allow-incomplete` | 开关 | 关 | 允许缺失的 shard；缺失名单打印到 stdout，结果的 `manifest.json` / `summary.json` 会标注 `partition.complete: false` |

`aggregate` 不接受 `--config`：resolved config 直接从 `WORK/<dataset>/shards/*/config.json`
读取，并要求所有 shard 的 config、数据集计数、`num_shards`、`output_schema_version` 逐字段
一致（schema 版本还必须等于当前 dfp 的 `OUTPUT_SCHEMA_VERSION`，其他版本写出的 shard
会被拒绝，`--force` 也不能越过），不一致时报错并指出具体字段（见
[运行、分片与聚合](../running.zh.md#多-shard)）。其余硬性前置条件——work root 下恰好一个
数据集目录、`shard_index` 与目录名对应且不重复、`episodes.jsonl` 行数等于其完成标记
（`_COMPLETE.json`）里的 `episode_count`、跨 shard 无重复 `episode_index`——同见该节。

`--output` 目标已有 `manifest.json` 时，跳过/报错语义同 `run`，另外多比对一项
`partition.completed_shards`。一致时先打印 `results already up to date, skipping: <目标目录>`，
成功合并时最后打印 `aggregate complete: <目标目录>`；两行都在 stdout。缺失 shard 与
`--allow-incomplete` 的行为见[不完整聚合](../running.zh.md#不完整聚合)。

## diagnose-fk

```text
dfp diagnose-fk --result RESULT_DIR
                 --camera CAMERA
                 --output OUT_DIR
                 [--stage STAGE]
                 [--root-uri URI]
                 [--model-path PATH]
                 [--episodes I,J,K]
                 [--top-k N]
                 [--axis-length METERS]
                 [--crf N]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--result` | path | 必填 | 已完成的最终产物目录（含 `manifest.json` 的 `OUT/<dataset>/`）。其 `schema_version` 必须等于当前 dfp 的 `OUTPUT_SCHEMA_VERSION`，其他版本写出的结果目录会被拒绝 |
| `--camera` | string | 必填 | 相机配置 YAML，格式见 [FK 诊断视频](../diagnostics/fk-video.zh.md) |
| `--output` | path | 必填 | 诊断视频写入的目录；落在 `--result` 之内会被拒绝 |
| `--stage` | string | `fk_consistency` | FK stage 名，必须是 `FKConsistencyFilter` |
| `--root-uri` | string | 沿用产物快照 | 覆盖产物快照里记录的数据集 root URI，换机器诊断时用。快照里的 root URI 带有 `<redacted>` 时必须给出 |
| `--model-path` | path | 沿用产物快照 | 覆盖产物快照里记录的 FK 模型路径。替换文件的内容 SHA-256 必须与快照记录的 `model_sha256` 一致，快照没有记录 `model_sha256` 时同样报错 |
| `--episodes` | 逗号分隔的 int | 不指定（自动选片） | 给出后完全覆盖自动选片。任一 index 在结果中不存在，或含有非整数、解析后为空，都会直接报错 |
| `--top-k` | int | `3` | 自动选片时按 `trans_l2_max` 最大、最小两头各取的数量 |
| `--axis-length` | float | `0.05` | 坐标轴三元组的长度（米） |
| `--crf` | int | `20` | H.264 编码质量 |

对一次已完成的结果挑出代表性 episode，渲染叠加 logged EE pose 与 FK EE pose 的诊断视频，
写到 `--output` 指定的目录，成功时打印 `diagnostics written: <目录>`。这是运行之后的旁路
工具：不参与过滤、不改判定、不写回结果目录。

视频解码/编码依赖可选依赖组：`python -m pip install -e '.[diagnostics]'`。
选片规则、画面读法、相机配置格式与首跑检查表见
[FK 诊断视频](../diagnostics/fk-video.zh.md)。

## collection discover

```text
dfp collection discover --root-uri URI --output WORKLIST [--force]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--root-uri` | string | 必填 | 集合根（collection，即存放多个数据集的根目录），支持本地路径和 S3 URI |
| `--output` | path | 必填 | 写入的 worklist JSON 路径 |
| `--force` | 开关 | 关 | worklist 已存在（包括悬空的符号链接）时覆盖；省略时拒绝覆盖已有清单 |

S3 URI 的形式是 `[section:]s3://bucket/prefix`：`section` 是 S3 凭据文件中一个块的名字，
省略时使用文件的 `DEFAULT` 块。凭据文件的路径来自环境变量 `PETRELOSS_CONF`，默认是
`~/.petreloss.conf`。URI 不能带 query、fragment 或 userinfo，详见
[配置一个数据集](../configuration.zh.md#数据集路径)。

遍历 `--root-uri` 下的 LeRobot v3 数据集并写出固定顺序的 worklist；根目录下
没有任何 v3 数据集时整体报错，而不是写出空清单。三类跳过项的原因逐行写到 stderr
（`v2` 和 `other_versions` 只计数），汇总行
`collection discovered=<N> skipped=<M> (v2=…, other_versions=…, missing_info=…, invalid_info=…, unportable_names=…)`
写到 stdout。写出的 worklist 是强校验格式（key 精确匹配、`format_version` 为 1、index
从 0 连续、按 `relative_path` 排序），手改后很容易在 `collection process` 加载时被拒绝。
worklist 的字段、跳过项计数与原因见[批量处理数据集集合](../running.zh.md#批量处理数据集集合)。

## collection process

```text
dfp collection process --worklist WORKLIST
                        --config CONFIG
                        --output OUTPUT_ROOT
                        [--index N | --start-index N]
                        [--dataset-workers N]
                        [--workers N]
                        [--force]
                        [--progress auto|bar|log|off]
                        [--progress-interval SECONDS]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--worklist` | path | 必填 | `collection discover` 写出的 worklist |
| `--config` | path | 必填 | 应用到每个数据集的 run YAML，必须是已存在的文件 |
| `--output` | path | 必填 | 镜像根目录，必须是绝对路径 |
| `--index` | int ≥ 0 | 不指定 | 只处理 worklist 中的这一个 index，必须小于数据集总数。与 `--start-index` 互斥 |
| `--start-index` | int ≥ 0 | 不指定 | 从这个 index 开始处理到结尾，必须小于数据集总数。重跑同一条命令会自动跳过已完成的数据集 |
| `--dataset-workers` | int ≥ 1 | `1` | 并发处理的数据集数。每个数据集在一个独立的 supervisor 进程里执行，由它运行该数据集并汇报结果 |
| `--workers` | int ≥ 1 | `8` | 每个数据集内部 episode 进程池的 worker 数。executor 固定为 `pool`，run YAML 里的 `executor.kind` 和 `executor.workers` 在 collection 模式下不生效 |
| `--force` | 开关 | 关 | 透传给每个数据集的 `run`，无条件覆盖已存在的目标 |
| `--progress` | `auto` / `bar` / `log` / `off` | `log` | 可能同时有多个 supervisor 时（`--dataset-workers > 1` 且选中多个数据集）`bar` 被拒绝，`auto` 转为 `log` |
| `--progress-interval` | float | `60` | `log` 模式的心跳间隔秒数。必须是有限正数：启动任何 supervisor 之前就校验，与 `--progress` 的取值无关 |

每个数据集内部就是一次单机直出 `run`，即用 `--output` 直接写出最终产物的 `dfp run`
（`partition.num_shards` 必须为 1），产物直接写到
`OUTPUT_ROOT/<数据集相对路径>/`，不经过单独的 `aggregate` 步骤。`collection process`
会按 worklist 逐数据集注入 `dataset.name` / `dataset.root_uri`，输出位置由 `--output` 与
源端相对路径决定——run YAML 里的这两项与 `output_root` 在 collection 模式下均不生效。

`collection index=<N> started`、`collection index=<N> succeeded` 和汇总行
`collection succeeded=<N> failed=<N> total=<N> failed_indices=<i,j,...>` 写 stdout；失败的
`collection index=<N> failed: <原因>` 写 stderr。只要有数据集失败，退出码就是 `1`。
调度、跳过、失败边界与输出布局见[批量处理数据集集合](../running.zh.md#批量处理数据集集合)。

## compute-quantiles

```text
dfp compute-quantiles --config CONFIG
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | 统计 YAML（不是 run YAML），字段见[全局 q1/q99 与极值过滤](../statistics/quantile-statistics.zh.md) |

扫描全部输入根目录，为选中列计算数据集级的 q1/q99，写成单个 JSON 产物。没有 dotlist、
`--force` 或进度选项。`output_uri` 已存在且 fingerprint 一致时直接复用，不一致时报错
`statistics output differs; use a new output_uri`。

stdout：

| 行 | 含义 |
| --- | --- |
| `Quantile computation scanned <N> group frames: <root_uri>` | 每扫描完一个输入根目录打印一次，`<N>` 是该组到此时为止的累计帧数 |
| `statistics_sha256: <hex>` | 最终文件全部字节的 SHA-256，填入 Filter YAML 的 `statistics_sha256` |
| `quantiles complete: <output>` | 最后一行 |

## compute-similarity

```text
dfp compute-similarity --config CONFIG
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | string | 必填 | 统计 YAML（不是 run YAML），字段见[Episode 特征与相似度统计](../statistics/episode-similarity.zh.md) |

为每个 episode 提取 256 维特征，并在全部输入根目录上保存全局去重决策。`backend` 为
`faiss`（默认）时需要可选依赖 `data-filter-pipeline[similarity]`，缺少时启动即报错；
`backend: exact` 不需要。

stdout：

| 行 | 含义 |
| --- | --- |
| `Similarity features: <root_uri>: <N> episodes` | 每个输入根目录打印一次 |
| `similarity_sha256: <hex>` | manifest 文件的 SHA-256 |
| `Similarity elapsed: <秒>s` | 总耗时 |
| `similarity complete: <output>` | 最后一行 |

## Dotlist 路由

dotlist 是 `a.b.c=value` 形式的命令行覆盖，由 OmegaConf 解析，作为 `run`、`run-files`、
`inspect` 的最后一个位置参数传入。

```bash
# Run schema
partition.num_shards=8
min_slice_frames=8
executor.kind=pool
executor.workers=8

# Dataset schema
dataset.duplicate_episode_policy=first
dataset.name=my_dataset
dataset.root_uri=/path/to/datasets/my_dataset

# Filter schema
pipeline.trend_alignment.threshold=0.7
pipeline.motionless.inputs.score='[state,action]'
```

路由规则：`dataset.` 前缀进 dataset 层（包括 `dataset.name`、`dataset.root_uri`、
`dataset.signals.*`、`dataset.filter_overrides.*`）；`pipeline.<stage>.` 进对应 stage 的
过滤层；其余一律进 run 层并按 RunSchema 校验（因此 `executor.kind`、`executor.workers`、
`partition.num_shards`、`min_slice_frames` 等都可覆盖，`dataset=<路径>` 可以重新指向另一份
dataset YAML）。

`pipeline.<stage>.<parameter>` 是受支持的覆盖形式：`<stage>` 必须是 run YAML 里声明的
stage 名，未知 stage 立即报错；`<parameter>` 必须是该 Filter 的参数。group 的顺序、边界和
成员关系只能在 YAML 中声明，通过 dotlist 改写它们不受支持。

`output_root` 是 RunSchema 要求的非空字段，但没有任何代码路径读取它：输出位置只由
`--output` / `--work` 决定。在 dotlist 里覆盖 `output_root` 会被接受，但没有作用。

`min_slice_frames` 的运行时语义：短于该值的 slice 不会交给 Filter 评估，而是记为
`skipped_short_slice` 且 `effective_status` 为 `pass`——frame 级 Filter 会原样保留该区间。

> pipeline 必须是 list，每个元素是一个 group；Dict 式 pipeline YAML 会被拒绝。group 顺序、
> 边界、名称和 `min_slice_frames` 都是重跑比对的一部分。当前的 output schema 版本见
> `dfp/io/results.py` 中的 `OUTPUT_SCHEMA_VERSION`。

## 退出码

| code | 含义 |
| ---: | --- |
| `0` | 命令成功 |
| `1` | 配置、数据、执行或聚合失败；`collection process` 有数据集失败或收尾清理失败；`run-files` 有 `failed` episode |
| `2` | 命令行用法错误（argparse 报错，如缺少子命令或未知参数） |
| `130` | 被 Ctrl-C（SIGINT）中断，或 `run-files` 收到 SIGTERM。未捕获的 `KeyboardInterrupt` 让 Python 输出未经脱敏的 traceback 并以 `130` 退出 |
| `143` | `collection process` 收到 SIGTERM：先清理全部 supervisor，再以 `143` 退出，不输出 traceback 和汇总行 |

其余子命令收到 SIGTERM 时不安装处理函数，主进程被信号终止（退出状态 `143`）。

episode 级失败不改变 `dfp run` 与 `dfp aggregate` 的退出码：只要 shard 跑完并发布，退出码
就是 `0`，失败数记录在 `summary.json` 的 `failed` 和进度行的 `failed=` 里。
`collection process` 把这样的数据集计为成功。`dfp run-files` 在有 `failed` episode 时以
`1` 退出。
