[English](running.md) | [简体中文](running.zh.md)

# 运行、分片与聚合

DFP 把执行拆成两个显式阶段：`dfp run` 生产一个 shard（分片；单机单 shard 时用 `--output`
直接写出最终产物），`dfp aggregate` 校验并合并所有 shard。`aggregate` 只读取已经落盘的
shard，不会启动缺失的计算。

本页讲 `dfp run` 与 `dfp aggregate`。单机多 GPU、按文件续跑的 `dfp run-files` 见
[文件队列与断点恢复](file-queue.zh.md)；一次处理多个数据集见
[批量处理数据集集合](#批量处理数据集集合)；参数定义见 [CLI 参考](reference/cli.zh.md)。

## 单机运行

=== "串行"

    ```bash
    dfp run --config CONFIG --output OUT
    ```

    适合调参、小数据集和最容易复现的调试过程。单机、单 shard 时 `run` 一步到位，
    不需要单独的 `aggregate` 调用，结果写到 `OUT/<dataset>/`。

=== "进程池"

    ```bash
    dfp run --config CONFIG --output OUT --executor pool --workers 8
    ```

    每个 worker 进程只初始化一次 Storage 和 Filter；任务单位是一个数据 Parquet 文件
    （work item），而不是单帧或单 episode。

进程池限制同时在途的任务数（每个 worker 两个），返回结果仍按输入 work item 顺序整理。
最终 episode 和 event 排序不受 worker 完成顺序影响。

## 运行进度

`dfp run` 默认使用 `--progress auto`。`auto` 只根据 stderr 是否为 TTY 判定
（`stderr.isatty()`）：交互终端显示一条 episode 级 tqdm 进度条；k8s Pod 等
stderr 非 TTY 的环境则在启动、每隔 `--progress-interval` 秒（默认 60）以及结束时输出普通
日志。注意只重定向 stdout（`dfp run ... > run.log`）不会改变判定结果，进度条仍会显示：

```text
dfp progress state=running shard=12/64 episodes=340/1280 percent=26.6 rate=1.80ep/s elapsed=00:03:12 eta=00:08:50 kept=310 filtered=28 failed=2
```

| 字段 | 含义 |
| --- | --- |
| `state` | `start`（启动）、`running`（心跳）、`complete`（成功结束）、`failed`（异常结束） |
| `shard=<a>/<b>` | 当前 shard 的 1-based 编号 / shard 总数，即 `--shard-index + 1` |
| `episodes=<c>/<t>` | 当前 shard 已完成 / 总 episode 数 |
| `percent` | 完成百分比 |
| `rate` | 每秒完成的 episode 数 |
| `elapsed` / `eta` | 已用时间 / 预计剩余时间；速率还是 0 时 `eta=-` |
| `kept` / `filtered` / `failed` | 当前 shard 中各状态的 episode 数 |

进程池 worker 只上报 episode 完成事件，动态条和日志始终由主进程统一
输出，因此不会出现多条进度相互覆盖。可以显式选择：

```bash
# 强制动态进度条
dfp run --config CONFIG --output OUT --progress bar

# 强制每 10 秒输出普通日志
dfp run --config CONFIG --output OUT --progress log --progress-interval 10

# 完全关闭进度及其进程间通信
dfp run --config CONFIG --output OUT --progress off
```

`--progress-interval` 只在 `log` 模式下使用，请给有限正数：`log` 模式下代码只检查它大于
`0`。进度写入 `stderr`，不会影响结果排序或写入的产物内容。`--progress` 与
`--progress-interval` 只影响本次调用的显示，不写入产物、不参与重跑比对。

`collection process` 会给每条进度行追加 `dataset_index=<index>`，追加在行尾而不是
插在 `dfp progress` 和 `state=` 之间，因此按 `dfp progress state=` 前缀做的 grep 和
日志采集规则在并行运行下仍然匹配。

## 多 shard

work item 先按相对数据路径排序，再通过 `position % num_shards` 分配，因此相同数据快照和
shard 数总会得到相同分区。多 shard 时用 `--work` 而不是 `--output`：每个 shard 的产物先落在
work root（工作根目录）下，全部完成后再用 `aggregate` 合并成最终产物。

```bash
# shell 1
dfp run --config CONFIG --work WORK partition.num_shards=4 --shard-index 0 \
  --executor pool --workers 8

# shell 2..4 分别使用 --shard-index 1、2、3

# 所有 shard 完成后
dfp aggregate --work WORK --output OUT
```

`--work` 模式下 `--shard-index` 始终必填，即使 `partition.num_shards` 为 1 也要显式给出
`--shard-index 0`。示例里的 `partition.num_shards=4` 是 dotlist 覆盖（命令行上的
`a.b.c=value`），写法见 [Dotlist 路由](reference/cli.zh.md#dotlist-路由)。

`aggregate` 不接受 `--config`：resolved config（合并全部 YAML 层与 dotlist 之后得到的最终
配置）直接从每个 shard 写入的 `config.json` 读取。
所有 shard 必须解析出相同的：

- resolved config（pipeline、dataset、`min_slice_frames` 等，逐字段明文比对）；
- 数据集状态（episode 数、总帧数）；
- `num_shards`；
- `output_schema_version`（且必须等于当前 dfp 的 `OUTPUT_SCHEMA_VERSION`）。

四者中任意一项不一致，`aggregate` 都会报错并指出具体哪个字段、哪两个 shard 不一致（见
[理解输出](outputs.zh.md#manifestjson)）。因此改变 `workers` 或 `executor` 不会让
`aggregate` 拒绝合并；改变 pipeline 配置、数据集或 `num_shards` 会。shard 的
`output_schema_version` 与当前 dfp 的 `OUTPUT_SCHEMA_VERSION` 不一致时（例如两边版本不同），
必须用当前版本重跑这些 shard。

`aggregate` 还有几条硬性前置条件，不满足时直接报错：

- work root 下必须恰好有一个数据集目录；
- 每个 shard 的 `_COMPLETE.json` 里的 `shard_index` 必须与目录名 `shard_NNNN` 对应，且不允许重复；
- 有完成标记但缺 `config.json` 的 shard 视为损坏；
- 每个 shard 的 `episodes.jsonl` 行数必须等于其完成标记里的 `episode_count`；
- 跨 shard 不允许出现重复的 `episode_index`。

## k8s Indexed Job

多机分片可以用 k8s 的 Indexed 完成模式：一个 Pod 处理一个 shard，`JOB_COMPLETION_INDEX`
由 Kubernetes 逐 Pod 注入，直接喂给 `--shard-index`：

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: dfp-shards
spec:
  completionMode: Indexed
  completions: 64
  parallelism: 16
  backoffLimit: 4
  template:
    spec:
      restartPolicy: OnFailure
      containers:
        - name: dfp
          image: your-registry/dfp:tag
          command:
            - dfp
            - run
            - --config=/configs/runs/example_synth.yaml
            - --work=/work
            - --shard-index=$(JOB_COMPLETION_INDEX)
            - partition.num_shards=64
          env:
            - name: JOB_COMPLETION_INDEX
              valueFrom:
                fieldRef:
                  fieldPath: metadata.annotations['batch.kubernetes.io/job-completion-index']
          volumeMounts:
            # 每个 Pod 都要有仓库里完整的 configs/ 目录：run YAML 用相对路径引用
            # dataset 与 filter YAML，只提供单个 run YAML 会失败。也可以把它放进镜像
            - name: config
              mountPath: /configs
              readOnly: true
            # 所有 Pod 共用的 work root，必须允许多个 Pod 同时写入（如 ReadWriteMany 卷）
            - name: work
              mountPath: /work
      volumes:
        - name: config
          persistentVolumeClaim:
            claimName: dfp-configs
        - name: work
          persistentVolumeClaim:
            claimName: dfp-work
```

示例有三点要求：

- `--config` 必须指向一份可直接运行的单数据集 run YAML（如
  `configs/runs/example_synth.yaml`）。它通过相对路径引用 dataset YAML 和 filter YAML，
  所以每个 Pod 都要在同一路径下拿到完整的 `configs/` 目录；目录可以放进镜像，也可以像
  示例那样挂载。
- run YAML 指向的数据集必须从每个 Pod 都能访问：S3 URI，或挂载到相同路径的本地目录。
  需要时用 dotlist 覆盖，例如 `dataset.root_uri=s3://your-bucket/prefix/my_dataset`。
- `--work` 是所有 Pod 共用的 work root，所在的卷必须允许 `parallelism` 个 Pod 同时写入。
  每个 shard 写到 `WORK/<dataset>/shards/shard_NNNN/`，彼此不冲突。

一次 Indexed Job 只处理一个数据集。要批量处理多个数据集，用
[批量处理数据集集合](#批量处理数据集集合)中的 collection CLI。

Pod 被抢占后重试同一个 index 时，`dfp run --work` 发现该 shard 已完成且配置一致就会跳过，
因此 Job 可以安全重试。

`aggregate` 必须等全部 shard 落盘之后才能跑，所以它是一个**独立提交**的 Job，不要和上面
这个 Job 写在同一份 manifest 里一起 apply——Kubernetes 不会因为先后书写顺序而延后调度，
aggregate 会在 work 目录还空着时立刻启动并失败（`work root must hold exactly one dataset,
found []`），`restartPolicy: OnFailure` 重试耗尽 `backoffLimit` 之后该 Job 就永久失败了。
先后关系要么由调度层（Argo Workflows 等）表达，要么确认 Indexed Job 成功之后手动提交：

```bash
dfp aggregate --work /work --output /path/to/outputs
```

`--output` 不能与 work 目录互相包含，约束见[理解输出](outputs.zh.md#路径不能重叠)。

non-TTY 环境（包括 k8s Pod）里 `auto` 会选择普通日志。每个 Pod 只统计自己的 shard，且
每条记录包含 `shard=<当前编号>/<总数>`；即使多个 Pod 写入同一日志，也能
区分来源。注意进度行里的 `shard=` 编号是 1-based（`shard_index + 1`），而
`--shard-index` / `JOB_COMPLETION_INDEX` 是 0-based：`--shard-index 11` 的 Pod 打出的是
`shard=12/64`，按进度行做 Pod 归因时要考虑这个偏移。

## 批量处理数据集集合

一个根目录下存放多个 LeRobot v3 数据集时（下文称集合，collection），用 `dfp collection`
批量处理，分两步：

- `dfp collection discover` 遍历集合，把找到的数据集写成 worklist（工作清单，一个 JSON 文件）；
- `dfp collection process` 按 worklist 逐个数据集执行一次单机直出 `run`（用 `--output`
  直接写出最终产物的 `dfp run`）。每个数据集直接得到自己的最终产物，不经过 `aggregate`。

### 生成 worklist

```bash
dfp collection discover \
  --root-uri mys3:s3://your-bucket/prefix \
  --output /path/to/worklist.json
```

`--root-uri` 支持本地路径和 S3 URI。S3 URI 的形式是 `[section:]s3://bucket/prefix`：
`section` 是 S3 凭据文件中一个块的名字，省略时使用文件的 `DEFAULT` 块。凭据文件的路径来自
环境变量 `PETRELOSS_CONF`，默认是 `~/.petreloss.conf`。更多说明见
[配置一个数据集](configuration.zh.md#数据集路径)。

`discover` 遇到已存在的 worklist（包括悬空的符号链接）时报错而不覆盖；确实需要重建时
显式加 `--force`。

写出的 worklist 例如：

```json
{
  "format_version": 1,
  "root_uri": "mys3:s3://your-bucket/prefix",
  "discovery": {
    "discovered_v3": 2,
    "skipped_v2": 0,
    "skipped_other_versions": 0,
    "skipped_missing_info": 0,
    "skipped_invalid_info": 0,
    "skipped_unportable_names": 0
  },
  "datasets": [
    {
      "index": 0,
      "relative_path": "train/pick_place/cam_top",
      "root_uri": "mys3:s3://your-bucket/prefix/train/pick_place/cam_top",
      "dataset_name": "cam_top",
      "total_episodes": 120,
      "total_frames": 36000
    },
    {
      "index": 1,
      "relative_path": "train/pick_place/cam_wrist",
      "root_uri": "mys3:s3://your-bucket/prefix/train/pick_place/cam_wrist",
      "dataset_name": "cam_wrist",
      "total_episodes": 80,
      "total_frames": 24000
    }
  ]
}
```

| 字段 | 说明 |
| --- | --- |
| `format_version` | 固定为 `1` |
| `root_uri` | 集合根的规范化形式：本地路径解析为绝对路径，S3 URI 去掉尾部的 `/` |
| `discovery.discovered_v3` | 入册的 v3 数据集数，等于 `datasets` 的长度 |
| `discovery.skipped_*` | 五类跳过项的计数，含义见下一节 |
| `datasets[].index` | 从 0 连续 |
| `datasets[].relative_path` | 相对集合根的路径。`datasets` 按它排序，不允许重复 |
| `datasets[].root_uri` | 集合根与 `relative_path` 拼接得到的数据集根 URI |
| `datasets[].dataset_name` | `relative_path` 的最后一段，即处理时注入 run 的 `dataset.name` |
| `datasets[].total_episodes` / `total_frames` | 取自各数据集的 `meta/info.json`。`total_frames` 用于并发调度的排序 |

worklist 是强校验格式：`format_version` 必须为 1，key 必须精确匹配，`root_uri` 必须是
canonical 形式，每个数据集的 `root_uri` 必须等于集合根加它的 `relative_path`，index 必须
从 0 连续、按 `relative_path` 排序且不允许重复。手工修改 worklist 很容易在
`collection process` 加载时被拒绝——想调整选择范围，用 `--index` / `--start-index`，
或重新 `discover`。

### 发现规则与跳过项

发现只验证通用的 LeRobot 元数据：`meta/info.json` 必须是对象，`codebase_version` 必须可
解析；v3 数据集还必须有正整数 `total_episodes` 和非负整数 `total_frames`。发现不验证
robot、FPS 或 feature schema：`collection` 是通用基础设施，所选配置与信号不兼容时会在
`collection process` 中按 index 失败。

无法入册的目录会被跳过并计数，而不是让整次发现失败——一个同级的无关目录或一个还在
上传的数据集，不应该让操作者失去根目录下其余所有数据集。五类跳过项是：

- `v2` / `other_versions`：`codebase_version` 不是 v3。这两类只计数，不输出逐项日志。
- `missing_info`：有 `meta/` 但读不到 `meta/info.json`，通常是还没上传完的数据集。
  这类目录被当作数据集边界，不会继续向下遍历它的 chunk 目录。
- `invalid_info`：`meta/info.json` 读得到但用不了——不是对象、`codebase_version`
  无法解析，或 v3 的 `total_episodes` / `total_frames` 缺失或不合法（例如空数据集）。
- `unportable_names`：目录名不在 `[A-Za-z0-9_.=-]` 之内，无法安全地作为路径分量。

后三类每一项都向 stderr 输出一行 `collection discover: <路径> <原因>; skipped`。所有跳过项
都计入汇总行的一个计数器，汇总行输出到 stdout：

```text
collection discovered=12 skipped=5 (v2=2, other_versions=0, missing_info=1, invalid_info=1, unportable_names=1)
```

有两种情况会让整次发现以退出码 `1` 失败，而不是跳过：

- 根目录下一个 v3 数据集都没有：报错 `collection contains no LeRobot V3 datasets`，
  不写出空清单；
- 某个 `meta/info.json` 存在但不是合法 JSON（例如上传中断留下的半个文件）：解析错误
  不会被当作跳过项。

目录层级超过 32 层会直接报错并给出路径——正常的集合树远没有这么深，这几乎总是某个
目录软链接指回了自己的祖先。指向存储根之外的目录软链接不会被列出，因此也不参与遍历。

### 处理 worklist

```bash
dfp collection process \
  --worklist /path/to/worklist.json \
  --config configs/runs/example_synth.yaml \
  --output /path/to/mirror-root \
  --dataset-workers 2 \
  --workers 4 \
  --progress log
```

`--workers` 是**每个数据集**内部 episode 进程池的 worker 数；`--dataset-workers` 是并发
处理的数据集数。因此上述命令最多有 `2 × 4 = 8` 个 episode worker 同时工作。
`--dataset-workers > 1` 时先按 `total_frames` 从大到小（同大小按 worklist index）选择
数据集，并在任意一个 supervisor（运行单个数据集的进程）完成后立即补充下一个，以尽快
处理长尾数据集。

`--index` 用来独立执行某一个数据集（例如放进一个按 index 分片的批处理作业，用 k8s
Indexed Job 的 `JOB_COMPLETION_INDEX` 当 index），与 `--start-index` 互斥；两者都必须小于
worklist 的数据集总数。每个 index 内部就是一次单机直出 `run`，不经过单独的 `aggregate`
步骤；但与手写的 `dfp run` 有两点不同：`dataset.name` / `dataset.root_uri` 来自 worklist，
executor 固定为 `pool`、worker 数取 `--workers`（默认 8）。

### collection 模式覆盖的配置

`collection process` 会覆盖 run YAML 中与「跑哪个数据集、写到哪里」相关的三项配置：

- `executor.kind` 被强制为 `pool`（worker 数取 `--workers`），run YAML 里写
  `executor: {kind: serial}` 在 collection 模式下也会跑成进程池；
- `dataset.name` 和 `dataset.root_uri` 按 worklist 逐数据集注入；
- 输出位置由 `--output` 加数据集的源端相对路径决定，run YAML 的 `output_root` 不生效。

因此同一份 run YAML 可以同时用于单数据集调试和批量处理：pipeline 与 filter 配置共享，
数据集与执行参数在 collection 模式下以 CLI 为准。

### 输出布局

`--output` 是镜像根目录，必须是绝对路径。每个数据集的输出严格保留其源端相对路径：
例如 worklist 里的 `train/pick_place/cam_top` 写入
`/path/to/mirror-root/train/pick_place/cam_top`，不会额外添加一层 `dfp` 或集合名称目录。
并行度不会改变该布局；每个数据集的输出直接就是最终产物目录。

### 进度、成功与失败

每个数据集都在自己的 supervisor 进程里执行，`--dataset-workers 1` 也不例外。supervisor
负责启动该数据集的进程池并汇报结果：某个数据集触发 OOM kill 或原生崩溃时，死的是那个
supervisor，该 index 记为失败，其余数据集继续。只有一个 supervisor 时按 worklist 顺序处理，
没有失败时 `succeeded` 行是 worklist 的连续前缀。

调度进度行都是立即 flush 的：

| 行 | 流 | 含义 |
| --- | --- | --- |
| `collection index=<N> started` | stdout | 开始处理 index N |
| `collection index=<N> succeeded` | stdout | index N 成功。该数据集因产物已存在而被跳过时，stdout 里还会有一行 `results already up to date, skipping: <目录>` |
| `collection index=<N> failed: <原因>` | stderr | index N 失败，原因经过脱敏 |
| `collection index=<N> cleanup: <说明>` | stderr | index N 已交出成功结果，但 supervisor 没有按时退出而被强制清理；仍计为成功 |
| `collection index=<N> cleanup failed: <原因>` | stderr | index N 已结束，但它的 process group 在 SIGKILL 后仍未消失；该数据集自己的结果保留 |
| `collection succeeded=<N> failed=<N> total=<N> failed_indices=<i,j,...>` | stdout | 结尾汇总。`failed_indices` 按升序排列，没有失败时为空 |

每个数据集自己的 `dfp progress` 行仍然写到 stderr，并带有 `dataset_index=`。

普通的单数据集 run 异常或 supervisor 异常属于 dataset-scoped failure，只影响这一个数据
集：失败 index 输出一行 stderr，其他数据集仍会继续；只要有这类失败，`collection process`
的最终退出码就是 `1`，且没有 `error:` 行。以下情况同样只记为这一个 index 的结果并附带
说明，不会拖住其他数据集：

- supervisor 进程启动不起来（例如瞬时 ENOMEM）：该 index 记为失败；
- supervisor 交出结果后 60 秒内没有退出：被强制终止。已交出成功结果的仍计为成功，已交出
  失败结果或没有结果的记为失败，清理说明附加在它自己的失败原因之后；
- supervisor 的 process group 在 SIGKILL 后仍未消失：该数据集自己的结果保留（成功仍是
  成功）；到收尾时仍未消失，整个命令的退出码为 `1`。

supervisor 通过进程间通信交回的结果类型或 index 不合法，或者父进程收到中断，属于全局
失败：停止派发新数据集，清理所有活动 supervisor process group 后退出，后续数据集不会
执行。

收尾清理失败（某个 process group 到最后仍未消失）不会吞掉汇总行：先向 stderr 打印
`collection scheduler backend close failed: <原因>`，再照常输出
`succeeded=/failed=/total=/failed_indices=` 汇总行，退出码记为 `1`，因此恢复点始终留在
日志里。

### 中断与恢复

| 信号 | 行为 | 退出码 |
| --- | --- | ---: |
| Ctrl-C（SIGINT） | 按全局失败处理：停止派发，清理全部 supervisor 后退出，并输出 traceback | `130` |
| SIGTERM | 同样先清理全部 supervisor 再退出；不输出 traceback，也不输出汇总行 | `143` |

进程被节点抢占或超时 SIGKILL 掉时没有任何收尾，但调度进度行都是立即 flush 的，日志里
仍然保留已经完成到哪个 index。

collection 没有单独的 checkpoint 文件，但每个数据集的产物目录本身就是检查点：中断后用
同一条命令重跑，已经写出 `manifest.json` 且配置、数据集计数与 schema 版本都没变的数据集
会被[跳过语义](outputs.zh.md#覆盖跳过与---force)直接跳过，只重新计算真正没跑完的部分——
即使从头（不带 `--start-index`）重跑整份 worklist 也是安全、廉价的。`--index` /
`--start-index` 的用途是只跑某一段，而不是恢复。

## 完成标记和重跑

一个 shard 内的 `episodes.jsonl`、`events.jsonl`、`config.json` 会先原子写入。`_COMPLETE.json`
最后发布，是这个 shard 可被聚合的 commit marker，内容是 `shard_index`、`num_shards`、
`episode_count`、`dataset`（数据集计数）、`output_schema_version` 和 `created_at`
六个字段——足够 `aggregate` 做 [跳过/报错判定](outputs.zh.md#manifestjson)，不含结果文件的
哈希。注意 shard marker 里的 schema 版本键名是 `output_schema_version`，与最终产物
`manifest.json` 里的 `schema_version` 是同一个数、不同键名。

同一 shard 并发重跑时使用文件锁串行发布。写新 payload 前会移除旧 `_COMPLETE.json`，
因此聚合器不会把半更新目录误认为完成。

## 不完整聚合

默认缺少任意 shard 都会失败，`error:` 行形如
`missing 2 shard(s): shard_0003, shard_0007; rerun them, or pass --allow-incomplete`：

```bash
dfp aggregate --work WORK --output OUT
```

审查部分结果时可显式允许缺失：

```bash
dfp aggregate --work WORK --output OUT --allow-incomplete
```

`--allow-incomplete` 会把缺失的 shard 名单打印到 stdout
（`--allow-incomplete: N shard(s) absent, their episodes are omitted: shard_0003, ...`），
留下需要补跑哪些 shard 的记录。这一行在检查 `--output` 目标之前打印，因此命令随后跳过
或报错时也会先看到它。部分聚合的 `manifest.json` 里 `partition.complete` 为 `false`，
`summary.json` 同步标注；之后想补跑剩下的 shard 再聚合出完整结果，直接对同一个
`--output` 加 `--force` 覆盖即可——`completed_shards` 变化会被判定为「与已有目标不一致」，
所以不加 `--force` 会报错而不是静默合并。

## 失败边界

DFP 区分领域失败与基础设施失败：

| 范围 | 处理方式 |
| --- | --- |
| 单个 Filter 抛异常 | 该 stage 标记 `failed`，继续当前 group 的其他 stage；后续 group 记为 `upstream_failed` 并跳过 |
| 单个 episode 读取/评估失败 | 输出一个 `failed` episode row，继续相邻 episode |
| 某个 Parquet 普通解析错误 | 该文件中的 episode 标记失败 |
| 数据快照在运行中变化 | 中止整个 run/shard，不发布完成标记（`manifest.json`/`_COMPLETE.json`）。变化如果是在 Filter 评估过程中才被发现（例如视频读取），则按「单个 Filter 抛异常」处理 |
| Storage 认证错误、worker 崩溃 | 中止整个 shard |

这种边界使数据质量问题可审计，同时避免基础设施异常被悄悄降级为「坏数据」。

episode 级失败不改变 `dfp run` 的退出码：只要 shard 跑完并发布，退出码就是 `0`，失败数
记录在 `summary.json` 的 `failed` 和进度行的 `failed=` 里。在 k8s 上，一个所有 episode 都
失败的 Job 仍然会显示为完成，需要检查 `summary.json`。`collection process` 把这样的数据集
计为成功。`dfp run-files` 在有 `failed` episode 时以 `1` 退出，见
[文件队列与断点恢复](file-queue.zh.md#输出与退出码)。

Ctrl-C（SIGINT）会中断任何子命令并输出未经脱敏的 traceback，退出码为 `130`；`dfp run`、
`dfp aggregate` 收到 SIGTERM 时不做清理，主进程被信号终止。各子命令的退出码见
[CLI 参考](reference/cli.zh.md#退出码)。
