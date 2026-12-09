[English](configuration.md) | [简体中文](configuration.zh.md)

# 配置一个数据集

DFP 把配置拆成三层，使通用 Filter 参数、数据集语义和一次运行的执行方式可以独立复用。

```text
configs/
├── filters/       # 算法默认值
├── datasets/      # 数据位置、信号语义、数据集专属覆盖
└── runs/          # 本次 pipeline、分片和 executor
```

仓库自带的 `configs/runs/20260721_so101.yaml`（配合 `configs/datasets/svla_so101_pickplace.yaml`）是一套可以直接运行的示例；下文用占位符说明每个字段的写法。

## 合并顺序

同一个 Filter 参数从低到高按下列优先级合并：

1. `configs/filters/<filter>.yaml`；
2. dataset YAML 的 `filter_overrides.<stage>`（键必须是 pipeline 中声明的 stage 名，出现未知键会直接报错）；
3. run YAML 的 `pipeline.<stage>.overrides`；
4. CLI dotlist：`pipeline.<stage>.<parameter>=...`。dotlist 是命令行末尾的 `a.b=value` 形式参数。

所有层都经过严格 schema 检查。未知字段、错误类型、OmegaConf 插值和疑似凭据字段会直接报错。

Filter YAML 可以带一个 `type` 字段；它必须与 stage 声明的 `type` 相同，否则报错。

## Run YAML

```yaml title="configs/runs/my_run.yaml"
dataset: ../datasets/my_robot.yaml
output_root: /path/to/outputs/my_robot

partition: {num_shards: 1}
executor: {kind: serial, workers: 1}

pipeline:
  - group: trim
    stages:
      motionless:
        type: MotionlessTrimFilter
        config: ../filters/motionless.yaml
  - group: quality
    stages:
      sudden_change:
        type: SuddenChangeFilter
        config: ../filters/sudden_change.yaml
      trend_alignment:
        type: TrendAlignmentFilter
        config: ../filters/trend_alignment.yaml
min_slice_frames: 1
```

> Group 按声明顺序执行。同一 group 内的 stage 独立评估相同的输入 slices（slice 是交给 Filter 评估的一段连续帧区间），帧级保留区间在 group 末尾求交。Group 与 stage 名称必须匹配 `[A-Za-z0-9_-]+`；两者在一次 run 内唯一，stage 名称还跨 group 全局唯一。Dotlist 按前缀路由：`dataset.` 前缀进 dataset 层（如 `dataset.name=`、`dataset.root_uri=`），`pipeline.<stage>.<parameter>` 进对应 stage 的 Filter 层，其余键一律按 RunSchema 进 run 层——因此除 `min_slice_frames` 外，`output_root=`、`partition.num_shards=`、`executor.kind=`、`executor.workers=` 乃至 `dataset=`（重指 dataset YAML 路径）都可以覆盖。`pipeline.<stage>.<parameter>` 是受支持的 Filter 覆盖形式；通过 dotlist 改写 group 的顺序或成员不受支持。

每个 group 完成后，DFP 从该 group 保留区间对应的 raw matrix 重建下游 slices。因此 group 顺序是行为语义；同一 group 内的 stage 书写顺序不影响结果。

> `pipeline` 必须是 list，dict 式写法会被拒绝。输出 schema 的版本号是 `dfp/io/results.py` 中的 `OUTPUT_SCHEMA_VERSION`；group 顺序、边界、名称和 `min_slice_frames` 都写入 resolved config，并参与重跑比对。

### 训练采样边界

DFP 只发布半开 `keep_segments`，不接收 prediction horizon、observation
history 或采样 stride，也不计算训练样本起点。训练仓库必须使用自己的模型
配置在每个 kept segment 内独立计算起点。run YAML 中不接受名为 `window` 的字段，
严格 schema 会拒绝它。

## Dataset YAML

```yaml title="configs/datasets/my_robot.yaml"
name: my_robot
root_uri: /path/to/datasets/my_robot
duplicate_episode_policy: error
review_video_key: null

signals:
  state:
    source_key: observation.state
    include_dims: null
    scale: null
    dim_names: null
    roles: null
    orientation: []
  action:
    source_key: action

filter_overrides:
  sudden_change:
    inputs: [state, action]
  motionless:
    inputs:
      score: [state]
      diagnostic: [action]
  trend_alignment:
    comparisons:
      - name: joint_abs
        state_signal: state
        action_signal: action
        dims: [0, 1, 2, 3, 4, 5]
        dim_map: null
        action_semantics: absolute
        action_timing: leads_state
        delta_compare_mode: integrate
        mandatory_dims: [0, 1, 2, 3, 4]
        optional_dims: [5]
        skip_dims: []
        gripper_dims: [5]
        threshold: null
        gripper_threshold: null
        not_applicable_policy: null
        low_motion_policy: null
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 必填 | 数据集名，作为输出目录名；允许的字符是 `^[A-Za-z0-9_.=-]+$`，且不能是 `.` 或 `..` |
| `root_uri` | string | 必填 | 本地目录或 S3 路径，见[数据集路径](#数据集路径) |
| `duplicate_episode_policy` | `error\|first\|last` | `error` | 重复 episode 的解析策略 |
| `signals` | mapping | 必填 | 命名 canonical signal 到其 spec 的映射，至少一个；写法见[信号预处理](signals.zh.md) |
| `review_video_key` | string / null | `null` | 复核定位使用的视频 feature 键，例如 `observation.images.cam`；见下文 |
| `filter_overrides` | mapping | `{}` | 以 stage 名为键的 Filter 参数覆盖；出现 pipeline 中没有的 stage 名会报错 |

`review_video_key` 选出用于人工复核的视频视角。设置后，DFP 为每条 episode 定位该视角的视频：`episodes.jsonl` 的每行带有 `video_segments`（视频 URI、帧范围与时间范围），事件带有 `video_key`、`video_uri` 与 `video_time_range`。为 `null` 时 DFP 依次回退：所有 Filter 配置的 `video_keys` 合起来恰好只有一个时用它；否则数据集恰好只有一个视频 feature 时用它；都不满足时不做复核定位，`video_segments` 为空列表。定位失败只记录在 `video_error` 或事件的 `error_reason` 里，不改变 Filter 判定。

`low_motion_policy` 可以写在 stage 级或单个 comparison 上。它只作用于一种特定的 `not_applicable` 情形：comparison 的所有
mandatory 维都因 `low_motion` 被跳过。运动幅度取 state 与 action 的最大值，因此这
种情形意味着两侧一致认定该臂静止（例如单臂任务中不动的那条臂），属于一致性证据而
非证据缺失。设为 `keep` 可放行这类 episode。其余 `not_applicable` 情形（维度无效、
轨迹过短、无有效相关性等）由 `not_applicable_policy` 决定。

comparison 的 `low_motion_policy` 为 `null` 时，先继承 stage 级的 `low_motion_policy`；stage 级也是 `null` 时，再继承该 comparison 的 `not_applicable_policy`。comparison 的 `not_applicable_policy` 为 `null` 时继承 stage 级的 `not_applicable_policy`。

### 数据集路径

本地目录可以写绝对路径（例如 `/path/to/datasets/my_robot`），也可以写相对路径。`~` 与环境变量（`$VAR`）不会展开。相对路径的解析基准分两类：`root_uri` 按执行命令时的当前目录解析（例如 `datasets/my_robot`）；引用其他文件的字段按所在 YAML 的目录解析，包括 run YAML 中的 `dataset` 与 `config`、Filter YAML 中的 `statistics_uri` 与 `arm_bases_uri`、statistics YAML 中的 `dataset`、`worklist`、`output_uri` 与 `cache_dir`。S3 使用：

```yaml
root_uri: mys3:s3://your-bucket/prefix
```

`mys3` 是 S3 凭据文件中一个 section（配置块）的名字。section 前缀可以省略（直接写 `s3://your-bucket/prefix`），此时使用文件的 `DEFAULT` 段。

S3 凭据文件是 INI 格式，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`。DFP 只从这个文件读取凭据，不使用 AWS 凭据链。每个 section 可用的键：

| 键 | 必填 | 说明 |
| --- | --- | --- |
| `access_key`、`secret_key` | 是 | 缺少任意一个时，建立连接前就报错 |
| `host_base` 或 `endpoint` | 否 | S3 端点。两者都写时 `host_base` 优先；都没写时端点交给 botocore 按默认规则解析（AWS S3 的默认端点） |
| `verify_ssl` | 否 | 默认 `true`，校验服务端证书；设为 `false` 的含义见下文 |

凭据不能写进 YAML：疑似凭据的字段名在所有配置层都会被拒绝。S3 URI 不能带 query、fragment、空白字符或 userinfo。

section 里的 `host_base`（或 `endpoint`）如果没写 scheme，会按 `https://` 连接。
明文网关必须显式写成 `http://host:port`，避免凭证和数据被静默降级到明文传输。

TLS 证书校验默认开启。只有当 HTTPS endpoint 的证书链无法由运行环境验证、且连接
目标已经通过其他方式确认可信时，才应在对应 section 中设置 `verify_ssl = false`：

```ini
[mys3]
verify_ssl = false
```

该设置只影响所在 section，并不会把 HTTPS 降级为明文；但会跳过服务端证书身份校验，
因此不应作为全局配置或用于公网 endpoint。

校验开启时使用哪个 CA 包由运行环境决定：`AWS_CA_BUNDLE`、`REQUESTS_CA_BUNDLE`
或 `~/.aws/config` 的 `ca_bundle` 任选其一，都没有配置才退回默认的 certifi 包。
内部 CA 签发的 endpoint 应当配置其中之一，而不是改用 `verify_ssl = false`。

### 重复 episode

`duplicate_episode_policy` 可取：

| 值 | 行为 |
| --- | --- |
| `error` | 发现重复 `episode_index` 时终止，推荐默认值 |
| `first` | 使用元数据中第一次出现的记录 |
| `last` | 使用最后一次出现的记录 |

## 重跑比对

DFP 不计算配置 ID。判断一次 `run`/`aggregate` 调用是不是"同一个结果"，靠比较写入
`manifest.json`/`config.json` 的 resolved config（已经过全部层合并与 dotlist 覆盖）与数据集计数：

- resolved config 包括 dataset（`name`、`root_uri`、`review_video_key`、`duplicate_episode_policy`、`signals`）、`partition.num_shards`、group 顺序与各 stage 的最终配置，以及 `min_slice_frames`；
- 数据集计数只比较 `episodes` 与 `frames` 两个数；`meta_files` 只记录，不参与比较；
- `executor.kind`、worker 数量、`output_root` 与 `shard_index` 不在比较范围内，它们只影响执行方式。

schema 版本不一致也视为不同的结果。完整的字段列表、
跳过/报错/`--force` 三态见[理解输出](outputs.zh.md#manifestjson)。
