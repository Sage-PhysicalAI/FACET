[English](quantile-statistics.md) | [简体中文](quantile-statistics.zh.md)

# 全局 q1/q99 与极值过滤

本页对应 `compute-quantiles` 命令和 `ExtremeValueFilter`。统计与过滤共用 dataset YAML 中的 signal
映射及转换规则，Filter 不维护第二套列映射。从计算统计到把它固定进 run 配置的完整命令见
[端到端示例](../tutorial.zh.md)。

## 配置字段

`dfp compute-quantiles` 只接受一个参数 `--config`，指向统计 YAML。它的顶层字段：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dataset_name` | string | `""` | 必填，不能是空白。记录在产物的 `dataset_name` 和 `provenance` 里，并参与 fingerprint |
| `dataset` | string | `""` | `single` 模式必填：dataset YAML 的路径。相对路径相对于统计 YAML 所在目录 |
| `columns` | mapping | `{}` | `single` 模式必填：信号名到维度下标列表。下标是信号内部的维度下标，必须非空、不重复、在范围内，并且不能是 role 为 `gripper` 的维度 |
| `worklist` | string | `null` | collection worklist 的路径，相对统计 YAML 所在目录。给出时处理 worklist 里全部数据集的根目录；`path_component` 模式必填 |
| `output_uri` | string | `""` | 必填：产物位置，必须以 `.json` 结尾。本地路径相对统计 YAML 所在目录；也可以是 `s3://your-bucket/prefix/q1_q99.json` 或 `mys3:s3://your-bucket/prefix/q1_q99.json`。产物不能落在任何输入根目录之内 |
| `grouping.mode` | string | `"single"` | `single`（全部输入合成一组）或 `path_component`（按设备分组） |
| `grouping.devices` | list[string] | `[]` | `path_component` 模式必填：设备名，非空且不重复。每个设备名是单个路径段，不能含 `/`、`\`、`:` 或空白 |
| `device_configs` | mapping | `{}` | `path_component` 模式必填：键必须与 `grouping.devices` 完全一致，每个值是 `{dataset, columns}`，含义同顶层的同名字段 |
| `expected_rows` | int | `40000000` | 整个统计范围的预计总帧数，决定每列的候选容量。必须 ≥ 1 |
| `tail_fraction` | float | `0.02` | 每端保留的候选比例。必须满足 `0.01 < tail_fraction <= 0.5` |
| `batch_size` | int | `65536` | Parquet 读取和累加器提交的批大小（行）。必须 ≥ 1 |
| `cache_dir` | string | `/tmp/dfp-object-cache` | 对象缓存目录，相对统计 YAML 所在目录 |
| `cache_max_bytes` | int | `21474836480` | 对象缓存上限（字节），即 20 GiB。必须 ≥ 1 |

未知字段、类型不符的字段、`${...}` 插值和凭据形状的键名都会让校验失败。`single` 模式不能声明
`device_configs`；`path_component` 模式不能声明顶层的 `dataset` 和 `columns`，并且必须给出 `worklist`。
全部输入根目录必须非空且互不重复，每个配置的设备至少要有一个根目录，否则报错
`configured device has no input roots`。`expected_rows`、`batch_size`、`tail_fraction` 或
`cache_max_bytes` 不合法时，报错
`invalid expected_rows, batch_size, tail_fraction or cache_max_bytes`。

### 多设备分组

`path_component` 模式把来自不同设备的根目录分开统计。每个根目录按**完整路径段**匹配一个设备名：S3
只匹配对象前缀，不匹配 bucket，也不匹配凭据 section。因此 `device_a_backup` 不等于 `device_a`，名为
`device_a` 的 bucket 也不会让一个根目录被分到 `device_a`。零匹配或多匹配都报错
`device path must match exactly one group`。同一设备内各根目录的信号定义必须一致，不同设备可以使用
不同的信号和维数。

```yaml title="configs/statistics/my_collection.yaml"
dataset_name: my_collection
worklist: /path/to/worklist.json
output_uri: /path/to/statistics/q1_q99.json
grouping:
  mode: path_component
  devices: [device_a, device_b]
device_configs:
  device_a:
    dataset: ../datasets/device_a.yaml
    columns:
      state: [0, 1, 2]
  device_b:
    dataset: ../datasets/device_b.yaml
    columns:
      state: [0, 1, 2, 3]
expected_rows: 3000000
```

`ExtremeValueFilter` 在配置解析时按数据集的 `root_uri` 用同一条规则选组，所以一份分组统计文件可以
配合每个设备各自的 dataset YAML 和同一份 Filter YAML 使用：`dfp collection process` 逐数据集注入
`dataset.root_uri`，Filter 据此选中对应的分组。

worklist 是一次 discovery 的结果，通常混合着多个设备。`scripts/split_worklist_by_device.py` 按同一条
规则把它拆成每个设备一份，拆出的每一份仍然是合法的 worklist，可以分别交给
`dfp collection process --worklist`，配合该设备的 run 配置执行：

```bash
python scripts/split_worklist_by_device.py \
  --worklist /path/to/worklist.json \
  --devices device_a device_b \
  --output-dir /path/to/worklists
```

它写出 `/path/to/worklists/device_a.json` 和 `/path/to/worklists/device_b.json` 并打印这两个路径。每个
文件里 `datasets` 只含该设备的条目，`index` 从 0 重新连续编号，`discovery.discovered_v3` 相应改写；
跳过计数描述的是最初那次 discovery。任一设备在 worklist 里没有数据，或目标目录里已有同名文件时，
脚本直接报错，不会覆盖。

## 实现流程

1. 严格校验统计 YAML，字段见「配置字段」。`single` 模式引用一份 dataset YAML 和 columns；
   `path_component` 模式声明设备列表，并为每种设备指定 dataset YAML 和 columns。
2. 确定完整输入范围：不指定 worklist 时只处理 dataset 的一个 LeRobot V3 根目录；
   指定时处理 worklist 的全部根目录。没有自动 train/val 选择，必须由输入范围决定。
3. 按完整路径段识别设备，规则见「多设备分组」。零匹配、多匹配、某配置设备没有数据均报错。
4. 读取各根目录元数据，校验选中列、排除夹爪。同设备内的信号转换定义、最终名字、role、
   维度顺序必须一致；不同设备允许使用不同信号和不同维数。输入快照进入 fingerprint。
5. 每列两端容量为 `ceil(expected_rows * tail_fraction) + 2`，默认 `tail_fraction: 0.02`。
   `expected_rows` 是整个统计范围的统一预计帧数，各组用同一个容量，不用手工估算组内比例。
   容量按需填充；组间依次扫描，上一组完成后释放候选数组，避免所有设备候选同时驻留。
6. 按物理 Parquet 文件顺序读取，S3 对象流式下载到有容量限制的磁盘缓存；
   文件内部用 `batch_size` 行读取必要原始列。仍组装完整 episode，以复用旋转连续化等转换。
   因此 batch_size 不是总内存上限；还需容纳元数据、一个 episode 和临时数组。
7. `build_signal` 按 dataset YAML 生成规范化信号，选择 columns，原始无效值不参与统计。
   短 episode 积攒成批次后提交累加器。每列保留最小/最大候选，按实际有限值数量计算线性分位数：
   候选就是容量规定的两端各 `capacity` 个有限值，`count` 记录全部有限值的个数，分位数位置为
   `(count - 1) * q`，在对应一端的候选上线性插值。
8. 全部组、全部列成功后写出一个完整的 JSON 文件，文件名由 `output_uri` 决定。本地文件用临时文件
   加硬链接创建，不覆盖已有文件；S3 使用带 `IfNoneMatch: "*"` 的单对象 PUT，目标位置已有内容不同
   的对象时拒绝覆盖。兼容对象存储必须支持条件写入；不支持时明确失败，不回退到无条件覆盖。
9. 命令打印最终文件的 `statistics_sha256`。把 URI 和这个摘要填入 Filter YAML，见「在 Filter 里
   固定统计文件」。
10. 配置解析时 Filter 加载并校验文件摘要；在 collection 的 root_uri 覆盖后，按同一规则选组。
    校验信号 spec，运行初始化时再校验最终维度名和 role；任一不匹配就失败。
11. 每列计算 `[q1-alpha*(q99-q1), q99+alpha*(q99-q1)]`。默认 alpha=0.1，YAML 可覆盖。
    所有列统一使用该公式；`q1 == q99` 时区间为 `[q1, q1]`。
    边界值保留；任一选中列越界则整帧标坏。默认 NaN/Inf 标坏。
12. 沿用现有 StageResult、keep_segments、events 和失败语义，不改写原始视频/Parquet。

统计任务不跳过坏输入后发布不完整结果：读取失败、无有效列、候选容量不足、鉴权错误均失败退出。
某一列没有任何有限值时报错 `selected column has no finite samples`；实际帧数远超 `expected_rows`、
分位数位置落在保留的候选之外时报错
`tail capacity insufficient for actual count; increase expected_rows and rerun`。Filter 的 episode/文件级
问题沿用 runner 的失败语义：局部失败记录 failed，其他工作项继续；映射校验、鉴权和输入快照变化直接上抛。
不存在“异常就算 PASS”。

输入快照和参数都不变时重复执行，会核验完成文件并复用，不重新扫描数值数据，规则见「复用规则」。
修改输入、配置或数值转换实现后使用新的 `output_uri`；代码版本本身不进入 fingerprint。

## JSON 格式（format_version=2）

下面仅展示一组一列；实际 `groups` 里包含全部分组，每组的 `signals` 包含全部选中信号。`spec` 是程序
生成的完整转换定义，不要手写或修改；其中 `include_dims` 是原始列选择，`dims` 是规范化后的列选择，
`names` 和 `roles` 则是该信号全部维度的名字与角色。

```json
{
  "format_version": 2,
  "dataset_name": "my_dataset",
  "method": "linear",
  "grouping": {"mode": "single", "devices": []},
  "total_frames": 101,
  "capacity_per_tail": 5,
  "groups": {
    "default": {
      "total_frames": 101,
      "signals": {
        "state": {
          "spec": {
            "source_key": "observation.state",
            "include_dims": null,
            "scale": null,
            "dim_names": null,
            "roles": null,
            "orientation": []
          },
          "names": ["joint_0.pos", "gripper.pos"],
          "roles": ["joint", "gripper"],
          "dims": [0],
          "quantiles": {"0": {"q1": 1.0, "q99": 99.0, "count": 101}}
        }
      }
    }
  },
  "fingerprint": "<输入快照、分组和统计定义的摘要>",
  "payload_sha256": "<排除本字段后的内容摘要，用于复用检查>",
  "provenance": {}
}
```

`provenance` 就是计算 fingerprint 所用的那个对象，包含 `dataset_name`、`grouping`、`statistics`
（`expected_rows`、`tail_fraction`、`batch_size` 三个参数）、`signals`（每个分组、每个信号的 `spec`、
`names`、`roles`、`dims` 契约）、`inputs`（每个分组各根目录的 `root_uri` 及其输入对象快照；S3 根目录
的 URI 带 section 前缀）和 `duplicate_episode_policies`。`fingerprint` 是这个对象的 SHA-256；
`payload_sha256` 是整个文件去掉它自身之后的摘要。`cache_dir`、`cache_max_bytes` 与代码版本都不进入
fingerprint。

Filter 的 `statistics_sha256` 是**整个文件字节**的摘要，取命令打印的值，不要误用文件内的 `fingerprint`
或 `payload_sha256`。

每个根目录扫描完时，stdout 打印一行
`Quantile computation scanned <帧数> group frames: <root_uri>`，
帧数是该分组到此时为止的累计值。全部成功后打印 `statistics_sha256: <64 位十六进制>`，
随后是 `quantiles complete: <output_uri>`。本地产物文件由 `mkstemp` 创建，权限为 `0600`。计算期间
任务在 `cache_dir` 里持有一个以 `output_uri` 摘要命名的 `.quantiles.lock` 文件锁，同一个输出只有一个
进程在计算。

### 复用规则

`output_uri` 指向的位置已有文件时，任务不扫描数据，只校验这个文件：

| 检查 | 不通过时 |
| --- | --- |
| `format_version` 为 2，且 `fingerprint` 与本次一致 | `statistics output differs; use a new output_uri` |
| 去掉 `payload_sha256` 后的内容摘要等于 `payload_sha256` | `statistics artifact checksum mismatch` |
| 文件字节与按规范格式重新序列化的结果相同 | `statistics artifact changed during reuse` |

全部通过则复用该文件并打印它的 `statistics_sha256`。`format_version` 不是 2 的文件同样被拒绝，需要换
一个新的 `output_uri` 重新计算。写出新文件时同理：目标位置已有内容不同的文件就拒绝，只有字节完全相同
才视为成功。`compute-quantiles` 没有单独的发布子命令；`run`、`aggregate`、`run-files` 的 `--output`
都是本地目录。

### 在 Filter 里固定统计文件

`ExtremeValueFilter` 的配置字段：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `statistics_uri` | string | `""` | 必填：统计文件的位置。本地路径相对于 filter YAML 所在目录；也可以是 `s3://your-bucket/prefix/q1_q99.json` 或 `mys3:s3://your-bucket/prefix/q1_q99.json` |
| `statistics_sha256` | string | `""` | 必填：整个统计文件字节的 SHA-256，64 位小写十六进制，取 `compute-quantiles` 打印的值。没有隐式刷新 |
| `alpha` | float | `0.1` | 区间向外扩大的比例，必须有限且 ≥ 0 |
| `filter_nonfinite` | bool | `true` | 为 `true` 时，选中维度上出现 NaN/Inf 的帧也被标坏 |
| `not_applicable_policy` | string | `"filter"` | 没有任何可分析的维度时（`na_reason` 为 `no_valid_dimensions`）按此策略处理 |

每次解析配置（`dfp inspect`、`dfp run` 等）Filter 都会做下面的检查，任一失败即报错，不会带着错误的
阈值继续运行：

1. `statistics_uri` 非空，且 `statistics_sha256` 匹配 `[0-9a-f]{64}`，否则报
   `statistics_uri and pinned statistics_sha256 are required`。
2. 读取文件并比对整文件摘要，否则报 `artifact SHA-256 mismatch`。文件在 S3 上时，这一步需要网络和凭据。
3. 文件的 `format_version` 为 2 且 `method` 为 `linear`，否则报 `unsupported quantile artifact`。
4. 按数据集的 `root_uri` 选组，并要求文件里的分组与 `grouping` 定义一致。
5. 每个统计信号在 dataset YAML 里存在，且 `spec` 与 dataset YAML 的信号定义完全一致，否则报
   `statistics signal specification mismatch`；维度必须合法且不含夹爪；`q1`、`q99` 有限并满足
   `q1 <= q99`，`count >= 1`。
6. 运行初始化时再校验信号的最终维度名和 role 与统计文件一致，否则报 `statistics layout mismatch`。

运行时每个选中维度按 `[q1 - alpha*(q99 - q1), q99 + alpha*(q99 - q1)]` 判定，见「实现流程」第 11 步。
metrics 里每个维度记录 `lower`、`upper` 和 `flagged`；`filter_nonfinite: false` 时，无效维度记为
`skipped: invalid_dimension`。顶层记录 `flagged_frames`、`statistics_sha256`、`statistics_group` 和
`statistics_dataset`。

## 典型测试 Case 1：单设备统计和区间边界

测试：`tests/unit/test_grouped_quantiles.py::test_single_group_exact_quantiles_and_alpha_boundary`。

1. 生成真实 LeRobot V3 小数据集，一个 Parquet 中包含两个 episode（50 帧和 51 帧）。
2. state 第 0 列为 0..100，action 第 0 列为 10..110；夹爪不选中。
3. 预计总行数 101，batch_size=17，两端各保留 `ceil(101*0.02)+2=5` 个值。
4. q1 的零基位置 `(101-1)*0.01=1`；q99 位置为 99。
   因此 state 得到 q1=1、q99=99；action 得到 q1=11、q99=109；两列 count 均为 101。
5. 保存 JSON，按 SHA-256 重新加载，校验同一 dataset spec/layout。
6. 默认 alpha=0.1：state 允许 [-8.8,108.8]，action 允许 [1.2,118.8]。
7. 送入六帧；测试中边界直接按相同公式计算，避免浮点字面量造成歧义：

| 帧 | state | action | 结果 |
|---|---:|---:|---|
| 0 | 下边界 | 50 | 保留 |
| 1 | 上边界 | 50 | 保留 |
| 2 | 下边界减 0.01 | 50 | state 越界 |
| 3 | 上边界加 0.01 | 50 | state 越界 |
| 4 | NaN | 50 | 原始值无效 |
| 5 | 50 | 200 | action 越界 |

8. 最终 keep_segments 为 `[[0,2]]`，flagged_frames=4。事件为 state 的 `[2,5)` 和 action 的 `[5,6)`。
   证明统计跨 episode 聚合，过滤独立比较 state/action，边界包含，任一列异常会标记整帧。

## 典型测试 Case 2：合成数据按设备跨任务统计

测试：`tests/unit/test_grouped_quantiles.py::test_grouped_tasks_merge_and_filter_selects_root_after_override`。

1. 建立三个真实的小型 LeRobot 根目录，每个 101 帧、两个 episode：
   `tasks/device_a/task_a` 的 state 为 0..100；
   `tasks/device_a/task_b` 为 100..200；
   `tasks/device_b/task_c` 为 1000..1100，并具有不同的列宽。
2. collection discovery 生成一个包含三个根目录的 worklist。
3. 统计声明 devices=[device_a,device_b]，分别引用各自映射。总帧数 303，两端每列容量均为 9。
4. device_a 的两个任务进入同一组：202 帧，包含重复值 100。
   排序位置为 2.01 和 198.99，state q1=2.01、q99=197.99。
   device_b 单独得到 q1=1001、q99=1099；不会被 device_a 的低数值污染。
5. 两组写入一个 JSON。过滤使用一个共用 Filter YAML。
6. 模拟 collection 的 dataset.root_uri 覆盖，device_a 的根目录自动选 device_a 统计；
   换成 device_b 的 dataset YAML 并指向 device_b 的根目录时自动选 device_b，并完成真实 run_shard。
7. 最后故意把 device_b 的 state 映射改成 action 字段；初始化拒绝 spec 不一致，不能用错阈值继续跑。

此外覆盖：路径零/多匹配、空设备组、损坏 Parquet 不发布部分统计、全 NaN/容量不足、
S3 输出再按摘要读取、条件写竞争、鉴权失败、结果复用/篡改、子 worklist 格式，以及已有串行/进程池一致性。

## 完整执行示例

从计算统计、读取摘要到用 dotlist 把摘要传给 `dfp run` 的完整命令见[端到端示例](../tutorial.zh.md)。

多设备分组的回归测试在 `tests/unit/test_grouped_quantiles.py`。
