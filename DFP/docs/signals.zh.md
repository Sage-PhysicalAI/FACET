[English](signals.md) | [简体中文](signals.zh.md)

# 信号预处理

Filter 不直接读取任意 Parquet 列，而是消费命名后的 canonical signals。这样同一套算法能处理不同机器人的 feature 名称、单位和姿态表示。

## 处理顺序

对每个 signal，DFP 按以下顺序处理：

1. 从 `source_key` 读取 `[T, D]` 向量列；
2. 用 `include_dims` 选择并重排维度；
3. 应用逐维 `scale`；
4. 使用显式 `dim_names`，或沿用 LeRobot feature names；
5. 把 orientation group 规范化为连续 rotvec；
6. 保留普通维度中的 NaN/Inf，并记录原始 `finite_mask`；orientation 无效帧写为 NaN；
7. 使用显式 `roles`，或根据名称推断角色。

> Canonical signal 构建依次完成维度选择、缩放、命名、orientation 规范化和 role 推断；保留普通维度中的 NaN 与无穷值、把无效 orientation 帧写为 NaN，并记录原始 finite mask。Reader 从不填充缺失样本，也不做平滑或重采样：一个样本对应 Parquet 里的一行，时间轴由数据集自己的 `fps` 决定。每个下游 slice 都从该 slice 的 raw matrix 重建，因此规范化与有效性判断只依赖该 slice 内的帧。

需要稠密输入的 Filter 必须在自己的 `evaluate()` 内创建局部填充值，并继续让原始 mask 决定证据有效性；不得修改只读的 `episode.signals` 或 `episode.raw`（这些数组由 reader 置为 numpy 只读，意外写入会直接抛错）。

## 维度选择、缩放和命名

```yaml
signals:
  state:
    source_key: observation.state
    include_dims: [0, 1, 2, 6]
    scale: [1.0, 1.0, 1.0, 0.01]
    dim_names: [joint_0.pos, joint_1.pos, joint_2.pos, gripper.pos]
    roles: [joint, joint, joint, gripper]
    orientation: []
```

`scale`、`dim_names` 和 `roles` 的长度必须等于选择后的维度数；`scale` 的每个元素必须是有限数（可以写 int，不能写 bool）。`include_dims` 不允许重复或越界。注意校验时机：显式给出 `include_dims` 时，长度检查在配置加载阶段即执行；`include_dims: null` 时选择后的维度数取决于数据集的 feature 宽度，长度检查与越界检查都推迟到加载数据集元数据之后（运行时）才报错。

## 姿态规范化

支持三种输入表示：

| representation | 输入宽度 | 输出宽度 | 支持单位 | 额外配置 |
| --- | ---: | ---: | --- | --- |
| `rpy` | 3 | 3 | `rad`、`deg` | — |
| `rotvec` | 3 | 3 | `rad`、`deg` | — |
| `quaternion` | 4 | 3 | `rad`、`deg`（不参与计算） | `quat_order: xyzw\|wxyz` |

!!! warning "quaternion 组会压缩维度"
    每个 orientation group 的输出恒为 3 维 rotvec。`quaternion` 组因此把 4 个输入维压成 3 个输出维，该组之后所有维度的 final 索引会整体前移 1。配置 Filter 的 `dims`、`dim_map`、`mandatory_dims` 时，务必以 `dfp inspect` 打印的 final 索引为准，不要按原始 feature 索引推算。

`unit` 的 deg→rad 转换只对 `rpy` 和 `rotvec` 生效。Quaternion 分量不做单位换算，对应维度的 `scale` 必须为 1。`unit` 与 `quat_order` 的取值对所有 representation 都会被校验（即使 `rpy`/`rotvec` 用不到 `quat_order`），只是不影响结果。

### RPY 约定与输出定义

`rpy` 的三个分量依次是 roll、pitch、yaw，采用右手坐标系的 extrinsic x-y-z 顺序：先绕固定的 x 轴转 roll，再绕 y 轴转 pitch，最后绕 z 轴转 yaw，即 `R = Rz(yaw) * Ry(pitch) * Rx(roll)`。

三种表示的输出都是旋转矢量（转轴方向 × 转角），单位是弧度，主值的模长落在 `[0, π]`；恰为 π 时转轴的符号取第一个非零分量为正，使结果唯一。随后做跨 ±π 的连续化：对每个有效样本，在与它同一转轴上加减 2π 整数倍得到的候选里，选取离上一个已接受矢量最近的一个，因此输出矢量的模长可以超过 π。

同一 signal 可以声明多个 orientation group，但相互不得重叠；每个 group 的 `dims` 必须是长度等于输入宽度的连续升序区间，处理时按 `dims[0]` 升序排序。替换后的 final 维名必须在该 signal 内全局唯一，且满足 `^[A-Za-z0-9_.-]+$`——自定义 `output_name` 时注意避免与普通维重名。

```yaml
signals:
  state:
    source_key: observation.state
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        quat_order: xyzw
        output_name: ee
```

上例把选中维度坐标中的 `[3, 4, 5]` 替换为：

```text
ee.rotvec_x
ee.rotvec_y
ee.rotvec_z
```

`output_name` 省略或为 null 时，输出名依次回退：该组各维名（`dim_names` 或 LeRobot feature names）的最长公共点分前缀；没有公共前缀时为 `orient{k}`（k 为按 `dims[0]` 升序的组序号）。

Quaternion 会先归一化并做 hemisphere alignment。一个样本是否有效按表示判定：`quaternion` 要求四个分量都有限且模长大于 `1e-12`，`rpy` 与 `rotvec` 要求三个分量都有限。随后 rotvec 会跨 ±π 分支连续化。

有效性按 slice 计算，并有两种粒度。普通维度：当前 slice 内只要存在至少一个有限值，该维就算有效。orientation group：3 个输出维整组同生共灭，要么同时有效、要么同时无效。Filter 看到的 `valid_dims` 属于它正在评估的 slice；`dfp inspect --episode N` 打印的则是整条 episode 的 `valid_dims`。

组无效有两种原因，写入 `orientation_groups["<组序号>"].invalid_reason`（组序号是按 `dims[0]` 排序后的序号字符串）：

- `no_valid_samples`：该 slice 内没有任何有效样本，输出整列 NaN；
- `branch_ambiguous`：存在无法确定的 ±π 分支跳变。触发条件是：上一个已接受矢量的模长大于 π，当前样本却接近单位旋转（模长小于 0.1 rad），且转轴与上一步相差超过 0.1 rad。此时 3 个输出列保留连续化后的数值，`finite_mask` 仍为 `True`，只有 `valid_dims` 变为 `False`。

同一条目还记录 `jump_indices`（触发 `branch_ambiguous` 的帧下标）与 `large_step_count`（相邻有效样本的已接受矢量之间距离超过 π/2 的次数）。

这些诊断写入 `episodes.jsonl` 每行顶层的 `preprocess` 字段，按整条 episode 计算：`preprocess.signals.<signal>.orientation_groups["<组序号>"]` 与 `preprocess.signals.<signal>.role_conflicts`（后者每项包含 `dim_name` 与命中的 `hits`）。

## Role 推断

未显式填写 `roles` 时，DFP 根据维度名按优先级推断：

| 匹配特征 | role |
| --- | --- |
| `vel` | `velocity` |
| `gripper` | `gripper` |
| `hand`、`finger` | `hand` |
| `joint`、`.pos` | `joint` |
| `roll`、`pitch`、`yaw`、`quat`、`rot` | `ee_rot` |
| `.x`、`.y`、`.z` | `ee_pos` |
| 其他 | `other` |

匹配对名称的小写形式进行。`.x`、`.y`、`.z` 要求前有点号且位于词尾/词边界，不是任意子串匹配。

Role 会影响 `SuddenChangeFilter` 的绝对阈值下限。若名称同时命中多个规则，例如 `gripper.pos` 同时命中 `gripper` 和 `joint`，优先采用上表靠前的 role，并在 `role_conflicts` 中保留诊断信息。`role_conflicts` 只在未显式给出 `roles` 时产生，且只针对非 orientation 输出维。

显式 `roles` 只检查长度和类型，不校验取值。Filter 识别的 role 是 `velocity`、`gripper`、`hand`、`joint`、`ee_rot`、`ee_pos` 与 `other`；Sudden Change 对表外的取值按 `other` 处理。

显式 `roles` 的长度按选择后（orientation 替换前）的维度计，因此 orientation group 覆盖的维也必须填一个占位角色；但这些维的最终角色恒为 `ee_rot`，占位值不会生效。

## 用 inspect 验证布局

```bash
dfp inspect --config CONFIG [--episode N] [overrides...]
```

不带 `--episode` 时，`inspect` 依次打印数据集概要、每个 signal 的最终布局、每个 group 与 stage 的完整配置。下面的输出来自一个七维合成数据集（第 3–5 维是 RPY 姿态，输出名回退为 `orient0`），只演示格式；`config=` 的值是单行 canonical JSON，这里对较长的两行做了省略：

```text
dataset: example_synth  episodes: 2  fps: 30.0
signal state (observation.state) final layout:
  [  0] joint_0.pos  role=joint
  [  1] joint_1.pos  role=joint
  [  2] joint_2.pos  role=joint
  [  3] orient0.rotvec_x  role=ee_rot
  [  4] orient0.rotvec_y  role=ee_rot
  [  5] orient0.rotvec_z  role=ee_rot
  [  6] gripper.pos  role=gripper
  group pre[3:6] -> final[3:6] rpy/rad output=orient0
signal action (action) final layout:
  [  0] joint_0.pos  role=joint
  [  1] joint_1.pos  role=joint
  [  2] joint_2.pos  role=joint
  [  3] joint_3.pos  role=joint
  [  4] joint_4.pos  role=joint
  [  5] joint_5.pos  role=joint
  [  6] gripper.pos  role=gripper
group default:
  stage motionless (MotionlessTrimFilter):
    config={"abs_floor":1e-06,"ceiling":0.3,"drop_all_static":false,...}
  stage sudden_change (SuddenChangeFilter):
    config={"inputs":["state","action"],"min_episode_len":8,"multiplier":1.0,"not_applicable_policy":"keep","scale_accel":6.0,"scale_jerk":6.0,"scale_residual":6.0,"type":"SuddenChangeFilter"}
  stage trend_alignment (TrendAlignmentFilter):
    config={"allow_negative_lag":0,"comparisons":[{"action_semantics":"absolute",...}]
```

- 第一行是数据集名、episode 数与 FPS。
- 每个 signal 先列出 final 维度：下标、维名与 role。orientation group 另起一行 `group pre[a:b] -> final[c:d] <representation>/<unit> output=<name>`（quaternion 组再附带 `quat_order`）：选中维度坐标 `pre` 的 `[a, b)` 被替换为 final 坐标的 `[c, d)`。
- 每个 group 列出它的 stage，以及四层合并后的完整 Filter 配置。

`--episode N` 额外读取指定 episode，在末尾打印每个 signal 的 shape 与整条 episode 的 `valid_dims`（signal 按名称排序）：

```text
episode 1 signal action: shape=(80, 7) valid_dims=[True, True, True, True, True, True, True]
episode 1 signal state: shape=(80, 7) valid_dims=[True, True, True, False, False, False, True]
```

上例中 `state` 的 orientation group 没有任何有效样本（`no_valid_samples`），3 个输出维一起记为 `False`。

`--episode` 指向数据集中不存在的 index 时，`inspect` 在打印完配置后以一行 `error: `（错误信息为空）结束，退出码为 1。指定 episode 读取失败（例如缺少 `source_key` 对应的列）时打印 `episode <N>: read failed: <原因>`，退出码仍为 0。

命令末尾可以追加与 `dfp run` 相同语法的 dotlist 覆盖（dotlist 是命令行末尾的 `a.b=value` 形式参数）。设置 Filter 的 `dims`、`dim_map`、`mandatory_dims` 前，应以这里显示的索引为准。
