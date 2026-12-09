[English](fk-consistency.md) | [简体中文](fk-consistency.zh.md)

# FK Consistency Filter

`FKConsistencyFilter` 从记录的关节位置计算末端位姿（forward kinematics，FK），再与数据中的 EE pose 比较。URDF 模型使用本仓库内置的 NumPy/标准库实现；MJCF 模型使用官方 `mujoco` 包。除 MJCF 模型所需的 `mujoco` 外，它不依赖其他运动学或深度学习库，也不会修改原始 Parquet。

`mujoco` 是可选依赖（`pip install '.[mjcf]'`），只有 MJCF 模型才需要它；URDF 模型和其他 Filter 在没有 MuJoCo 的环境里照常工作。

FK 是显式可选的。和其他 Filter 一样，在 run YAML 的 `pipeline` 里声明，并放在最后一个 group：

```yaml
pipeline:
  # ... trim / quality group
  - group: fk
    stages:
      fk_consistency:
        type: FKConsistencyFilter
        config: ../filters/fk_consistency.example.yaml
```

`config` 是相对 run YAML 的路径；这里指向 `configs/filters/fk_consistency.example.yaml`（run YAML 位于 `configs/runs/` 下）。

FK 依赖上游 group 裁剪后的帧段，因此应声明为最后一个 group。不声明该 group 时不会执行任何 FK 计算，现有 pipeline 完全不受影响。

模型内容的 SHA-256（`model_sha256`）和解析为绝对路径的 `model_path` 都写入 resolved config（合并全部配置层并解析路径后的最终配置），并一起参与 `run` 与 `aggregate` 的重跑一致性比对——`aggregate` 要求同一 work root 下各 shard 的 `config.json` 完全相同。因此模型内容变化（hash 变化）或模型文件所在目录变化（绝对路径变化，例如另一台机器上的另一个 checkout 目录）都会被判为配置不一致。

## 模型与后端

使用规范字段 `model_path`、`model_format` 和 `model_sha256`：

```yaml
model_path: ../../assets/robots/yam/yam_fk.xml
model_format: auto
model_sha256: null
```

相对 `model_path` 会相对于 filter YAML 本身解析。上面的路径相对 `configs/filters/` 下的 filter YAML，指向仓库内置的示例 MJCF 模型（见文末）。`model_format: auto` 只根据 XML 根元素识别 `<robot>`（URDF）和 `<mujoco>`（MJCF）；也可以显式指定 `urdf` 或 `mjcf`，与 XML 根元素不符时报错。

`model_path` 是必填字段；arm 内的模型关节名写在 `model_joint_names`。

URDF 的 hash 是该 URDF 文件的 SHA-256。MJCF 的 `model_sha256` 覆盖主 XML 及递归 `<include>` 的 XML 字节和逻辑路径；mesh、texture 等外部资源字节不参与 hash。`<include file=...>` 一律相对**主 MJCF 文件**所在目录解析，嵌套 include 也是如此，与 MuJoCo 编译器一致。替换受 hash 覆盖的模型内容会改变 resolved config 里的 `model_sha256`：对同一个 `--output`/`--work` 目标重跑会被判定为配置不一致而报错，避免旧模型算出的产物被新模型的结果悄悄覆盖，除非显式加 `--force`。

同时写死 `model_format` 和 `model_sha256` 后，配置解析阶段允许模型文件缺席：`dfp inspect` 因此可以在没有该模型文件的机器上解析配置，模型缺失会推迟到 `run` 真正加载模型执行 FK 时才报错；文件存在时仍会读取并校验 hash。`model_format: auto` 或 `model_sha256: null` 时要求文件可读。

模型的实际加载发生在 filter **构造期**（stage 启动时）：joint 名、EE/base target 以及"每个映射 joint 都必须影响 `ee_link`"的检查都在这一步完成，失败统一报 `<stage>: FK startup failed: ...`，而不是等到 evaluate 才暴露。

## 配置参数

Stage 级参数（`configs/filters/fk_consistency.example.yaml` 为模板；模板把 `min_valid_samples` 设为 8，下表给出的是 schema 默认值）：

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `filter` | 所有 arm 都无证据（NA）时保留还是过滤 |
| `model_path` | str | 必填 | FK 模型路径，相对 filter YAML 解析 |
| `model_format` | str | `auto` | `auto` / `urdf` / `mjcf` |
| `model_sha256` | str / `null` | `null` | 写死后配置解析阶段允许模型文件缺席 |
| `frame_stride` | int | `1` | 采样步长，必须是 `>= 1` 的整数 |
| `max_samples` | int / `null` | `null` | 每条 episode 的采样帧上限；null 检查所有 strided frame。非 null 时必须是 `>= 1` 的整数，且 `>= min_valid_samples` |
| `min_valid_samples` | int | `1` | **逐 arm** 判定：该 arm 有效样本数低于此值时记 `insufficient_valid_samples`，成为 not-applicable。必须是 `>= 1` 的整数 |
| `threshold_statistic` | str | `median` | 阈值比较的统计量，只接受 `median` / `max` |
| `trans_threshold` | float | `0.05` | 平移误差阈值（米），必须有限且 `>= 0` |
| `rot_deg_threshold` | float | `15.0` | 旋转误差阈值（度），必须有限且 `>= 0` |
| `filter_on_invalid_samples` | bool | `true` | 见下 |
| `arms` | list[arm] | 必填非空 | arm 列表 |

`filter_on_invalid_samples: true` 时，只要该 arm 存在被跳过的不可用采样帧，就追加 `invalid_samples` 这条过滤原因。这条规则只对至少有一个有效样本的 arm 生效（代码条件是“有效样本数 ≥ 1”，而不是“达到 `min_valid_samples`”）：完全没有有效样本的 arm 走 not-applicable，不会因此被过滤；有效样本数大于 0 但低于 `min_valid_samples`、且存在不可用采样帧的 arm，`status` 为 `filter`、`reasons` 含 `invalid_samples`、`na_reasons` 同时含 `insufficient_valid_samples`。只要另有一个 arm 有证据，整条 episode 就会被过滤。

Arm 级参数：

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `name` | str | 必填 | arm 名，stage 内唯一 |
| `joint_signal` / `ee_signal` | str | 必填 | 关节与 EE pose signal 名，必须在 dataset YAML 中声明 |
| `joint_dims` | list[int] | 必填非空 | 关节维索引（非负整数、不得重复），长度须与 `model_joint_names` 一致 |
| `model_joint_names` | list[str] | 必填 | 模型 joint 名（不得重复），按 `joint_order` 重排后的位置对应 |
| `joint_order` | list[int] / `null` | `null` | 重排；若给出，必须是 `0..n-1` 的一个排列（n 为 `joint_dims` 长度）。见"判断方法" |
| `joint_signs` | list[float] / `null` | `null` | 符号翻转；若给出，长度须与 `joint_dims` 一致且全部有限 |
| `ee_link` | str | 必填 | EE target 名 |
| `ee_target_type` | str | `auto` | `link` / `body` / `site` / `auto` |
| `base_link` | str / `null` | `null` | base target 名；`logged_frame: base` 时必填 |
| `base_target_type` | str | `auto` | `link` / `body` / `site` / `auto` |
| `logged_frame` | str | `world` | logged pose 的参考系，`world` / `base` |
| `position_dims` | list[int] | `[0, 1, 2]` | EE signal 中的平移三列 |
| `rotation_dims` | list[int] | `[3, 4, 5]` | EE signal 中的 rotvec 三列 |
| `tcp_offset_fk` | list[float] / `null` | `null` | 附加 TCP 偏移，3 个有限数 |
| `ee_rotation_offset` | list[list[float]] / `null` | `null` | 必须是真正的旋转矩阵（正交、行列式 +1），整数矩阵可以直接写 |
| `trans_threshold` / `rot_deg_threshold` | float / `null` | `null` | **per-arm 阈值覆盖**（有限且 `>= 0`）；null 回落到 stage 级同名阈值 |

`position_dims` 与 `rotation_dims` 各须含 3 个互不重复的非负整数，两组之间也不重叠。运行期（`inspect` / `run` 读取数据集元数据后）还会检查 `joint_dims` 与 EE pose 的维度索引不超出对应 signal 的最终维度数。

## 输入要求

Dataset YAML 需要分别声明关节和 EE pose signal：

```yaml
signals:
  joint:
    source_key: observation.states.joint_position
  ee_pose:
    source_key: observation.states.end_effector
    orientation:
      - dims: [3, 4, 5]
        representation: rpy
        unit: rad
        output_name: ee
```

Filter 中的 EE pose 使用 canonical `[x, y, z, rotvec_x, rotvec_y, rotvec_z]`。如果源数据是 RPY 或 quaternion，必须通过 signal orientation group 先转换为 rotvec：`rotation_dims` 必须正好是某个 orientation group 的 rotvec 输出三列，否则 runtime 校验会直接拒绝该配置，而不是把原始 RPY 当成旋转向量读。

## 判断方法

对每个机械臂和确定性采样帧：

1. 按 `joint_dims` 取值，再依次应用 `joint_order` 和 `joint_signs`；
2. 沿模型运动学计算 `ee_link` 位姿；
3. 可选应用 EE rotation offset 和 TCP offset；
4. 若 logged pose 是 base-relative，将 FK 转到 `base_link` 坐标；
5. 计算平移 L2 误差和旋转角误差；
6. 根据 `threshold_statistic` 指定的误差统计量（中位数或最大值）作出 pass/filter 决策。

这三项配置的作用次序决定了它们的下标含义：`joint_order` 先重排，`joint_signs` 再作用于重排后的位置，最后才把 `model_joint_names` 按位对应上去。也就是说 `model_joint_names[i]` 描述的是 `joint_dims[joint_order[i]]` 这一维，`joint_signs[i]` 缩放的同样是重排后的第 `i` 位，而不是 `joint_dims[i]`。signal 本身已按模型 joint 顺序排列时，两者都保持 `null`。

默认阈值是平移 `0.05 m`、旋转 `15°`，按 `threshold_statistic` 指定的统计量判定，默认取误差中位数。任一**有证据的** arm 失败会过滤整个 slice/episode；证据不足的 arm 记为 not-applicable，只有当所有 arm 都没有证据时整个 stage 才走 `not_applicable_policy`。这样单条未接传感器的手臂不会把整条 episode 变成 FILTER 而绕过 `not_applicable_policy: keep`。

`threshold_statistic` 决定阈值比较的是哪个误差统计量。`median`（默认）比较的是误差中位数，因此允许
多达一半的采样帧超出阈值；`max` 比较的是误差最大值，要求**每一个采样帧**都在阈值内。

两种口径都只统计有效采样帧，被跳过的不可用帧不计入任何一个。因此 `max` 的保证范围是**可验证的采样帧**，
而不是 episode 的每一帧：在 `frame_stride: 3`、`max_samples: 64` 下，一段 900 帧的 segment 只有 64 帧
被检查。要逼近逐帧保证，需要把 `frame_stride` 设为 1、`max_samples` 设为 null。

`filter_reasons` 里的原因串随统计量变化（`trans_max>0.02` / `trans_median>0.05`），读结果即可知道口径。

`ee_rotation_offset` 必须是真正的旋转矩阵（正交、行列式 +1），整数矩阵可以直接写。`model_joint_names` 里的每个 joint 都必须位于驱动 `ee_link` 的运动链上；映射到别处的 joint 会在启动时报错，而不是静默产出一个恒定位姿。

`max_samples: null` 检查所有 strided frame；有限值会在整条 episode 上均匀采样，并包含尾部，不会只检查开头。`max_samples: 1` 取中间一帧而不是首帧。`max_samples` 必须 `>= min_valid_samples`，否则任何 episode 都凑不齐证据，该矛盾在配置解析阶段即被拒绝。

## 输出

结果进入已有 `episodes.jsonl`：

```json
{
  "stages": {
    "fk_consistency": {
      "status": "pass",
      "slices": [{
        "metrics": {
          "preprocessing": {"interpolation": "none"},
          "threshold_statistic": "median",
          "model_format": "mjcf",
          "model_sha256": "...",
          "arms": {
            "right": {
              "sampled_frames": 80,
              "valid_samples": 80,
              "invalid_samples": 0,
              "trans_l2_median": 0.001,
              "trans_l2_max": 0.004,
              "rot_deg_median": 0.02,
              "rot_deg_max": 0.08,
              "trans_threshold": 0.05,
              "rot_deg_threshold": 15.0,
              "status": "pass",
              "reasons": [],
              "na_reasons": []
            }
          },
          "filter_reasons": []
        }
      }]
    }
  }
}
```

每个 arm 的 `status` 取 `pass`、`filter` 或 `not_applicable`，优先级是 `reasons` 非空 → `filter`，否则 `na_reasons` 非空 → `not_applicable`，否则 `pass`。`reasons` 只包含参与过滤判定的原因，并逐条以 `<arm>:<reason>` 形式汇总进 `filter_reasons`；证据不足这类不适用原因记在 `na_reasons`，不进入 `filter_reasons`。`trans_threshold` / `rot_deg_threshold` 报告该 arm 实际生效的阈值（per-arm 覆盖或 stage 默认值）。

所有 arm 都没有有效证据时，stage 返回 NA，并在 metrics 顶层额外写入 `na_reason: "insufficient_valid_samples"`，由 `not_applicable_policy` 解析。

每个 `status` 不是 `pass` 的 arm 产生一条覆盖整个 slice 的事件，`signal` 为 arm 名，`error_reason` 含统计量、误差、阈值、有效/无效样本数与判定原因：`filter` 的 arm 为 `fk_consistency_review`，`not_applicable` 的 arm 为 `fk_evaluation_unavailable`。

`summary.json.per_stage.fk_consistency` 同时汇总该阶段的 pass/filter/failed/skipped 数量。

无论后端是 URDF 还是 MJCF，结果都只报告 `model_format` 和 `model_sha256`。

## 支持范围

内置 URDF 后端支持：

- `fixed`
- `revolute`
- `continuous`
- `prismatic`

不支持 `floating` 和 `planar` joint。所有参与 FK 的非 fixed joint 应通过 `model_joint_names` 显式映射；未映射 joint 使用 URDF 的零位。URDF target 使用 `link`（或不歧义的 `auto`）。

MJCF target 使用 `body` 或 `site`；`auto` 只在名称只匹配其中一种时可用，名称同时匹配 body 和 site 时会报歧义。MJCF 的 scalar joint 映射只接受 `hinge` 和 `slide`，`ball` 与 `free` joint 会被拒绝。每个 arm 都有独立的 `MjData` runtime context，但共享同一个已编译的 `MjModel`；每个采样 frame 都先用 `qpos0` 重置 `qpos`，再写入映射的 joint。

## 内置 MJCF 示例模型

仓库自带一个仅用于 FK 的 MJCF 模型 `assets/robots/yam/yam_fk.xml`：根 body 为 `arm`，六轴 `joint1`–`joint6`（hinge）依次位于 `link_1`–`link_6`，`link_6` 下有 site `grasp_site`；它不含网格、夹爪、执行器和约束，可以用来熟悉 MJCF 后端。来源、修改说明与许可见同目录的 `NOTICE.md`、`LICENSE`。用它配置 arm 时，`model_format` 写 `mjcf`；EE target 用 `ee_link: grasp_site` 配 `ee_target_type: site`，base target 用 `base_link: arm` 配 `base_target_type: body`。

配置模板见 `configs/filters/fk_consistency.example.yaml`。
