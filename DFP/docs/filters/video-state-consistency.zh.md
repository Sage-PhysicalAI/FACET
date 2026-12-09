[English](video-state-consistency.md) | [简体中文](video-state-consistency.zh.md)

# 视频与状态一致性（VideoStateConsistencyFilter）

`VideoStateConsistencyFilter` 是 episode 级 Filter：实现 [Qwen-RobotManip](https://arxiv.org/html/2606.17846v2) 中 Check 2 的机器人轮廓重叠检查，判断视频画面与记录的机器人状态是否一致。判定沿用参考定义——URDF 三角面投影、SAM3 实例掩码求并集、IoU/recall/precision 与中位数/坏帧比例；读取数据、时间对齐、结果与错误处理接入本项目的 Filter 框架。

本 Filter 需要解码视频、加载网格并运行 SAM3，依赖可选 extra：`pip install -e '.[video-state]'`（PyAV、Pillow、trimesh、torch、transformers 等）。

## 判定方式

这是抽样检查：按 `frame_stride` 采样，超过 `max_samples`（默认 2）时在整个输入区间均匀取样。对每个采样帧，把全部配置机械臂的 URDF visual 三角网格投影到相机平面，合并为机器人掩码；SAM3 用文字提示（`sam3.prompt`）获取机器人实例并求并集。决策分数为 `tolerant_iou`（见“整体检查与细节开关”），`IoU = intersection / union`，不使用凸包近似。

每个视角（相机）都须通过以下条件：

- 有效样本足够：可评估帧数 `>= min_valid_samples`，且占采样帧数的比例 `>= min_valid_ratio`，防止只凭少量幸存帧放行；
- 比较分数中位数 `>= median_iou_pass`；
- 比较分数 `< iou_threshold` 的比例 `<= bad_ratio_pass`。

缺帧、非有限或不可用的关节值、投影面积小于 `min_rendered_area` 都属于证据不足。证据不足时返回 `not_applicable`，交给 `not_applicable_policy`；若另一个视角已有明确失败，失败优先。SAM3 返回原始空掩码时按“模型未检出”策略放行，不据此判定视频与状态不一致（见文末）。权重加载、网格缺失、模型执行、视频解码异常和相机尺寸不匹配（解码帧宽高与相机 YAML 声明不一致）都会抛出异常，stage 与 episode 进入 `failed`。

默认阈值是工程起始值，不代表论文公布的评测阈值，应按目标数据校准。

`max_samples` 是每个输入 slice、每个视角的采样上限。前置 Filter 裁剪后的 slice 也可以评估，事件由 runner 映射回原 episode；但若该 stage 接在会产生多个 slice 的裁剪 group 之后，每个 slice 都会独立采样。要让采样预算按完整 episode 计算，应把它放在只含完整 episode 的独立 run 中。

## 只报告与输出

`report_only: true` 只抑制已确认的低重叠过滤，不覆盖 `not_applicable_policy` 或执行错误；只报告的配置通常同时使用 `not_applicable_policy: keep`。

每帧指标、中位数、坏帧比例和 `would_filter` 写入 `episodes.jsonl`。`events.jsonl` 只为低重叠和证据不足的实际采样帧输出事件，每条 `length: 1`、`video_key` 为对应视角，并带 `sample_status`：`anomaly`（低重叠）或 `unavailable`（证据不足）。正常通过和 SAM 未检出按策略通过的帧不写 events，其指标仍保留在 `episodes.jsonl`。汇总指标 `assessment_scope: sampled_frames` 表明判定依据仅是抽样，不能解释为逐帧检测。

| `event_type` | `sample_status` | 含义 |
| --- | --- | --- |
| `low_video_state_overlap` | `anomaly` | `tolerant_iou < iou_threshold` |
| `missing_video_frame` | `unavailable` | 该采样帧没有匹配到视频帧 |
| `invalid_joint_state` | `unavailable` | 关节值缺失、非有限或维度无效 |
| `insufficient_rendered_area` | `unavailable` | 投影面积（扣除排除区域后）小于 `min_rendered_area` |

每个视角在 `videos.<video_key>` 下汇总：`samples`（逐帧指标：每行都有 `frame_index`、`valid_for_aggregation`、`sample_status`，有原因时含 `reason`；完成比较的帧还有 `iou`、`tolerant_iou`、`raw_iou`、`rendered_area`、`sam_area`、`intersection_area`、`union_area`、`rendered_recall`、`sam_precision`）、`sampled_frames`、`valid_frames`（可比较的测量帧数）、`policy_passed_frames`、`evaluated_frames`、`median_iou`、`bad_frame_ratio`、`sufficient_evidence`、`passed`。顶层有 `assessment_scope`、`report_only`、`would_filter`（是否存在明确失败的视角）、`score_metric: tolerant_iou`、`sam_empty_mask_policy: pass`、`check_gripper`、`check_small_deviations`，证据不足时另有 `na_reason: insufficient_video_state_evidence`。

stage 结果：存在明确失败的视角且 `report_only: false` 时为 `FILTER`；证据不足时为 `NOT_APPLICABLE`；否则为 `PASS`。

## 整体检查与细节开关

默认保留机械臂整体轮廓检查，关闭夹爪和小幅轮廓偏差检查：

```yaml
check_gripper: false
check_small_deviations: false
small_deviation_tolerance_px: 2
gripper_ignore_margin_px: 2
```

每个 `arms` 条目用 `gripper_joints: [left_finger, right_finger]` 声明手指关节。
关闭夹爪检查时，不读取这些关节的开合信号，而是按 URDF 有限行程计算手指全部开合位置的
投影包围区域，再向外扩展 `gripper_ignore_margin_px`，从投影和 SAM 掩码中同时排除。
因此开合状态不会影响评分；区域内的其他像素也不参与判定。未声明的关节仍参与检查。
支持有有限上下限的平移手指关节；不支持的机构明确报错，不猜测其运动范围。

关闭小幅偏差检查时，比较两侧掩码到对侧轮廓的像素距离，允许原图上默认 2 像素的差异
（方形邻域，即切比雪夫距离），不是关节角度阈值。决策分数为
`1 - 双向超出容差的像素数 / 两侧掩码并集面积`；容差为 0 时等于普通 IoU。
大幅错位仍会降低评分，SAM 原始空掩码按未检出策略放行，排除后投影面积不足仍视为证据不足。

逐帧 `iou` 是排除区域后的严格 IoU，`tolerant_iou` 是实际比较分数；
`raw_iou` 保留排除前的全掩码参考值（关闭夹爪检查时使用固定手指姿态，不代表记录的开合状态）。
汇总 `median_iou` 和坏帧比例使用实际比较分数，`score_metric: tolerant_iou` 标明这一点。
将两个开关分别设为 `true` 可恢复对应像素参与和零像素容差，但不代表已验证精细动作识别准确率。

## 配置参数

### Stage 参数

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `not_applicable_policy` | `keep` / `filter` | `filter` | 证据不足（NA）时保留还是过滤 |
| `arms` | list[arm] | `[]`（校验要求非空） | 机械臂列表，见下表；`name` 非空且唯一 |
| `camera_paths` | list[str] | `[]`（必填） | 相机 YAML 路径列表，相对路径相对于 filter YAML 解析；`video_key` 不得重复 |
| `arm_bases_uri` | str | `""` | 可选：按 episode 给出机械臂基座位姿的 JSON 产物（本地或对象存储）；给出时必须同时固定 `arm_bases_sha256` |
| `arm_bases_sha256` | str | `""` | 该产物的 SHA-256；不能单独出现 |
| `sam3.backend` | str | `transformers` | `transformers`（Hugging Face）或 `official` |
| `sam3.model_path` | str | `""`（必填） | 本地 SAM3 模型目录或 `sam3.pt` 文件；相对路径相对于 filter YAML 解析 |
| `sam3.prompt` | str | `robot arms and grippers` | 文字提示，非空 |
| `sam3.device` | str | `auto` | `auto` 时有 CUDA 用 `cuda`，否则 `cpu` |
| `sam3.threshold` | float | `0.5` | 实例置信度阈值，范围 `[0,1]` |
| `sam3.mask_threshold` | float | `0.5` | 掩码阈值，范围 `[0,1]` |
| `frame_stride` | int | `5` | 采样步长，`>= 1` |
| `max_samples` | int | `2` | 每个输入 slice、每个视角的采样帧上限，`>= 1` |
| `min_valid_samples` | int | `1` | 每个视角的最少可评估帧数，`>= 1` 且 `<= max_samples` |
| `min_valid_ratio` | float | `0.8` | 每个视角可评估帧数占采样帧数的最低比例，范围 `[0,1]` |
| `min_rendered_area` | int | `100` | 投影面积（像素）低于此值视为证据不足，`>= 1` |
| `iou_threshold` | float | `0.35` | 坏帧阈值：比较分数低于它的帧计为坏帧，范围 `[0,1]` |
| `median_iou_pass` | float | `0.45` | 比较分数中位数的通过阈值，范围 `[0,1]` |
| `bad_ratio_pass` | float | `0.2` | 坏帧比例的通过上限，范围 `[0,1]` |
| `dilation` | int | `0` | 投影掩码向外膨胀的像素数，0–32 |
| `cache_dir` | str | `/tmp/dfp-media-cache` | 视频对象的本地缓存目录；相对路径相对于 filter YAML 解析 |
| `cache_max_bytes` | int | `21474836480`（20 GiB） | 缓存容量上限（字节），`>= 1` |
| `time_tolerance_frames` | float | `0.5` | 视频帧时间匹配容差（帧），范围 `(0, 0.5]` |
| `report_only` | bool | `true` | 只报告，不因低重叠过滤 |
| `check_gripper` | bool | `false` | 是否让手指关节参与投影与评分 |
| `check_small_deviations` | bool | `false` | 是否检查小幅轮廓偏差；关闭时使用 `small_deviation_tolerance_px` 的容差 |
| `small_deviation_tolerance_px` | int | `2` | 小幅偏差容差（像素），0–32 |
| `gripper_ignore_margin_px` | int | `2` | 夹爪排除区域向外扩展的像素数，0–32 |

`arm_bases_uri` 也可以是对象存储地址：`s3://your-bucket/prefix/arm_bases.json`，或带 section 的 `mys3:s3://your-bucket/prefix/arm_bases.json`——`mys3` 是 section 名，对应 S3 凭据文件（INI 格式，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`）中的一个配置块。

### 校验规则

校验在配置解析阶段执行：`check_gripper`、`check_small_deviations` 必须是布尔值；像素类参数（`small_deviation_tolerance_px`、`gripper_ignore_margin_px`、`dilation`）必须是 0–32 的整数；`frame_stride`、`max_samples`、`min_valid_samples`、`min_rendered_area`、`cache_max_bytes` 必须是正整数，且 `min_valid_samples <= max_samples`；`min_valid_ratio`、`iou_threshold`、`median_iou_pass`、`bad_ratio_pass` 以及 `sam3.threshold`、`sam3.mask_threshold` 必须在 `[0,1]`；`time_tolerance_frames` 必须在 `(0, 0.5]`；`cache_dir`、`sam3.model_path`、`sam3.prompt` 必填；`sam3.backend` 只接受 `transformers` / `official`；每个 arm 必须有 `urdf_path`、`root_link` 和非空的 `joints`，`gripper_joints` 必须是不重复的已映射关节名；相机 YAML 在这一步就会被加载，`video_key` 不得重复。运行期（读取数据集元数据后）检查未被排除的关节维度不超出 signal 的最终维度数。

### arm 参数

每个 `arms` 条目：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `name` | str | `""`（必填） | 机械臂名，非空且唯一；须与相机 YAML `arm_bases` 的键一一对应 |
| `urdf_path` | str | `""`（必填） | 含 visual 网格的 URDF；相对路径相对于 filter YAML 解析 |
| `root_link` | str | `""`（必填） | 投影起始的根 link |
| `package_dirs` | map[str, str] | `{}` | `package://<name>/...` 网格路径到本地目录的映射；相对路径相对于 filter YAML 解析 |
| `joints` | list[joint] | `[]`（必填） | 关节映射列表，见下表 |
| `gripper_joints` | list[str] | `[]` | 手指关节名，必须是已映射的关节且不重复 |

URDF 中 `root_link` 之下的每个活动关节都必须出现在某个 `joints[].names` 中；含 `<mimic>` 的 URDF 会被拒绝，需先展开为显式映射的关节。所有 visual 必须是三角网格，没有 visual 网格会报错。

### 关节映射参数

每个 `joints` 条目把一组 URDF 关节映射到同一个 signal 的若干维度：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `signal` | str | `""` | 关节值所在的 signal 名，必须在 dataset YAML 中声明 |
| `dims` | list[int] | `[]` | 每个关节对应的 signal 维度索引（非负整数），长度须与 `names` 一致 |
| `names` | list[str] | `[]` | URDF 关节名；全部映射的关节名唯一且非空 |
| `scales` | list[float] | `[]` | 可选缩放：`value * scales[i] + offsets[i]`；给出时长度须与 `names` 一致且全部有限 |
| `offsets` | list[float] | `[]` | 可选偏移，规则同 `scales` |

`dims` 是 signal 最终 layout 的维度索引，必须按目标数据集的 state 布局填写；更换数据集时需要同时更新 dataset YAML、关节映射与相机标定。

### 按 episode 覆盖机械臂基座

相机 YAML 里的 `arm_bases` 对所有 episode 相同。若机械臂基座随 episode 变化，可以用 `arm_bases_uri` 指向一个按 episode 给出基座位姿的 JSON 产物，并用 `arm_bases_sha256` 固定其内容（两者必须同时给出）。产物格式：`episodes` 把 episode index（字符串）映射到 `poses` 中的一个键，`poses[键]` 为 `{<arm name>: {"pos": [x, y, z], "quat": [w, x, y, z]}}`，必须覆盖每个已配置的机械臂；`pos` 是世界坐标下的位置，`quat` 是 wxyz 顺序的单位四元数。

### 相机 YAML

相机 YAML 使用与 [FK 视频诊断](../diagnostics/fk-video.zh.md) 相同的 schema：`video_key`、`width/height`、
`fx/fy/cx/cy`、世界坐标下 `world_pos/world_quat` 和每个机械臂的 `arm_bases`（键必须与 `arms[].name` 一一对应）。
四元数顺序 wxyz，相机坐标采用 OpenGL（-Z 前、+Y 上），内部转为 OpenCV 投影。
应提供去畸变后的针孔相机画面与对应内参；畸变、裁剪、缩放、letterbox 必须反映在标定里。
固定外参模板不适用于随机器人移动的腕部相机。解码帧的宽高必须与 `width/height` 完全一致，否则该 slice 报错。

### 运行示例

filter YAML（`/path/to/filters/video_state.yaml`）：

```yaml
type: VideoStateConsistencyFilter
not_applicable_policy: keep
report_only: true
camera_paths: [/path/to/cameras/top.yaml]
sam3:
  model_path: /path/to/models/sam3
  prompt: robot arms and grippers
frame_stride: 5
max_samples: 2
min_valid_samples: 1
min_valid_ratio: 0.8
min_rendered_area: 100
iou_threshold: 0.35
median_iou_pass: 0.45
bad_ratio_pass: 0.2
check_gripper: false
check_small_deviations: false
arms:
  - name: left
    urdf_path: /path/to/robot_models/my_robot/left_arm.urdf
    root_link: arm
    gripper_joints: [left_finger, right_finger]
    joints:
      - signal: state_left_joint_position
        dims: [0, 1, 2, 3, 4, 5]
        names: [joint1, joint2, joint3, joint4, joint5, joint6]
      - signal: state_left_gripper_position
        dims: [0, 0]
        names: [left_finger, right_finger]
        scales: [<张开位移>, <-张开位移>]   # 开合量到手指位移的映射，按目标数据填写
        offsets: [<偏移>, <-偏移>]
```

run YAML（`/path/to/runs/video_state.yaml`）：

```yaml
dataset: /path/to/datasets/my_dataset.yaml
output_root: /path/to/outputs
partition: {num_shards: 1}
executor: {kind: serial, workers: 1}
pipeline:
  - group: quality
    stages:
      video_state_consistency:
        type: VideoStateConsistencyFilter
        config: /path/to/filters/video_state.yaml
min_slice_frames: 1
```

```bash
dfp inspect --config /path/to/runs/video_state.yaml
dfp run --config /path/to/runs/video_state.yaml --output /path/to/outputs \
  'dataset.root_uri=/path/to/datasets/my_dataset' \
  'pipeline.video_state_consistency.sam3.model_path=/path/to/models/sam3'
```

命令行 dotlist 的 `pipeline.<stage>.<parameter>` 形式可以覆盖该 stage 的任意 Filter 参数。

## 依赖与模型

```bash
pip install -e '.[video-state]'
python scripts/prepare_abc_yam.py
```

仓库自带 `assets/robots/yam/` 下的 YAM 机器人模型（来源和许可见该目录的 `NOTICE.md`、`LICENSE`）。下载脚本从上游开源仓库的固定 commit 取 YAM 的 MJCF 与 17 个 STL 网格，校验上游 MJCF 的 SHA-256 后，
把 body/joint/visual 几何转为 URDF，输出到 Git 忽略的 `datasets/robot_models/yam/`。
仅移除物理、碰撞、执行器等非轮廓元素；保留六轴和双指的几何与关节坐标。
转换生成的 URDF 参考副本位于 `assets/robots/yam/yam_visual.urdf`，其 `root_link` 为 `arm`，手指关节为 `left_finger` / `right_finger`。
`assets/robots/yam/yam_fk.xml` 是只供 FK 使用的模型，本身没有网格，不能用于此 filter。

默认 `sam3.backend: transformers`，`sam3.model_path` 指向本地 Hugging Face SAM3 模型目录，
使用 [Sam3Model/Sam3Processor](https://huggingface.co/docs/transformers/model_doc/sam3)。
也支持 `backend: official`：先安装官方 SAM3 包，然后把 `model_path` 设为本地 `sam3.pt`
或包含它的目录。两种后端均明确禁用运行时下载，不自动切换模型或后端；官方包需要单独安装，本仓库不会把它动态加入 `sys.path`。
论文使用的是机器人领域微调权重；通用 SAM3 权重不能视为论文微调权重。
本仓库不包含权重，需提供本地权重后才能做真实分割。

每个 worker 懒加载并复用一个 SAM3 模型。初次验证使用单 worker，避免多个进程挤占 GPU。
视频复用现有本地/S3 对象缓存，按 PTS 顺序解码并保持原分辨率，不缓存 SAM3 输出或整段 RGB。
CPU 三角形光栅化没有 OpenGL/EGL 依赖；大网格和高分辨率会增加运行时间。

## 使用建议

先检查真实帧的双臂基座、腕端、夹爪和掩码一致性，再调阈值；
确认权重、相机、夹爪映射及 IoU 分布后，可设置 `report_only: false` 和合适的 NA 策略。
投影不建模桌面/物体遮挡，严重遮挡、错误的分割或标定都可能产生低 IoU，须结合证据复核。

开合量到手指位移的映射（`scales` / `offsets`）取决于目标数据中开合量的单位与方向。以
`assets/robots/yam/yam_visual.urdf` 为例，手指关节行程为 `left_finger` `[-0.00205, 0.0475]`、
`right_finger` `[-0.0475, 0.00205]`；若开合量 opening 已归一化且 1 表示张开，一个可用的起始映射是
`left_finger = 0.0495 * opening - 0.00205`、`right_finger = -left_finger`
（`scales: [0.0495, -0.0495]`、`offsets: [-0.00205, 0.00205]`）。
使用前须按目标数据的单位与方向核对并调整 `scales`/`offsets`。不按数值大小猜单位，不静默截断状态。

## SAM 未检出时的放行策略

当视频、关节和投影均有效，但 SAM 返回原始空掩码时，该采样帧直接按策略通过。
这表示模型未检出，不表示已经验证对齐正确。逐帧保留真实的零重叠值，记录
`reason: sam_empty_mask_passed`、`passed_by_policy: true`，并设置
`valid_for_aggregation: false`，避免把未检出伪造为满分 IoU。
该帧的 `sample_status: passed` 仅记录在 `episodes.jsonl` 的逐帧指标中，
不生成 event，也不单独打印日志。

未检出帧计入采样覆盖要求，但不参与 IoU 中位数或坏帧比例。汇总指标包含
`policy_passed_frames` 和 `evaluated_frames`（正常测量帧 + 策略通过帧）；
`valid_frames` 仍仅计入可比较的测量帧。全部有效采样均未检出时，视角通过，
`median_iou`、`bad_frame_ratio` 为 `null`。有非空掩码时，仍独立按这些帧的重叠指标判定，
不会被空掩码帧稀释；另一视角的明确失败也不会被覆盖。

该策略只处理 SAM 原始空掩码，不包括排除夹爪区域后才变空的掩码。
缺视频、无效关节、投影面积不足仍按原证据不足策略处理，模型加载和推理异常仍报错。
修改配置或代码后需要重新运行，已有结果文件才会更新。
