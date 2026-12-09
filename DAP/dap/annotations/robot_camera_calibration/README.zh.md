[English](README.md) | [简体中文](README.zh.md)

# Robot Camera Calibration · 相机与末端标定

对所选相机估计相机相对机器人参考系的外参，并把机器人末端投影到每一帧。节点本身是通用的编排；机器人、内参来源和计算方法由节点 YAML 中的三个选项选择。

| 选项 | 取值 | 含义 |
| --- | --- | --- |
| `method` | `silhouette_fit` | 用 SAM 3.1 分割机器人轮廓，再拟合同一 episode 共用的相机位姿 |
| | `source_export` | 不拟合；发布数据源提供的逐帧相机位姿与末端位置 |
| `robot` | `yam_scene` | YAM 前向运动学，由 MuJoCo 任务场景重建 |
| | `g1_urdf` | G1 前向运动学，由 URDF、视觉网格归档和接触面 pad sites 重建 |
| `intrinsics` | `episode_json` | 每集一个 JSON 导出，含 `episode_uuid` 与 `calibration_topics` |
| | `scene_camera` | 由 MuJoCo 场景相机的垂直视场角推导 |
| | `episode_parameters` | 数据源自带的每集相机参数文件 |

`yam_scene` 可配 `episode_json` 或 `scene_camera`，`g1_urdf` 使用 `episode_parameters`。路径模板可以使用 episode 的字段：`meta/episodes` 的列、数据集 `source.episode_tables` 声明的表的列，以及 `episode_id` 所指的值（别名为 `episode_uuid`）。

## 处理流程

`silhouette_fit`：读取 episode 的机器人状态与内参，按低速度帧抽样并解码对应图像，由 SAM 子进程分割，再用 easyhec 与 nvdiffrast 搜索、精修相机位姿；最后逐帧投影末端并写出。`source_export`：校验源清单与数据的一致性后直接换算坐标系。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-calibration
pyenv activate dap-calibration
python -m pip install -r dap/annotations/robot_camera_calibration/requirements.txt
python -m pip install --no-build-isolation --no-deps -e third_party/nvdiffrast
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.robot_camera_calibration.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境。

`silhouette_fit` 还需要：simple-easyhec、nvdiffrast 和 sam3 的源码（`easyhec_root`、`nvdiffrast_root`、`sam3_root`），SAM 3.1 权重（`sam3_checkpoint`），以及运行 SAM 的独立环境（`sam3_python`）。按 `robot` 准备场景与网格，或 URDF、视觉网格归档和 pad sites。`source_export` 不需要这些模型资产。

依赖见 [requirements.txt](requirements.txt)。节点只校验所用机器人模型资产存在且与准备时一致，不提供这些资产的下载。

## 输入与调度

LeRobot v3 的 RGB 视频、机器人状态列和 episode 元数据。按 **episode** 调度，一次只标定 `selection.cameras` 中选中的唯一相机；同一数据文件内的 episode 先各自推理，再在 CPU 上汇成一个配对文件。

`expect_info` 列出数据集 `meta/info.json` 必须满足的值，例如机器人类型或坐标转换约定，不满足时在规划阶段失败。
数值行与视频帧不一一对应的数据集，在数据集 YAML 中声明 `source.row_mapping`；无效的行保留在输出中，但不作为拟合样本。

## 输出契约

```text
<root>/camera_calibration/<dataset_key>/data/…parquet
<root>/ee_calibration/<dataset_key>/data/…parquet
<root>/robot_camera_calibration/runs/<dataset_key>/episode_NNNNNN/…
```

两套 Parquet 保留源五索引和行序，各自有 `meta/info.json` 和 `meta/qa.json`；诊断树仅在 `publish_diagnostics: true` 时发布。自定义前缀时分别路由两个命名空间，不能让它们覆盖彼此。

- `observation.camera_pose.<camera>`：16 个 float32，row-major camera-to-world 矩阵。`yam_scene` 为机器人模型参考系中的静态位姿；`g1_urdf` 与 `source_export` 为逐帧位姿。
- `observation.ee_trace.<camera>`：左右两臂记录，track_id 0 / 1。三维坐标单位米，centroid 为原视频像素；`in_frame` 只表示落在图内，不保证可见。
- OpenCV 轴向 X 右、Y 下、Z 前。相机后方点保留三维、二维为 null；未选行的相机矩阵为 16 个 NaN，EE 为 null。

拟合结果附质量指标：`enforce_quality: false` 时未达阈值的 episode 仍发布，并带上先验位姿和失败原因；`true` 时这些 episode 失败。位姿矩阵的刚性检查由 `pose_validation` 控制。来源与方法不同的结果不能写入同一输出位置。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型、参数或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/calibration tests/dap/test_calibration_files.py
```

参数与三种适配的写法见[节点 YAML](../../../configs/nodes/robot_camera_calibration.yaml) 的注释；实现细节可查看 [适配器](adapters.py)、[拟合](fit.py)、[YAM 模型](yam_model.py)、[G1 模型](g1/geometry.py)、[源几何导出](source_export.py)。
