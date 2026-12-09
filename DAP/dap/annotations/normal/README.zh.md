[English](README.md) | [简体中文](README.zh.md)

# Normal · 表面法线

使用 TransNormal-2 和 FLUX 基座估计法线，输出 OpenCV 相机坐标约定下的 RGB 可视化视频。

## 处理流程

对 RGB 视频逐帧估计法线，统一坐标与朝向约定，再编码为 RGB 可视化视频。

## 环境与资产

从仓库根执行；已准备 pyenv 和[节点准备步骤](../../../docs/getting_started.zh.md#1-准备主环境和节点环境)。已有环境和源码目录跳过创建。

```bash
pyenv install -s 3.10.16
pyenv virtualenv 3.10.16 dap-normal
pyenv activate dap-normal
python -m pip install -r docs/deployment/normal.txt
python -m pip install -e .
python -m pip check
pyenv which python
```

将最后输出的解释器路径填写到 environment YAML 的 `runtimes.normal.python`，`working_dir` 填仓库路径。运行任务前切回控制器环境；任务会自动使用这里的子环境加载模型。

Python 3.10、Torch 2.5.1 / CUDA 12.4，Diffusers 和匹配的 FlashAttention。
固定依赖见 [requirements.txt](requirements.txt)；需预部署 FLUX 与 TransNormal 权重、ffmpeg / ffprobe。上游声明保留在包内 `third_party/`。

### 原生编译缓存

Normal 为每个常驻模型创建独立的 worker 本地临时目录，持有至模型关闭。TorchInductor、Triton、CUDA、Torch extensions 的缓存及编译临时文件使用该目录，不继承共享数据盘上的同名缓存配置。

默认本地根目录为 `/tmp`。若 worker 使用独立 NVMe 临时盘，在 `runtimes.normal.env` 中设置 `DAP_NORMAL_CACHE_ROOT` 为该盘的绝对目录；该目录必须是 worker 本地、支持原生动态库加载的 POSIX 文件系统，不能指向 S3 挂载或共享标注目录。进程被强制终止时 Python 无法执行清理，部署方应在任务容器退出后回收其本地临时盘。

## 输入与调度

按 **物理视频 × camera** 调度。选择 episode 会展开到完整相关视频，保留源宽高、FPS、帧序和 episode 边界。

Normal annotator 只读取源视频容器的宽高、FPS 和可用帧数，不为每个 episode 完整解码源 MP4 计帧。
实际读取选中范围时检查定位、尺寸、FPS 和缺帧；输出片段通过一次完整解码取得帧数、尺寸、FPS、时长和逐帧关键帧信息。输出校验使用 4 个解码线程。

公共组装最多同时处理 4 个独立最终视频，共享最多 4 路片段 / 最终视频解码校验，每次解码 4 线程。校验通过的片段按源顺序复制码流拼接，最终视频仍完整解码校验后发布。

节点默认使用文件任务。若需要 episode 重叠，设置 `video_task_granularity: episode` 和 `max_in_flight_per_worker: 2`；文件任务的上限为 1。

## 输出契约

`normal/<dataset_key>/<源视频相对路径>`、逐视频 `.normal.json` 和 `_normal_run.json`；不额外复制 data / meta。

输出是有损法线可视化，不是浮点向量归档。OpenCV 轴向为 X 向右、Y 向下、Z 向前；模型轴向转换和颜色解码见[坐标与颜色](#坐标与颜色)。逐视频报告记录源 / 输出帧区间、版本和实际计时。
逐视频 `.normal.json` 报告：`source_frames` 为容器声明的帧数，不是完整解码实测值；容器不提供帧数时为 `null`。`source_frames_method` 为 `container_nb_frames` 或 `unavailable`。
首次编译和分辨率变化可能增加启动成本，应与稳定推理分开统计。

## 坐标与颜色

输出使用 OpenCV 相机坐标：X 向右、Y 向下、Z 向前。TransNormal-2 原始法线先取反并单位化，再按相机射线统一朝向：若 `dot(n, ray) > 0` 则翻转，使法线朝向相机。正对相机的表面在图像中心通常为 `(0, 0, -1)`。

每个分量按 `uint8(clip((n + 1) / 2 * 255, 0, 255))` 映射到 RGB。颜色表示方向，不表示距离；H.264 视频不能恢复精确浮点法线。转到世界坐标时只乘相机旋转矩阵，不加平移。

## 执行与恢复

按[快速开始](../../../docs/getting_started.zh.md)运行；同一计划可续跑，只补发布使用 `dap publish --plan ...`。改变模型或已有文件的选择范围时使用新的输出位置。

## 验证与相关文档

```bash
python -m pytest -q tests/normal
```

参数见[节点 YAML](../../../configs/nodes/normal.yaml)；实现细节可查看 [几何实现](normal_ops.py)、[加速](acceleration.py)。
