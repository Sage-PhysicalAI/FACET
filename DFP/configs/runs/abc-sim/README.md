# abc-sim train / val

`train.yaml` 和 `val.yaml` 分别对 abc-sim 仿真数据集的 train、val 两个划分做质量过滤：两个划分各自计算 q1/q99 分位数统计、
各自过滤和汇总，统计互不混用。信号映射见 `configs/datasets/abc-sim/{train,val}.yaml`，相机参数见 `configs/cameras/abc-sim/top.yaml`。
两者启用同一组过滤器（单个 `quality` group）：`MotionlessTrimFilter`、`SuddenChangeFilter`、`TrendAlignmentFilter`、
`ExtremeValueFilter`、`VideoQualityFilter`、`VideoStateConsistencyFilter`；后两个为 `report_only`，只产出证据，不删除帧。

使用前需要按本地环境修改以下路径：

- `root_uri`（数据集 YAML）：该划分的 LeRobot v3 数据集根。
- 统计：`configs/statistics/abc-sim/{train,val}.yaml` 的 `output_uri`、`cache_dir`（并按数据规模调整 `expected_rows`），
  以及 run YAML 中 `extreme_value` 的 `statistics_uri`。统计文件由 `dfp compute-quantiles` 生成，其 SHA256 填入 `statistics_sha256`。
- `cache_dir`（`video_quality`、`video_state_consistency` 两个 stage）：解码视频的缓存目录。
- `sam3.model_path`（`configs/filters/abc-sim/video_state_consistency.yaml`）：本地 SAM3 模型目录。
- `arm_bases_uri` 与 `arm_bases_sha256`：逐 episode 的机械臂基座映射文件及其 SHA256。该文件由仿真场景描述生成：逐 episode
  读取场景 XML 中左、右臂基座的世界位姿，场景相机须与 `top.yaml` 一致。

相对路径的基准并不相同：`root_uri` 和 `video_quality` 的 `cache_dir` 相对当前工作目录；统计 YAML 的 `output_uri`、
`cache_dir` 相对该统计 YAML 所在目录；`statistics_uri`、`arm_bases_uri` 和 `video_state_consistency` 的 `cache_dir`
相对该 stage `config:` 指向的过滤器 YAML 所在目录。建议在仓库根目录执行，并优先使用绝对路径。

执行全部通过通用 CLI 完成：`dfp collection discover` 枚举一个根下的多个数据集并写出 worklist，
`dfp collection process` 按 worklist 批量处理；单个划分在多 GPU 上运行用 `dfp run-files`（train、val 各一次，如
`dfp run-files --config configs/runs/abc-sim/train.yaml --work WORK --output OUT --devices 0,1`）。详见 [CLI 参考](../../../docs/reference/cli.md) 与 [文件队列说明](../../../docs/file-queue.md)。
