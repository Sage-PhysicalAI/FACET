[English](cli.md) | [简体中文](cli.zh.md)

# 命令行参考

安装后 `dap` 与 `python -m dap.cli` 是同一入口，在仓库根目录、控制器环境中执行。

```text
dap list
dap plan CONFIG --output PLAN
dap run --plan PLAN
dap progress --plan PLAN [--episodes-output FILE]
dap publish --plan PLAN
dap export CONFIG --node NODE --dataset KEY [--revision REV] --destination DIR
```

所有命令遵守同一约定：结果 JSON 写到标准输出，日志写到标准错误。把两者分开重定向，例如 `dap run --plan plan.json > result.json 2> run.log`。

一次运行的典型顺序是 `plan → run → progress`；`publish` 用于推理已完成后只补发布，`export` 用于把已发布的快照导出到新目录。

## list

列出已注册的节点类型。

```bash
dap list
```

```json
[{"name": "optical_flow", "schema_version": "1", "work_kind": "video_file"}, ...]
```

| 字段 | 含义 |
| --- | --- |
| `name` | 节点类型，写入节点 YAML 的 `type` |
| `schema_version` | 节点输出契约的版本 |
| `work_kind` | `video_file` 按物理视频调度；`episode_camera` 按 episode × 相机或 episode 调度 |

## plan

读取配置与数据集 metadata，生成执行计划。不运行模型、不占用 GPU。

```bash
dap plan my-deploy/run.yaml --output my-deploy/plan.json
```

```json
{"plan_id": "…", "tasks": 3, "path": "my-deploy/plan.json"}
```

| 参数 | 说明 |
| --- | --- |
| `CONFIG` | run YAML 路径 |
| `--output PLAN` | 计划输出路径；文件已存在时拒绝覆盖，需先删除或换名 |

计划记录解析后的配置、每个任务的输入身份（文件名、大小、ETag）、计算签名，以及每个正式文件依赖哪些任务。它是 `run`、`progress`、`publish` 的共同输入，在运行期间保持不变。修改任何 YAML 或执行代码后必须重新生成；`run` 会拒绝与当前代码版本不一致的计划。

`plan` 阶段会检查配置取值、数据集选择范围，以及未声明适配器时 episode 行数与视频帧数是否一致。它不验证模型能否加载或推理是否正确。

## run

执行计划：先恢复已有结果，再执行缺失的任务，最后汇总发布。

```bash
dap run --plan my-deploy/plan.json > my-deploy/result.json 2> my-deploy/run.log
```

结果示例：

```json
{"plan_id": "…", "computed": 3, "reused": 0, "failed": 0, "status": "complete",
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0,
 "publications": [{"status": "published", "revision": "…", "published_units": 3, "accepted_units": 3}]}
```

| 字段 | 含义 |
| --- | --- |
| `plan_id` | 本次执行的计划 |
| `computed` | 本次新计算并通过验收的任务数 |
| `reused` | 复用已有验收结果的任务数 |
| `failed` | 失败的任务数 |
| `status` | `complete`：全部交付；`partial`：有失败或有 episode 未完成 |
| `total_episodes`、`completed_episodes`、`pending_episodes` | 以 episode 计的进度；一条 episode 的全部适用结果交付后才算完成 |
| `publications` | 每个节点 × 数据集的发布结果：`status`、`revision`、`published_units`、`accepted_units` |
| `failure_report_prefix` | 仅在 `execution.continue_on_error: true` 时出现，指向 state 中的失败记录目录 |

启动时的行为：

- 代码版本与计划不一致时立即失败：`Executable code changed since planning; build a new plan`。
- 恢复检查按「正式输出 → 本地未交付缓存 → 重新计算」的顺序决定每个任务是否需要计算，见[系统设计](architecture.zh.md#断点恢复与补传)。
- 需要新推理时，在申请 GPU 之前核验所选节点的第三方源码与补丁，并确认每台 Ray 主机都能看到同一份状态目录。
- `ray.address` 为 `auto` 时连接已启动的 Ray；单机运行需先 `ray start --head`，见[快速开始](getting_started.zh.md#4-启动-ray-并执行)。

前台运行用 Ctrl+C 停止；已验收的结果保留，可用同一份计划续跑。

## progress

查看计算与交付进度，不启动 Ray 或模型。

```bash
dap progress --plan my-deploy/plan.json
dap progress --plan my-deploy/plan.json --episodes-output my-deploy/episodes.jsonl
```

```json
{"total": 3, "accepted": 3, "published": 3, "pending_inference": 0, "pending_publication": 0,
 "total_episodes": 2, "completed_episodes": 2, "pending_episodes": 0}
```

| 字段 | 含义 |
| --- | --- |
| `total` | 计划中的任务总数 |
| `accepted` | 已验收、可复用的任务数 |
| `published` | 所需正式文件已交付的任务数 |
| `pending_inference` | 尚需计算的任务数：`total - accepted` |
| `pending_publication` | 已计算但未交付的任务数，包含等待同组结果的任务 |
| `total_episodes`、`completed_episodes`、`pending_episodes` | 以 episode 计的进度 |
| `total_videos`、`completed_videos`、`pending_videos` | 仅在计划含视频任务时出现，以物理视频 × 相机计 |
| `updated_at`、`progress_source` | 仅在返回运行期间记录的快照时出现；`progress_source` 为 `delivery-checkpoints` |

不带 `--episodes-output` 时，如果 `run` 记录过进度快照，直接返回最近一次快照；否则根据交付记录实时计算。带 `--episodes-output` 时总是实时计算，并把逐 episode 的明细写到指定文件（必须不存在）：

```json
{"node_id": "depth", "dataset_key": "my_task/schema=one", "episode_index": 0,
 "source_dataset": "/path/to/datasets/my_task/schema=one",
 "cameras": ["observation.images.top_camera"], "status": "complete"}
```

`status` 为 `complete` 表示该 episode 在该节点下的全部任务已交付，否则为 `pending`。

## publish

只做汇总和发布，不启动 Ray，也不加载模型。用于推理已全部完成、但文件尚未写出的情况，例如上传中断后。

```bash
dap publish --plan my-deploy/plan.json
```

结果格式与 `run` 相同。如果仍有任务缺少计算结果，命令失败并提示：

```text
Inference cache is incomplete; run the missing tasks before publication
```

此时改用 `dap run`。`publish` 不能补出缺失的标注。

## export

把某个节点 × 数据集的一次已发布快照导出到一个新的本地目录，便于检查或分发。

```bash
dap export my-deploy/run.yaml --node depth --dataset my_task/schema=one --destination /path/to/export-depth
# {"files": 12}
```

| 参数 | 说明 |
| --- | --- |
| `CONFIG` | run YAML，用于定位输出位置 |
| `--node` | 节点类型 |
| `--dataset` | `dataset_key`，数据集相对数据根的位置 |
| `--revision` | 快照 revision，默认 `current`（当前交付的版本） |
| `--destination` | 新的本地目录，必须不存在 |

导出目录包含该快照的全部正式文件与一份 `_revision.json`。读取前请确认快照的 revision 与交付记录一致，见[输出契约](output_contracts.zh.md#完成与兼容)。

## 退出码与日志

| 退出码 | 含义 |
| --- | --- |
| 0 | 命令完成；`run`、`publish` 表示全部交付 |
| 1 | 出错；`run`、`publish` 表示有失败任务或 episode 未完成 |
| 2 | 命令行参数不合法 |

日志使用 loguru 输出到标准错误：`DEBUG` 为诊断细节，`INFO` 为里程碑（任务分发、验收、发布），`ERROR` 为已处理的失败。Ray worker 的日志行带有 `(Worker pid=…)` 前缀。排查问题时按 `unit=` 或 `unit_id` 过滤单个任务的日志。
