[English](README.md) | [简体中文](README.zh.md)

# 工具入口

标注任务统一通过 `dap`（等价于 `python -m dap.cli`）执行：`plan → run → progress`，以及续跑用的 `publish`。本目录只有环境准备工具，不提供第二套调度入口。

| 用途 | 入口 | 说明 |
| --- | --- | --- |
| 初始化第三方源码和补丁 | `python scripts/setup_third_party.py` | 按 `third_party/manifest.json` 拉取子模块并应用 `patches/`；`--check` 只读校验 |
| 下载 / 校验模型资产 | `python scripts/download_assets.py --pipeline <node>` | 按 `assets/assets.yaml` 下载并核对 SHA-256；`--check` 只校验，`--list` 只列出清单 |
| 所选节点的环境预检 | `python scripts/check_environment.py <run.yaml>` | 检查解释器、依赖、源码版本和模型路径；不加载权重、不占 GPU |
| 安装 edge 节点环境 | `bash scripts/install_edge_env.sh` | 可选；edge 节点也可以按其 README 手动安装 |

典型顺序：

```bash
python scripts/setup_third_party.py
python scripts/download_assets.py --pipeline <node>
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
python -m dap.cli run --plan my-deploy/plan.json
```

`download_assets.sh` 是 `download_assets.py` 的薄封装（可用 `PYTHON_BIN` 指定解释器）。

约定：新工具须提供 `--help`，区分只读检查与写入操作；JSON 结果写 stdout，日志写 stderr；不记录凭据，不覆盖源数据。
