[English](README.md) | [简体中文](README.zh.md)

# 配置目录

`configs/` 下是四类 YAML：dataset（数据在哪、读哪些信号）、filter（每个 Filter 的参数）、run（一次运行使用哪个 dataset 和哪些 filter）、statistics（`dfp compute-quantiles` / `dfp compute-similarity` 的输入输出）。`cameras/` 存放 FK 诊断视频和视频与状态一致性 Filter 使用的相机标定。

## 直接可运行的示例

| 文件 | 说明 |
| --- | --- |
| `runs/20260721_so101.yaml` + `datasets/svla_so101_pickplace.yaml` | 与 `python scripts/download_sample_dataset.py` 默认下载的公开样例数据集配套。`root_uri` 指向当前目录下的 `datasets/svla_so101_pickplace`，从仓库根目录执行时不需要修改 |
| `runs/example_synth.yaml` + `datasets/example_synth.yaml` | 七维合成数据的布局示例（第 3–5 维为 RPY）。这份数据不随仓库提供，该文件只用来说明配置结构 |

```bash
python scripts/download_sample_dataset.py
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

## 其他示例

`abc_130k_*`、`hifi_umi_*` 与 `abc-sim/` 是针对具体数据集的完整部署示例，展示极值、FK、视频和去重类 Filter 的配置方式。其中的路径和 URI 都是占位符，使用前必须换成你自己的位置：`datasets/`、`outputs/` 相对于当前目录解析，`s3://your-bucket/...` 需要换成你的桶。

## 模板

`filters/*.yaml` 是各 Filter 的参数模板，字段含义见[配置字段参考](../docs/reference/config.zh.md)和各 Filter 的文档页。`filters/fk_consistency.example.yaml` 需要按目标机器人填写模型路径、关节映射和 EE link，`models`、`statistics_uri` 这类占位值要换成实际内容后才能运行。

## 约定

- `root_uri` 的相对路径相对于执行命令时的当前目录解析；`~` 与环境变量不展开。
- 引用其他文件的字段相对于所在 YAML 的目录解析：run YAML 中的 `dataset`、`config`，Filter YAML 中的 `statistics_uri`、`arm_bases_uri`，statistics YAML 中的 `output_uri`、`cache_dir`。因此示例里的统计产物写成 `../../outputs/...`，落到仓库根目录的 `outputs/` 下。
- 对象存储写成 `s3://bucket/prefix` 或 `<section>:s3://bucket/prefix`，凭据来自本地的凭据文件，见[配置一个数据集](../docs/configuration.zh.md)。
- S3 凭据和 VLM 的 API Key 不写在 YAML 里。
