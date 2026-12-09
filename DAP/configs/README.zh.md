[English](README.md) | [简体中文](README.zh.md)

# 配置模板

本目录是一套可直接复制的 YAML 模板。它们说明每类配置有哪些字段、各自控制什么；路径均为占位值，需要替换为自己的数据、模型和机器路径。字段的完整含义见[配置参考](../docs/configuration.zh.md)。

| 文件 | 回答的问题 |
| --- | --- |
| [dataset.example.yaml](dataset.example.yaml) | 数据在哪里，数值行与视频帧如何对应，运行哪些节点 |
| [nodes/](nodes/) | 每种节点一份：模型、参数和每个 worker 的资源 |
| [environment.example.yaml](environment.example.yaml) | 各节点的 Python 环境、Ray 地址、本地暂存与存储凭据 |
| [run.example.yaml](run.example.yaml) | 结果写到哪里，并发、重试和超时如何设置 |

## 使用方式

1. 复制三个模板文件和所需的 `nodes/*.yaml` 到自己的部署目录，保留 `nodes/` 子目录的相对位置。
2. 在 dataset 中填写数据位置和 episode、相机选择，并列出要运行的节点。
3. 在节点文件中填写模型路径和参数。只有 `type`、`runtime` 和必填的 `params` 是必须的，其余参数取 `dap/registry.py` 中的默认值；写错字段名会在解析时被拒绝。
4. 在 environment 中填写每种节点的解释器、工作目录和 `identity`。锁定依赖或模型资产变化时更新 `identity`。
5. 在 run 中填写输出位置。首次运行使用隔离的测试输出、`max_workers: 1` 和 `max_in_flight: 1`。

```bash
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`plan` 只读取 metadata，不运行模型；它生成的计划列出本次处理的输入、使用的参数以及哪些任务共同生成一个输出文件。

## 适配自己的数据集

模板面向 LeRobot v3 数据集。数据集的列名、时钟约定或 episode 级附加表与默认不同时，不需要修改代码，在 dataset 的 `source` 下声明即可：

- `row_mapping`：数值行与视频帧不一一对应时的精确投影，供实例分割、DINOv2、CLIP 和标定使用。
- `time_policy`：数值行与视频帧时钟不同时的匹配规则，供 keyframe 发布数值帧标签使用。
- `episode_tables`：为节点路径模板提供 episode 级字段的附加表。

三者的字段和所需文件在 [dataset.example.yaml](dataset.example.yaml) 的注释中有完整示例。

## 约定

- 凭据不写进 YAML。数据集和运行文件只引用 environment 中 `storage_profiles` 的名字。
- 模板不含任何特定集群、桶或个人路径。新增字段时同步更新模板与[配置参考](../docs/configuration.zh.md)。
- 一个节点类型在一份数据集配置中只能出现一次；需要不同参数时使用另一份运行配置和输出位置。
