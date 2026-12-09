[English](development.md) | [简体中文](development.zh.md)

# 开发指南

本页面向修改或扩展 DAP 的开发者：搭建开发环境、运行测试、了解代码约定，以及新增一个标注节点的步骤。仓库级的工程规则以根目录的 [AGENTS.md](../AGENTS.md) 为准，本页只做导览。

## 开发环境

在控制器环境的基础上安装测试依赖：

```bash
python -m pip install -e '.[controller,test]'
python -m pip check
python -m pytest -q tests
```

普通单元测试不要求 GPU、生产数据或模型下载；它们用合成的小数据集和模型替身覆盖规划、调度、存储、发布与各节点的输出契约。部分节点测试需要对应的第三方源码（例如实例分割的 sam3 补丁），先执行 `python scripts/setup_third_party.py`。

需要真实资源或资产的测试默认跳过，用环境变量显式开启：

| 环境变量 | 开启的测试 |
| --- | --- |
| `DAP_RUN_RAY_TESTS=1` | 真实 Ray 进程的集成测试（CPU 模型替身） |
| `DAP_YAM_ASSETS=<目录>` | 用官方 YAM 场景与网格验证标定节点的前向运动学 |

```bash
DAP_RUN_RAY_TESTS=1 python -m pytest -q tests/dap/test_execution.py -m ray_integration
```

交付前按[环境与依赖](runtime_dependencies.zh.md#release-验收)的清单做一次回归，并运行 `git diff --check`。

## 代码结构

| 目录 | 职责 | 依赖约束 |
| --- | --- | --- |
| `dap/cli.py`、`dap/config.py` | 命令行入口；四类 YAML 的解析与校验 | 不导入模型后端 |
| `dap/registry.py` | `NodeDefinition` 与 `NODES` 定义表：节点如何被调度、校验和发布 | 唯一按名字列出节点的地方 |
| `dap/contracts.py` | 控制器与模型进程共享的 JSON 契约：`ArtifactWriter`、`ObjectRef`、指纹 | 纯标准库 |
| `dap/lerobot/`、`dap/execution/plan.py` | 读取 LeRobot v3 metadata，生成任务与输出依赖 | 不导入模型后端 |
| `dap/media/` | 数据集级适配器（行到帧投影、时钟匹配）与视频读写 | 不含数据集特例 |
| `dap/execution/` | Ray 调度、worker、进度与增量发布 | 不导入模型后端 |
| `dap/runtime/` | 用指定解释器启动模型进程，管理请求、心跳与退出 | 不导入模型后端 |
| `dap/storage/`、`dap/outputs/` | 输入缓存、结果验收、表格与视频汇总、交付 | 不导入模型后端 |
| `dap/annotations/<节点>/` | 节点的模型、预处理、推理和输出语义；模型导入只在这里发生 | 可依赖各自的模型环境 |
| `tests/` | 按领域组织的 pytest；`tests/contracts/` 为公共输出契约的回归用例 | — |
| `scripts/`、`configs/`、`docs/` | 环境准备工具、配置模板、文档 | — |

### 控制器与模型进程的边界

公共层（`registry.py` 之外）不按节点名字分支。节点的调度形态和输出布局由 `NodeDefinition` 的属性声明；无法用属性表达的差异写成 `module:function` 路径，指向节点包内的实现，由公共层在需要时加载。模型进程在独立的 Python 环境中运行，通过 JSON 行协议与控制器通信；控制器从不导入 Torch 或模型后端。

数据集的差异不进入 Python：行到帧的映射、时钟策略、episode 级附加表和路径模板都在 dataset YAML 中声明。

## 新增一个标注节点

以一个新节点 `mypipeline` 为例。

### 1. 实现节点包

创建 `dap/annotations/mypipeline/`，至少提供：

- `annotator.py`：一个类，实现三个方法。
  - `setup(params)`：加载模型。`params` 是合并了默认值与 YAML 取值的参数字典。
  - `annotate(work, output)`：处理一个任务，返回产物列表。`work` 是计划中的任务（含 `episodes`、`camera`、`local_source` 等），`output` 是 [`ArtifactWriter`](../dap/contracts.py)，用 `output.path("相对路径")` 分配本次尝试的本地文件。
  - `close()`：释放模型与 GPU。
  - 需要在同一 worker 内重叠多条 episode 时，另加类属性 `supports_concurrent_requests = True`，并保证模型调用串行。
- 节点的模型代码只在 `setup`、`annotate` 内部导入，保证控制器导入节点包时不触发模型依赖。
- 节点 README，包含五个二级标题：`环境与资产`、`输入与调度`、`输出契约`、`执行与恢复`、`验证与相关文档`。文档测试会检查它们。

返回的每个产物是一条字典：`path`（相对于 `output.root`）、`logical_path`（输出根下的逻辑路径）、`quality_status`（`"passed"`）和 `metadata`（例如 `{"kind": "parquet_part"}` 或 `{"kind": "video"}`）。控制器校验通过后才验收。

### 2. 登记

在 `dap/registry.py` 的 `NODES` 中添加：

```python
"mypipeline": NodeDefinition(
    "mypipeline", "episode_camera", "dap.annotations.mypipeline.annotator:MyPipelineAnnotator",
    defaults={"batch_size": 8},                 # 参数默认值
    required=("model_revision",),                # 必填参数
    rules=_mypipeline_rules,                     # 跨字段的参数校验；单字段校验写在规则函数里
    one_span_per_episode=True,                   # 读取器要求每条 episode 一个数据片段和一个视频片段
    table_layout="sparse",                       # 表格按采样行输出；"dense" 对齐源行
    validate_output="dap.annotations.mypipeline.publication:validate_output",
),
```

`NodeDefinition` 的字段分为几组：参数规则、任务形态（按视频、episode × 相机或 episode）、执行钩子、输出布局与命名空间、worker 资源与固定源码、发布方式、视频输出。每个字段的含义见其注释。通用参数检查（未知名称、缺失、类型）自动进行；节点特有的约束写成 `rules` 函数，抛出 `ValueError`。

### 3. 模板与文档

- `configs/nodes/mypipeline.yaml`：带注释的节点模板，参数必须在定义表中。
- `configs/environment.example.yaml`：增加该节点运行时的示例条目。
- [管线一览](pipelines.zh.md)：增加一行并链接节点 README（文档测试要求每个登记的节点都在其中）。
- 按需在[配置参考](configuration.zh.md)、[读取结果](reading_outputs.zh.md)补充字段与输出语义。

### 4. 测试

- 在 `tests/mypipeline/` 下用合成输入测试预处理、推理后处理和输出格式；模型推理用替身，但不要绕过采样、时间映射、序列化和质量检查。
- 涉及公共输出契约的改动在 `tests/contracts/` 保留回归用例。
- 用测试数据集生成计划的用例参照 `tests/dap/test_config_plan.py`。

### 5. 节点专属代码的取舍

只在有共同需求时才共享代码；不要让一个节点导入另一个节点的模型运行时。数据集特有的知识写成 YAML 声明，不写进 Python。

## 工程约定摘要

- 公共函数、类和方法使用类型标注与 Google 风格 docstring。
- 日志用 `loguru`，不使用 `print`；机器可读的命令行结果写标准输出，日志写标准错误。
- 在外部边界（CLI 与配置、数据集 metadata、解码后的媒体、模型输出、持久化产物）做校验；内部层之间不重复校验已建立的约束。
- vendored 的第三方源码视为上游依赖，只在必要时修改并说明原因。
- 模板与文档不包含任何集群、桶、账号或个人路径。
- 改动公共参数或输出契约时，同时更新实现、节点 YAML、示例、文档和测试。

## 文档约束

`tests/test_documentation.py` 保证文档可导航：

- `README.md`、`scripts/README.md`、`configs/README.md`、`docs/**/*.md` 与各节点 README 中的本地链接必须指向存在的文件；带锚点的链接必须匹配目标文件的某个标题。代码块内的内容不检查。
- 锚点由标题文字生成：转小写，去掉除字母、数字、下划线、连字符和空格以外的字符，空格换成连字符。引用中文标题时同样适用，例如「## 续跑与补传」的锚点是 `#续跑与补传`。
- 每个登记的节点必须出现在 `docs/pipelines.md`，且其 README 含上文五个标题。
- 每个页面都有中英两个版本：英文版是默认文件（无后缀），正文不含中文；中文版在文件名后加 `.zh`，链接指向对应的 `.zh.md`，锚点按中文标题生成。英文节点 README 含对应的五个英文标题。
- 每个页面第一行是语言切换链接，形如 `[English](development.md) | [简体中文](development.zh.md)`，两种语言的页面都要有。

新增或移动文档后运行：

```bash
python -m pytest -q tests/test_documentation.py
```

## 文档站点

`docs/` 同时是 [MkDocs](https://www.mkdocs.org/) 站点的源目录：英文页位于根路径，中文页位于 `/zh/`，页眉的语言菜单打开当前页的另一种语言。

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve     # 本地预览，默认 http://127.0.0.1:8000
python -m mkdocs build     # 生成静态站点到 site/
```

- 站点配置在 `mkdocs.yml`。`scripts/mkdocs_hooks.py` 在每次构建前把 `dap/annotations/<节点>/README*.md` 复制为 `docs/pipelines/<节点>*.md`，把各页中指向节点 README 的链接改写到这些页面，并去掉页首的语言切换行；`docs/pipelines/` 是生成目录，不入库。
- 标题锚点与 GitHub 的规则一致。MkDocs 默认丢弃非 ASCII 字符，会把中文标题变成空锚点，因此 hook 为站点设置与测试相同的规则。
- 发布站点时把 `mkdocs.yml` 中注释掉的 `repo_url` 改为仓库地址，节点页中指向源码与配置模板的链接会变成仓库链接。
