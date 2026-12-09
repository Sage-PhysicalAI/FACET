[English](development.md) | [简体中文](development.zh.md)

# 开发与测试

本页面向修改或扩展 DFP 的开发者：搭建开发环境、运行测试、理解输出 schema 的版本约束，以及维护这份双语文档。实现一个新 Filter 的步骤见[实现新的 Filter](new-filter.zh.md)。

## 开发环境

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DFP
python -m pip install -e '.[dev,mjcf,diagnostics,video-state,similarity,download]'
python -m pytest
```

`pyproject.toml` 的 `addopts` 默认排除带 `integration` 标记的测试；其余测试不需要真实数据、GPU 或网络，用合成数据与模型替身覆盖读取、信号预处理、各 Filter、调度、存储与输出。`video-state` 会安装 PyTorch，只改核心逻辑时可以不装；依赖可选包的测试会自动跳过。

## 测试布局

| 目录 | 内容 |
| --- | --- |
| `tests/unit/` | 按模块划分的单元测试 |
| `tests/integration/` | 需要 `$DFP_DATA_ROOT` 下真实数据集的集成测试 |
| `tests/golden/` | 固定合成数据集上的端到端基准：`baseline_v2/` 为输入，`expected/` 为期望输出 |
| `tests/support/` | 测试辅助：配置构造、LeRobot v3 fixture、VLM 配置 |
| `tests/test_documentation.py` | 文档导航与双语完整性检查 |

运行集成测试：

```bash
export DFP_DATA_ROOT=/path/to/datasets
python scripts/download_sample_dataset.py
python -m pytest -m integration
```

`download_sample_dataset.py` 会写出 `dfp_sample_manifest.json`，集成测试据此定位样例数据集。

## 输出 schema 版本

持久化输出的结构或序列化方式发生任何变化，都必须递增 `dfp/io/results.py` 中的 `OUTPUT_SCHEMA_VERSION`；golden 期望文件的变化同样要求递增。CI 中用下面的命令核对这一契约：

```bash
python scripts/check_version_guard.py --base origin/main
```

golden 只能显式更新，并在提交前审阅差异：

```bash
python -m pytest --update-golden
```

## 代码风格

- 格式化工具为 `black`（行宽 88，版本固定在 `dev` extra 中）：`python -m black --check .`。
- 密钥扫描使用 `gitleaks`（`.gitleaks.toml` 启用默认规则集）。它是独立工具，不是 Python 运行时依赖；凭据只放在本地的 S3 凭据文件或环境变量里，不写入 YAML、测试或文档。
- 公开的配置模板与文档不包含任何集群、桶、账号或个人路径。

## 文档站点

`docs/` 同时是 MkDocs 站点的源目录：英文页位于根路径，中文页（文件名加 `.zh`）位于 `/zh/`，页眉的语言菜单打开当前页的另一种语言。

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve           # 本地预览，默认 http://127.0.0.1:8000
python -m mkdocs build --strict  # 生成静态站点到 site/，警告视为错误
```

- 站点配置在 `mkdocs.yml`。`--strict` 下，未列入导航的页面和无法识别的链接都会使构建失败；不想发布的目录用 `exclude_docs` 排除。
- 每个页面都有中英两个版本：英文版是默认文件（无后缀），正文不含中文；中文版文件名加 `.zh`，链接指向对应的 `.zh.md`，锚点按中文标题生成。
- 每个页面在 front matter 之后的第一行是语言切换链接，形如 `[English](development.md) | [简体中文](development.zh.md)`，两种语言的页面都要有；`scripts/mkdocs_hooks.py` 在构建时去掉这一行。
- 标题锚点与 GitHub 的规则一致：转小写，去掉除字母、数字、下划线、连字符和空格以外的字符，空格换成连字符。引用中文标题时同样适用，例如「## 退出码」的锚点是 `#退出码`。hook 为站点设置相同的规则；MkDocs 默认会丢弃非 ASCII 字符，中文标题的锚点会因此失效。
- `tests/test_documentation.py` 检查以上约束：本地链接与锚点必须有效，每个页面都有中文版和切换行，默认页正文不含中文。新增或移动文档后运行：

```bash
python -m pytest -q tests/test_documentation.py
```

- 用容器发布站点：`docker compose -f compose.docs.yaml up --build`，见 [Self-host 部署](../self-hosting.zh.md)。
