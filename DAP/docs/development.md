[English](development.md) | [简体中文](development.zh.md)

# Development guide

This page is for developers who modify or extend DAP: setting up a development environment, running the tests, understanding the code conventions, and the steps for adding an annotation node. The repository-level engineering rules are defined by [AGENTS.md](../AGENTS.md) in the root directory; this page is only a tour.

## Development environment

Install the test dependencies on top of the controller environment:

```bash
python -m pip install -e '.[controller,test]'
python -m pip check
python -m pytest -q tests
```

Ordinary unit tests do not require a GPU, production data or model downloads; with small synthetic datasets and model stubs they cover planning, scheduling, storage, publishing and the output contracts of each node. Some node tests need the corresponding third-party sources (for example the sam3 patches for instance segmentation); run `python scripts/setup_third_party.py` first.

Tests that need real resources or assets are skipped by default and are enabled explicitly with environment variables:

| Environment variable | Tests enabled |
| --- | --- |
| `DAP_RUN_RAY_TESTS=1` | Integration tests with real Ray processes (CPU model stubs) |
| `DAP_YAM_ASSETS=<directory>` | Validates the forward kinematics of the calibration node with the official YAM scenes and meshes |

```bash
DAP_RUN_RAY_TESTS=1 python -m pytest -q tests/dap/test_execution.py -m ray_integration
```

Before delivery, run a regression following the checklist in [Environments and dependencies](runtime_dependencies.md#release-acceptance), and run `git diff --check`.

## Code structure

| Directory | Responsibility | Dependency constraint |
| --- | --- | --- |
| `dap/cli.py`, `dap/config.py` | Command-line entry point; parsing and validation of the four kinds of YAML | Does not import model backends |
| `dap/registry.py` | The `NodeDefinition` and `NODES` definition tables: how nodes are scheduled, validated and published | The only place that lists nodes by name |
| `dap/contracts.py` | The JSON contract shared by the controller and the model process: `ArtifactWriter`, `ObjectRef`, fingerprints | Pure standard library |
| `dap/lerobot/`, `dap/execution/plan.py` | Reads LeRobot v3 metadata and generates tasks and output dependencies | Does not import model backends |
| `dap/media/` | Dataset-level adapters (row-to-frame projection, clock matching) and video reading and writing | Contains no dataset special cases |
| `dap/execution/` | Ray scheduling, workers, progress and incremental publishing | Does not import model backends |
| `dap/runtime/` | Starts the model process with the specified interpreter and manages requests, heartbeats and exit | Does not import model backends |
| `dap/storage/`, `dap/outputs/` | Input cache, result acceptance, table and video assembly, delivery | Does not import model backends |
| `dap/annotations/<node>/` | The node's model, preprocessing, inference and output semantics; model imports happen only here | May depend on its own model environment |
| `tests/` | pytest organized by domain; `tests/contracts/` holds the regression cases for the common output contracts | — |
| `scripts/`, `configs/`, `docs/` | Environment preparation tools, configuration templates, documentation | — |

### Boundary between the controller and the model process

The common layer (everything outside `registry.py`) does not branch on node names. The scheduling shape and output layout of a node are declared by the properties of its `NodeDefinition`; differences that cannot be expressed as properties are written as `module:function` paths that point to an implementation inside the node package, which the common layer loads when needed. The model process runs in a separate Python environment and communicates with the controller through a JSON-lines protocol; the controller never imports Torch or a model backend.

Differences between datasets do not enter Python: the row-to-frame mapping, the clock policy, episode-level auxiliary tables and path templates are all declared in the dataset YAML.

## Adding an annotation node

Take a new node `mypipeline` as an example.

### 1. Implement the node package

Create `dap/annotations/mypipeline/` and provide at least:

- `annotator.py`: one class that implements three methods.
  - `setup(params)`: loads the model. `params` is the parameter dictionary with the defaults and the YAML values merged.
  - `annotate(work, output)`: processes one task and returns the list of artifacts. `work` is the task from the plan (with `episodes`, `camera`, `local_source` and so on), and `output` is the [`ArtifactWriter`](../dap/contracts.py); use `output.path("relative path")` to allocate the local files for this attempt.
  - `close()`: releases the model and the GPU.
  - To overlap several episodes within the same worker, also add the class attribute `supports_concurrent_requests = True` and make sure that model calls are serialized.
- The model code of the node is imported only inside `setup` and `annotate`, so that importing the node package in the controller does not trigger model dependencies.
- A node README that contains five second-level headings: `Environment and assets`, `Inputs and scheduling`, `Output contract`, `Execution and recovery`, `Verification and related documentation`. The documentation tests check them.

Each returned artifact is a dictionary: `path` (relative to `output.root`), `logical_path` (the logical path under the output root), `quality_status` (`"passed"`) and `metadata` (for example `{"kind": "parquet_part"}` or `{"kind": "video"}`). The controller accepts it only after its validation passes.

### 2. Register

Add the following to `NODES` in `dap/registry.py`:

```python
"mypipeline": NodeDefinition(
    "mypipeline", "episode_camera", "dap.annotations.mypipeline.annotator:MyPipelineAnnotator",
    defaults={"batch_size": 8},                 # parameter defaults
    required=("model_revision",),                # required parameters
    rules=_mypipeline_rules,                     # cross-field parameter validation; single-field validation goes in the rule function
    one_span_per_episode=True,                   # the reader requires one data span and one video span per episode
    table_layout="sparse",                       # the table is output by sampled rows; "dense" aligns to the source rows
    validate_output="dap.annotations.mypipeline.publication:validate_output",
),
```

The fields of `NodeDefinition` fall into several groups: parameter rules, task shape (by video, episode × camera or episode), execution hooks, output layout and namespace, worker resources and pinned sources, publishing method, and video output. See the comment of each field for its meaning. The generic parameter checks (unknown names, missing values, types) run automatically; node-specific constraints are written as a `rules` function that raises `ValueError`.

### 3. Templates and documentation

- `configs/nodes/mypipeline.yaml`: an annotated node template; its parameters must be in the definition table.
- `configs/environment.example.yaml`: add an example entry for the node's runtime.
- [Pipeline overview](pipelines.md): add a row and link the node README (the documentation tests require every registered node to be in it).
- Where needed, add fields and output semantics to the [configuration reference](configuration.md) and [Reading the outputs](reading_outputs.md).

### 4. Tests

- Under `tests/mypipeline/`, test the preprocessing, inference post-processing and output format with synthetic inputs; use stubs for model inference, but do not bypass sampling, time mapping, serialization and quality checks.
- For changes that involve the common output contracts, keep regression cases in `tests/contracts/`.
- For cases that generate a plan from the test dataset, refer to `tests/dap/test_config_plan.py`.

### 5. What belongs in node-specific code

Share code only when there is a common need; do not let one node import the model runtime of another. Write dataset-specific knowledge as YAML declarations, not into Python.

## Summary of engineering conventions

- Public functions, classes and methods use type annotations and Google-style docstrings.
- Logging uses `loguru`, not `print`; machine-readable command-line results go to standard output and logs go to standard error.
- Validate at the external boundaries (CLI and configuration, dataset metadata, decoded media, model output, persisted artifacts); inner layers do not re-validate constraints that are already established.
- Treat vendored third-party sources as upstream dependencies; modify them only when necessary and state the reason.
- Templates and documentation contain no cluster, bucket, account or personal paths.
- When you change a common parameter or output contract, update the implementation, the node YAML, the examples, the documentation and the tests together.

## Documentation constraints

`tests/test_documentation.py` keeps the documentation navigable:

- Local links in `README.md`, `scripts/README.md`, `configs/README.md`, `docs/**/*.md` and each node README must point to existing files; links with an anchor must match a heading in the target file. Content inside code blocks is not checked.
- Anchors are generated from the heading text: lowercase; drop every character except letters, digits, underscore, hyphen and space; spaces become hyphens. For example, the anchor of `## Resume and result delivery` is `#resume-and-result-delivery`.
- Every registered node must appear in `docs/pipelines.md`, and its README must contain the five headings above.
- Every page exists in both languages: English is the default file (no suffix); the Chinese file carries the `.zh` suffix, its links point to the `.zh.md` twins and its anchors are generated from the Chinese headings. The default page contains no Chinese prose, and the English node README contains the five English headings above.
- The first line of every page is the language switch, for example `[English](development.md) | [简体中文](development.zh.md)`, in both languages.

After adding or moving documentation, run:

```bash
python -m pytest -q tests/test_documentation.py
```

## Documentation site

`docs/` is also the source directory of the [MkDocs](https://www.mkdocs.org/) site: the English pages live under the root path, the Chinese pages under `/zh/`, and the language menu in the header opens the current page in the other language.

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve     # local preview, by default at http://127.0.0.1:8000
python -m mkdocs build     # writes the static site to site/
```

- The site is configured in `mkdocs.yml`. Before every build `scripts/mkdocs_hooks.py` copies `dap/annotations/<node>/README*.md` to `docs/pipelines/<node>*.md`, rewrites links to node READMEs onto those pages and removes the language-switch line; `docs/pipelines/` is generated and not committed.
- Heading anchors follow GitHub's rule. MkDocs drops non-ASCII characters by default, which would turn every Chinese heading into an empty anchor, so the hook applies the same rule as the tests to the site.
- When publishing the site, set the commented-out `repo_url` in `mkdocs.yml` to the repository URL; links to source files and configuration templates in the node pages then become links to the repository.
