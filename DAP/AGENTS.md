# AGENTS.md

You are an expert Python software engineer and architect. Write code that is clear, readable, easy to debug, and thoroughly tested. Prefer the simplest implementation that satisfies the current requirements. Prioritize long-term maintainability over clever one-liners and speculative abstractions.

## Project Context

This repository combines a shared workflow controller with independently runnable annotation pipelines. Each pipeline may have its own models, datasets, dependencies, and output contracts.

Keep this root document focused on repository-wide engineering rules. Document pipeline-specific installation, model choices, data schemas, and operational constraints in the relevant pipeline README or documentation. Use a local `AGENTS.md` when a pipeline needs additional development instructions. Adding a pipeline should not require updating a pipeline inventory here.

Read the relevant pipeline README, implementation, node YAML, and tests before making changes. Verify paths and CLI options against the current checkout; documentation can lag behind implementation.

## Repository Boundaries

- `dap/` owns Ray planning/execution, pinned input storage, resident-process lifecycle, and immutable incremental publication. Its control plane must not import Torch or model backends. `dap/annotations/<name>/` owns algorithms, model lifecycles and output schemas; model imports belong inside runtime setup/annotation methods.
- `dap/registry.py` is the only place that names nodes. Shared code reads a node's `NodeDefinition` (scheduling shape, output layout, worker resources) and calls the hooks it references inside the node package. A new node needs a registry entry and its hooks, not a branch in shared code. Dataset-specific knowledge never enters Python: row-to-frame mappings, clock policies, episode tables, path templates and prompts are declared in YAML and live in `dap/media/` or the node package.
- `configs/` holds one commented template per kind: `dataset.example.yaml`, `environment.example.yaml`, `run.example.yaml` and `nodes/<type>.yaml`. Templates carry placeholder paths only, never a cluster, bucket or person. Secrets belong in worker-host environments.
- `tests/contracts/` retains regression cases of the public output contracts. Document current runtime contracts in `docs/configuration.md` and test new behavior under the relevant package tests.
- Preserve scheduler-assigned GPU IDs; do not hardcode device assignments inside pipeline implementations. Committed deployment templates must contain placeholder machine paths and no credentials.
- `dap/annotations/<name>/` owns the corresponding model execution, robot or source-format adapters, and outputs. Share code only when there is an actual common requirement; avoid importing one pipeline's heavy runtime into another.
- `scripts/` and `assets/assets.yaml` provide environment setup and asset download configuration. Preserve upstream licenses, notices, and contributor credits.
- Treat vendored code as upstream dependencies. Change it only when required by the task, explain the reason, and avoid unrelated formatting or refactoring.

When changing a public parameter or output contract, update the implementation, node YAML, affected examples, documentation, and tests together.

## Code Style

- **Type hints:** Annotate every function argument and return value using PEP 484-compatible types. Follow the target module's supported Python version and use a consistent annotation style. Prefer concrete types over `Any` where the contract is known.
- **Naming:** Follow PEP 8. Use descriptive names; reserve short names for conventional loop indices or mathematical notation. Prefix booleans with `is_`, `has_`, or `should_`.
- **Docstrings:** Write Google-style docstrings for every class, method, and function. Include `Args`, `Returns`, and `Raises` only when meaningful. Omit `Returns` for callables returning `None` and `Raises` when no exception is intentionally raised. Never add placeholders such as `Args: None`.
- **Examples:** Add a concise, realistic `Example` section for major entry points or public abstractions when it clarifies the workflow.
- **Modularity:** Organize around cohesive responsibilities. Extract a helper only when it represents a meaningful, reusable, or independently testable unit. Keep tightly coupled sequential logic together. Treat 120 lines of core logic as a review signal, not an automatic splitting rule.
- **File structure:** Distinct responsibilities do not always require distinct files. A cohesive dataset adapter may keep metadata reading and sampling-plan construction in one module while retaining clear function boundaries. Keep `utils.py` or `_utils.py` local to the package it serves; do not create a repository-wide collection of unrelated helpers. Use a leading underscore when intentionally marking an internal implementation.
- **Runtime checks:** Trust established internal contracts. Validate at external boundaries, including CLI/config input, dataset metadata, decoded media, model outputs, and persisted artifacts. Avoid repeating the same `isinstance`, coercion, or invariant checks through successive internal layers.
- **Simplicity:** Implement only required behavior. Avoid speculative extensibility, unnecessary compatibility paths, generic frameworks for one use case, and helpers that merely rename a trivial operation.
- **Imports:** Do not add `__all__` by default. Use it only for an intentional public API or wildcard-import contract. Never use redundant aliases such as `from package import Name as Name`. Conventional aliases such as `import numpy as np` are appropriate.
- **Normalization:** Do not add generic `resolve_*` or `normalize_*` layers without a concrete need. Perform necessary path, identifier, or configuration normalization once at the relevant boundary.

Apply these rules to new and modified code. Existing deviations are not precedents, but do not turn a focused task into a repository-wide cleanup.

## Debuggability and Error Handling

- Never use bare `except:` or swallow exceptions with `except Exception: pass`. Catch specific exceptions that can be recovered from or translated meaningfully.
- Add exception handling only for recovery, essential context, or an external-boundary translation. Let unexpected failures propagate rather than reporting success with incomplete outputs.
- Use `from loguru import logger` for new application logging; do not use `print()`. Declare the dependency in the environment that executes the code rather than relying on another pipeline's installation.
- Use `logger.debug()` for diagnostic details, `logger.info()` for milestones, and `logger.error()` or `logger.exception()` for handled failures. Include useful context such as pipeline, source path, episode, shard, or run ID.
- Keep machine-readable CLI output separate from diagnostic logs. Preserve existing stdout contracts with an explicit serializer/output stream, and route logs to stderr. Never log credentials or authorization headers.
- Fail early on invalid external input with meaningful `ValueError` or `TypeError` messages where appropriate. Do not repeatedly validate an already established invariant.

## Environments, Data, and Model Assets

- Use the interpreter and dependencies documented for the affected pipeline. Keep incompatible runtime stacks in separate environments; do not install the root requirements into every environment or upgrade shared dependencies opportunistically.
- Keep controller-only dependencies lightweight. Add dependencies to the narrowest appropriate requirements file and document installation changes.
- Do not commit datasets, generated annotations, source media, model checkpoints, caches, or local environment files. Generate test fixtures under pytest's `tmp_path` instead of checking in large binary assets.
- Keep API keys, storage credentials, and deployment secrets in environment variables or untracked local configuration.
- Run validation against small, explicitly bounded inputs with isolated output directories. Do not use production output paths for tests or overwrite existing annotations to make a rerun succeed.
- Record model identity and resolved revision when reproducibility depends on checkpoint contents. Verify preprocessing, feature semantics, and dependency API behavior against the actual model and library version; do not infer them from names alone.

## Annotation and Output Contracts

- Document input and output semantics explicitly, including applicable units, indexing, interval endpoints, coordinate systems, numerical precision, and transformations. Preserve the affected pipeline's documented conventions rather than imposing one representation on all pipelines.
- Retain the mapping between source data and generated annotations, including sample identity and any relevant temporal or spatial transformations. Do not silently discard provenance needed to interpret or reproduce results.
- Quality and coverage metrics must reflect usable results. Define how missing, invalid, or substituted data is handled; do not count failed processing as successful coverage.
- Changes to identifiers, field meanings, numerical representations, or relationships between output records require an explicit compatibility decision and an output schema version update where applicable.
- Preserve documented non-overwrite guarantees. Define what completion markers and success statuses prove, ensure failed quality checks cannot be mistaken for validated results, and provide a clear recovery path for partial or rejected output.
- Advertise capabilities such as resume, deduplication, and distributed execution only when their behavior is implemented, documented, and tested.

## Testing Requirements

- Whenever adding or changing logic, classes, or functions, add corresponding `pytest` tests. For bug fixes, first reproduce the failure and retain a regression test that distinguishes the broken behavior from the corrected behavior.
- Organize tests by pipeline and responsibility, with descriptive test module names. Follow Arrange-Act-Assert and cover normal inputs, boundaries, and relevant errors.
- Use `pytest.fixture`, `tmp_path`, and `unittest.mock` or `pytest-mock` to isolate filesystem state, external APIs, network calls, subprocesses, and time. Ordinary unit tests must not require production datasets, credentials, model downloads, or a GPU.
- Test real transformations and storage behavior with small synthetic inputs. Mock model inference where appropriate, but do not mock away the sampling, time mapping, serialization, or QC behavior being tested.
- Protocol changes need tests for affected parameter rendering, defaults, subprocess behavior, resource handling, or metrics. Pipeline changes need focused tests for their affected contracts; passing protocol tests alone does not validate model pipelines.
- Keep real model/GPU integration tests explicitly opt-in. Record the interpreter, dependency versions, model revision, bounded input selection, command, and observed result. Distinguish checks using model substitutes from actual inference.

## Verification and Delivery

Run commands from the repository root unless a pipeline explicitly requires a different working directory. Choose checks appropriate to the change:

```bash
python -m pytest -q tests
python -m dap.cli list
DAP_RUN_RAY_TESTS=1 python -m pytest -q tests/dap/test_execution.py -m ray_integration
git diff --check
git status --short
```

- Run the affected pipeline's tests as well. Check syntax only for touched first-party modules; avoid blanket compilation of vendored dependencies with a potentially incompatible interpreter.
- `dap plan` validates pinned metadata and selection without running models. Neither planning nor pipeline-specific dry-runs prove successful inference or output quality.
- When changing dependencies, run `python -m pip check` in the affected environment. Do not equate this with runtime validation.
- Before finishing an implementation, review the whole change for redundant helpers, duplicate validation, unused branches, dead code, speculative abstractions, and unnecessary public exports. Simplify and rerun the relevant tests after changes.
- Briefly explain the intended approach before editing. Deliver complete implementations without placeholders, and preserve existing type and interface contracts unless the task requires changing them.
- Report what changed, why, what was actually tested, and any remaining limitations. If an environment, GPU, dataset, or credential is unavailable, state which checks were not run. Never claim completion or successful inference based only on imports, syntax checks, mocks, or dry-run output.
