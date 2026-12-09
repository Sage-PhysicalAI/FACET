[English](development.md) | [简体中文](development.zh.md)

# Development and tests

This page is for developers who modify or extend DFP: setting up a development environment, running the tests, understanding the version constraints of the output schema, and maintaining this bilingual documentation. For the steps to implement a new filter, see [Implementing a new filter](new-filter.md).

## Development environment

```bash
git clone https://github.com/Sage-PhysicalAI/FACET.git
cd FACET/DFP
python -m pip install -e '.[dev,mjcf,diagnostics,video-state,similarity,download]'
python -m pytest
```

The `addopts` in `pyproject.toml` exclude the tests marked `integration` by default; the remaining tests need no real data, GPU or network and cover reading, signal preprocessing, each filter, scheduling, storage and outputs with synthetic data and model stand-ins. `video-state` installs PyTorch; you can leave it out when you only change core logic, and tests that depend on optional packages are skipped automatically.

## Test layout

| Directory | Contents |
| --- | --- |
| `tests/unit/` | Unit tests, organized by module |
| `tests/integration/` | Integration tests that need the real datasets under `$DFP_DATA_ROOT` |
| `tests/golden/` | End-to-end benchmarks on a fixed synthetic dataset: `baseline_v2/` is the input and `expected/` is the expected output |
| `tests/support/` | Test helpers: configuration builders, LeRobot v3 fixtures, VLM configuration |
| `tests/test_documentation.py` | Checks of the documentation navigation and bilingual completeness |

To run the integration tests:

```bash
export DFP_DATA_ROOT=/path/to/datasets
python scripts/download_sample_dataset.py
python -m pytest -m integration
```

`download_sample_dataset.py` writes `dfp_sample_manifest.json`, which the integration tests use to locate the sample dataset.

## Output schema version

Any change to the structure or the serialization of the persisted outputs must increment `OUTPUT_SCHEMA_VERSION` in `dfp/io/results.py`; a change to the golden expected files requires an increment as well. CI checks this contract with the following command:

```bash
python scripts/check_version_guard.py --base origin/main
```

Update the golden files only explicitly, and review the diff before committing:

```bash
python -m pytest --update-golden
```

## Code style

- The formatter is `black` (line length 88, version pinned in the `dev` extra): `python -m black --check .`.
- Secret scanning uses `gitleaks` (`.gitleaks.toml` enables the default rule set). It is a standalone tool, not a Python runtime dependency; keep credentials only in the local S3 credentials file or in environment variables, and never write them into YAML, tests or documentation.
- The public configuration templates and documentation contain no cluster, bucket, account or personal paths.

## Documentation site

`docs/` is also the source directory of the MkDocs site: the English pages live under the root path and the Chinese pages (file name plus `.zh`) under `/zh/`; the language menu in the header opens the current page in the other language.

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve           # Local preview at http://127.0.0.1:8000 by default
python -m mkdocs build --strict  # Build the static site into site/, with warnings treated as errors
```

- The site configuration is in `mkdocs.yml`. With `--strict`, pages that are not listed in the navigation and unrecognized links both fail the build; exclude directories you do not want to publish with `exclude_docs`.
- Every page exists in both languages: English is the default file (no suffix) and contains no Chinese prose; the Chinese version has `.zh` added to its file name, its links point to the matching `.zh.md` pages, and anchors are generated from the Chinese headings.
- The first line of every page after the front matter is the language-switch link, of the form `[English](development.md) | [简体中文](development.zh.md)`, on the pages of both languages; `scripts/mkdocs_hooks.py` removes this line at build time.
- Heading anchors follow the GitHub rule: lowercase, drop every character except letters, digits, underscores, hyphens and spaces, and replace spaces with hyphens. The same applies to Chinese headings. For example, the anchor of `## Exit codes` is `#exit-codes`. The hook sets the same rule for the site; MkDocs drops non-ASCII characters by default, which breaks the anchors of Chinese headings.
- `tests/test_documentation.py` checks these constraints: local links and anchors must be valid, every page must have an English version and the switch line, and English pages must contain no Chinese in the body. After adding or moving documentation, run:

```bash
python -m pytest -q tests/test_documentation.py
```

- To publish the site with containers: `docker compose -f compose.docs.yaml up --build`, see [Self-hosting](../self-hosting.md).
