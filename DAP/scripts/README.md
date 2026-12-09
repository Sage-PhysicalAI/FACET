[English](README.md) | [简体中文](README.zh.md)

# Tool entry points

Annotation jobs are always run through `dap` (equivalent to `python -m dap.cli`): `plan → run → progress`, plus `publish` for resuming. This directory only contains environment preparation tools and does not provide a second scheduling entry point.

| Purpose | Entry point | Notes |
| --- | --- | --- |
| Initialize third-party sources and patches | `python scripts/setup_third_party.py` | Fetches the submodules according to `third_party/manifest.json` and applies `patches/`; `--check` runs a read-only verification |
| Download / verify model assets | `python scripts/download_assets.py --pipeline <node>` | Downloads according to `assets/assets.yaml` and checks SHA-256; `--check` only verifies, `--list` only lists the manifest |
| Environment preflight for the selected nodes | `python scripts/check_environment.py <run.yaml>` | Checks the interpreter, dependencies, source version and model paths; loads no weights and uses no GPU |
| Install the edge node environment | `bash scripts/install_edge_env.sh` | Optional; the edge node can also be installed manually as described in its README |

Typical order:

```bash
python scripts/setup_third_party.py
python scripts/download_assets.py --pipeline <node>
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
python -m dap.cli run --plan my-deploy/plan.json
```

`download_assets.sh` is a thin wrapper around `download_assets.py` (use `PYTHON_BIN` to select the interpreter).

Conventions: a new tool must provide `--help` and distinguish read-only checks from write operations; JSON results are written to stdout and logs to stderr; never log credentials and never overwrite source data.
