#!/usr/bin/env bash
# Example: bash scripts/download_assets.sh --pipeline depth --check
set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON_BIN:-python3}" "$ROOT_DIR/scripts/download_assets.py" "$@"
