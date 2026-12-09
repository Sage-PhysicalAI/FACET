#!/usr/bin/env bash
set -euo pipefail

# Install the minimal runtime used by the production edge pipeline.
#
# The edge pipeline keeps SAUGE source in this repository and loads the three
# checkpoints from the shared model cache. It does not need the normal-model
# stack (diffusers, transformers, accelerate, or related packages).
#
# Usage:
#   conda create -n edge python=3.10 -y -c conda-forge --override-channels
#   EDGE_PYTHON=/path/to/envs/edge/bin/python \
#     TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
#     bash scripts/install_edge_env.sh
#
# Optional variables:
#   PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
#   EDGE_INSTALL_TESTS=0  # omit pytest when only the runtime is needed
#   SAUGE_ROOT=/path/to/SAUGE

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${EDGE_PYTHON:-python3}"
PIP_INDEX="${PIP_INDEX:-}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
SAUGE_ROOT="${SAUGE_ROOT:-$ROOT_DIR/dap/annotations/edge/third_party/SAUGE}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

PIP_INDEX_ARGS=()
if [[ -n "$PIP_INDEX" ]]; then
  PIP_INDEX_ARGS=(--index-url "$PIP_INDEX")
fi

RUNTIME_INDEX_ARGS=("${PIP_INDEX_ARGS[@]}" --extra-index-url "$TORCH_INDEX_URL")

if [[ ! -f "$SAUGE_ROOT/model/sauge_vitb.py" || ! -f "$SAUGE_ROOT/segment_anything/__init__.py" ]]; then
  echo "SAUGE source is incomplete or missing: $SAUGE_ROOT" >&2
  exit 1
fi

echo "[env] python: $PYTHON_BIN"
"$PYTHON_BIN" -V
"$PYTHON_BIN" -m pip install "${PIP_INDEX_ARGS[@]}" -U pip wheel

echo "[1/3] Install edge runtime requirements"
"$PYTHON_BIN" -m pip install "${RUNTIME_INDEX_ARGS[@]}" \
  -r "$ROOT_DIR/dap/annotations/edge/requirements.txt"

"$PYTHON_BIN" -m pip install "${PIP_INDEX_ARGS[@]}" -e "$ROOT_DIR"

echo "[2/3] Install optional test dependency"
if [[ "${EDGE_INSTALL_TESTS:-1}" == "1" ]]; then
  "$PYTHON_BIN" -m pip install "${PIP_INDEX_ARGS[@]}" 'pytest>=8,<9'
fi

echo "[3/3] Verify runtime imports and the vendored SAUGE source"
EDGE_REPO_ROOT="$ROOT_DIR" SAUGE_ROOT="$SAUGE_ROOT" "$PYTHON_BIN" - <<'PY'
import importlib
import os
import sys
from pathlib import Path

from loguru import logger

for name in ("numpy", "cv2", "pyarrow", "loguru", "einops", "PIL", "yaml", "torch", "torchvision", "triton"):
    module = importlib.import_module(name)
    logger.info("{}: {}", name, getattr(module, "__version__", "ok"))

import torch

logger.info("cuda_available: {}", torch.cuda.is_available())
logger.info("torch_cuda: {}", torch.version.cuda)
if not torch.cuda.is_available():
    logger.warning("edge production inference requires a CUDA-visible GPU")

root = Path(os.environ["SAUGE_ROOT"])
sys.path.insert(0, os.environ["EDGE_REPO_ROOT"])
from dap.annotations.edge.edge_backends import _import_sauge

_import_sauge(root)
logger.info("SAUGE source: {}", root)
PY

"$PYTHON_BIN" -m pip check

cat <<EOF

[done] edge runtime installed.
Python: $PYTHON_BIN
Source: $SAUGE_ROOT
Configure model checkpoints in configs/nodes/edge.yaml and the installed
interpreter in configs/environment.example.yaml before planning a run.
EOF
