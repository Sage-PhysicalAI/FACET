"""Identify first-party executable code consistently on drivers and model workers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from dap.registry import definition

SHARED_CODE = ("dap/contracts.py", "dap/outputs/parquet.py", "dap/outputs/file_tables.py", "dap/outputs/metadata.py",
               "dap/outputs/video_metadata.py", "dap/outputs/videos.py", "dap/outputs/tabular.py",
               "dap/execution/worker.py", "dap/execution/video_tasks.py", "dap/execution/resident.py")


def computation_revision(node: str, root: Path | None = None) -> str:
    """Identify result-producing code independently of deployment orchestration.

    Shared readers, media transforms and table writers participate in the
    identity. Scheduling, transport and CLI changes do not. Inference adapters and
    semantic output assembly are included conservatively. Model
    assets and external dependencies remain bound by the runtime identity.
    """
    root = root or Path(__file__).resolve().parents[1]
    directories = [f'dap/annotations/{node}', 'dap/lerobot', 'dap/media']
    directories += [f'dap/{path}' if path.endswith('.py') else f'dap/{path}/' for path in definition(node).extra_code]
    paths = {path for directory in directories for path in (root / directory).rglob('*.py')
             if not {'third_party', 'vendor', '__pycache__'}.intersection(path.parts)}
    paths.update(root / name for name in SHARED_CODE)
    digest = hashlib.sha256(b'computation\0')
    for path in sorted(paths):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b'\0')
            digest.update(path.read_bytes())
    return digest.hexdigest()


def code_revision(root: Path | None = None) -> str:
    """Hash executable sources; models and vendored runtimes use deployment identities.

    Args:
        root: Optional captured code root to verify before GPU submission.

    Returns:
        SHA-256 identity independent of the absolute installation directory.
    """
    root = root if root is not None else Path(__file__).resolve().parents[1]
    excluded = {"third_party", "thirdparty", "vendor", "vendored", "tests", ".git", "__pycache__"}
    digest = hashlib.sha256()
    for directory in ("dap",):
        for path in sorted((root / directory).rglob("*.py")):
            if not path.is_file() or excluded.intersection(path.relative_to(root).parts):
                continue
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()
