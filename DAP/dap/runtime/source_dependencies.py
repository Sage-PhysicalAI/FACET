"""Verify pinned runtime sources without importing model frameworks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from loguru import logger

from dap.registry import definition


def prepare_repository(root: Path, entry: dict[str, Any], should_check: bool) -> None:
    """Reject commit drift and conflicting local edits; preserve unrelated edits."""
    repository = root / entry["path"]
    head = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != entry["commit"]:
        raise ValueError(f"Unexpected commit in {entry['path']}: {head}")
    if entry.get("patch"):
        patch = root / entry["patch"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != entry["patch_sha256"]:
            raise ValueError(f"Patch checksum mismatch: {patch}")
        command = ["git", "-C", str(repository), "apply"]
        applied = subprocess.run(
            command + ["--reverse", "--check", str(patch)],
            capture_output=True,
            check=False,
        )
        if applied.returncode:
            if should_check:
                raise ValueError(f"Patch not applied: {patch}; run python scripts/setup_third_party.py in {root}")
            subprocess.run(command + ["--check", str(patch)], check=True)
            subprocess.run(command + [str(patch)], check=True)
    logger.info("Verified {} at {}", entry["name"], head)


def check_node_sources(node: dict[str, Any], runtime: dict[str, Any]) -> None:
    """Check the actual selected source trees before allocating or loading models.

    These are the repositories already pinned by third_party/manifest.json.
    A parameter may select a mode that needs no model source at all.
    """
    spec = definition(node['type'])
    params = node.get('params', {})
    if not spec.sources or (spec.sources_unless and params.get(spec.sources_unless[0]) == spec.sources_unless[1]):
        return
    environment = {**os.environ, **runtime.get('env', {})}
    root = Path(environment.get('ANNO_RESOURCE_ROOT', runtime['working_dir'])).expanduser().resolve()
    manifest = root / 'third_party/manifest.json'
    if not manifest.is_file():
        raise ValueError(f'Missing pinned source manifest: {manifest}; point ANNO_RESOURCE_ROOT at the prepared source checkout')
    entries = {entry['name']: entry for entry in json.loads(manifest.read_text())['repositories']}
    overrides = {name: params[key] for name, key in spec.source_overrides.items() if params.get(key)}
    overrides.update({name: environment[key] for name, key in spec.source_env.items() if environment.get(key)})
    for name in spec.sources:
        entry = dict(entries[name])
        if name in overrides:
            entry['path'] = str(Path(overrides[name]).expanduser().resolve())
        prepare_repository(root, entry, True)
