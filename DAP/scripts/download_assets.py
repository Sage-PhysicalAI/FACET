"""Fetch and verify pipeline assets; example: download_assets.sh --pipeline depth.

Existing targets are replaced only after a complete SHA256-verified download.
Use --check for a read-only inventory or --list to inspect the selected manifest.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    """Hash a file without loading model weights into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_assets(
    manifest: Path, root: Path, pipelines: list[str]
) -> list[dict[str, Any]]:
    """Validate destinations, hashes and sources before any writes or downloads."""
    content = yaml.safe_load(manifest.read_text())
    assets = [dict(item, manual=False) for item in content.get("assets", [])]
    assets += [dict(item, manual=True) for item in content.get("manual_assets", [])]
    for item in assets:
        owners = item.get("pipelines")
        if not isinstance(owners, list) or not owners or any(not isinstance(name, str) or not name.strip() for name in owners):
            raise ValueError(f"Asset requires explicit pipeline ownership: {item.get('name', '<unnamed>')}")
    known = {name for item in assets for name in item["pipelines"]}
    if set(pipelines) - known:
        raise ValueError(f"Unknown pipelines: {sorted(set(pipelines) - known)}")
    selected = []
    names, targets = set(), set()
    for item in assets:
        if pipelines and not set(pipelines).intersection(
            item["pipelines"]
        ):
            continue
        name = item["name"]
        relative = Path(item["target"])
        target = (root / relative).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not target.is_relative_to(root.resolve())
        ):
            raise ValueError(f"Asset target escapes root: {name}")
        if name in names or target in targets:
            raise ValueError(f"Duplicate asset name or target: {name}")
        names.add(name)
        targets.add(target)
        digest = item.get("sha256", "")
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Asset requires a SHA256 digest: {name}")
        if not item["manual"]:
            if bool(item.get("url")) == bool(item.get("gdrive_id")):
                raise ValueError(f"Asset needs exactly one download source: {name}")
            if item.get("url") and urlparse(item["url"]).scheme != "https":
                raise ValueError(f"Asset requires an HTTPS URL: {name}")
        selected.append(dict(item, path=target))
    if not selected:
        raise ValueError("No assets selected")
    return selected


def is_verified(path: Path, asset: dict[str, Any]) -> bool:
    """Reject partial, corrupted or mismatched model files."""
    return (
        path.is_file()
        and (
            asset.get("size_bytes") is None
            or path.stat().st_size == asset["size_bytes"]
        )
        and sha256(path) == asset["sha256"]
    )


def fetch(asset: dict[str, Any], partial: Path) -> None:
    """Resume a download without exposing authentication in argv or logs."""
    if asset.get("gdrive_id"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "gdown",
                "--continue",
                asset["gdrive_id"],
                "-O",
                str(partial),
            ],
            check=True,
        )
        return
    command = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "3",
        "--connect-timeout",
        "20",
        "--speed-time",
        "120",
        "--speed-limit",
        "1024",
        "--continue-at",
        "-",
        "--output",
        str(partial),
        asset["url"],
    ]
    token = os.environ.get("HF_TOKEN", "")
    if token and urlparse(asset["url"]).hostname == "huggingface.co":
        if not re.fullmatch("[A-Za-z0-9_-]+", token):
            raise ValueError("HF_TOKEN contains invalid characters")
        with tempfile.NamedTemporaryFile(mode="w+", prefix="asset-auth-") as header:
            header.write(f"Authorization: Bearer {token}\n")
            header.flush()
            subprocess.run(command + ["--header", "@" + header.name], check=True)
    else:
        subprocess.run(command, check=True)


def ensure_asset(asset: dict[str, Any], should_check: bool) -> bool:
    """Verify an asset or download atomically under a per-file process lock."""
    target = asset["path"]
    if should_check or asset["manual"]:
        valid = is_verified(target, asset)
        if not valid:
            logger.error(
                "Missing or invalid {}: {}. {}",
                asset["name"],
                target,
                asset.get("instructions", "Run the downloader to obtain this asset."),
            )
        return valid
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_name(target.name + ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if is_verified(target, asset):
            logger.info("Verified {}", asset["name"])
            return True
        partial = target.with_name(target.name + ".part")
        if not is_verified(partial, asset):
            logger.info("Downloading {}", asset["name"])
            fetch(asset, partial)
        if not is_verified(partial, asset):
            partial.unlink(missing_ok=True)
            raise ValueError(
                f"Download checksum mismatch: {asset['name']}; original target preserved"
            )
        os.replace(partial, target)
        return True


def main() -> int:
    """Select pipeline assets and report missing manual resources distinctly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", nargs="?", type=Path, default=ROOT / "assets/assets.yaml"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pipeline", action="append", default=[])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    assets = load_assets(args.manifest, args.root, args.pipeline)
    if args.list:
        logger.info(
            "\n{}",
            json.dumps(
                [{k: v for k, v in item.items() if k != "path"} for item in assets],
                indent=2,
            ),
        )
        return 0
    is_complete = True
    for asset in assets:
        valid = ensure_asset(asset, args.check)
        if asset.get("required", True) and not valid:
            is_complete = False
    return 0 if is_complete else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        logger.error("{}", error)
        sys.exit(1)
