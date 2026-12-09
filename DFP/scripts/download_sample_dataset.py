"""Download a small official LeRobot V3 dataset for smoke tests.

The destination defaults to ``$DFP_DATA_ROOT`` (falling back to
``datasets/`` in the current directory, which is ignored by git) and can be
overridden with ``--dest``. The example configuration
``configs/datasets/svla_so101_pickplace.yaml`` reads the dataset from that
default location.
Install the download extras first with ``pip install -e ".[download]"``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dfp.lerobot.meta import is_v3_codebase_version

# Try SO-101 datasets first. Each candidate must expose meta/info.json and
# declare a v3 codebase version before it is downloaded.
CANDIDATES = [
    "lerobot/svla_so101_pickplace",
    "lerobot/record-test-so101",
    "lerobot/pusht",  # Small official v3 fallback dataset.
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dest", default=os.environ.get("DFP_DATA_ROOT", "datasets")
    )
    parser.add_argument("--repo-id", default=None, help="override the candidate list")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    repos = [args.repo_id] if args.repo_id else CANDIDATES
    dest_root = Path(args.dest)
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        # Fail before any download when the destination cannot be written.
        print(f"cannot create destination {dest_root}: {err}", file=sys.stderr)
        return 1
    for repo in repos:
        try:
            files = list_repo_files(repo, repo_type="dataset")
            if "meta/info.json" not in files:
                print(f"{repo}: no meta/info.json (not v3 layout), skip")
                continue
            info_path = hf_hub_download(repo, "meta/info.json", repo_type="dataset")
            info = json.loads(Path(info_path).read_text())
            if not is_v3_codebase_version(info.get("codebase_version")):
                print(f"{repo}: codebase_version={info.get('codebase_version')}, skip")
                continue
            dest = dest_root / repo.split("/")[-1]
            print(f"downloading {repo} -> {dest}")
            snapshot_download(
                repo,
                repo_type="dataset",
                local_dir=dest,
                allow_patterns=["meta/*", "data/*"],
            )  # Videos are not needed for filtering smoke tests.
            # Record the selected fallback so smoke tests can locate it.
            manifest = {"repo_id": repo, "path": str(dest)}
            (dest_root / "dfp_sample_manifest.json").write_text(
                json.dumps(manifest, indent=4) + "\n"
            )
            print(json.dumps(manifest))
            return 0
        except Exception as err:
            # Per-candidate errors go to stderr so a network or permission problem
            # is not hidden behind the generic summary line.
            print(f"{repo}: {err}", file=sys.stderr)
    print("no v3 candidate dataset available", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
