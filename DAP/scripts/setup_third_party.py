"""Initialize pinned submodules and apply reviewed patches.

Example: python scripts/setup_third_party.py [--check]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from dap.runtime.source_dependencies import prepare_repository

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Initialize the recorded commits before applying source compatibility patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Read-only commit and patch check"
    )
    args = parser.parse_args()
    entries = json.loads((ROOT / "third_party/manifest.json").read_text())[
        "repositories"
    ]
    if not args.check:
        subprocess.run(
            ["git", "-C", str(ROOT), "submodule", "update", "--init", "--recursive"],
            check=True,
        )
    for entry in entries:
        prepare_repository(ROOT, entry, args.check)


if __name__ == "__main__":
    main()
