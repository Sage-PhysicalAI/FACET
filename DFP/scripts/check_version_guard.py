"""Require output-schema bumps for serialization-affecting changes."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

OUTPUT_SCHEMA_PATH = "dfp/io/results.py"
SCHEMA_AFFECTING_PATHS = frozenset(
    {
        OUTPUT_SCHEMA_PATH,
        "dfp/io/__init__.py",
        "dfp/utils/serialization.py",
    }
)
GOLDEN_PREFIX = "tests/golden/expected/"


def check_guard(
    changed_paths: list[str],
    old_version: int,
    new_version: int,
) -> list[str]:
    bumped = new_version > old_version
    violations: list[str] = []
    for path in changed_paths:
        if path in SCHEMA_AFFECTING_PATHS and not bumped:
            violations.append(f"{path}: changed but output_schema_version not bumped")
        elif path.startswith(GOLDEN_PREFIX) and not bumped:
            violations.append(
                f"{path}: golden fixture changed but output_schema_version not bumped"
            )
    return violations


def _version_at(ref: str | None) -> int:
    if ref is None:
        try:
            text = open(OUTPUT_SCHEMA_PATH, encoding="utf-8").read()
        except FileNotFoundError:
            text = ""
    else:
        result = subprocess.run(
            ["git", "show", f"{ref}:{OUTPUT_SCHEMA_PATH}"],
            capture_output=True,
            text=True,
        )
        text = result.stdout if result.returncode == 0 else ""
    match = re.search(r"OUTPUT_SCHEMA_VERSION\s*=\s*(\d+)", text)
    return int(match.group(1)) if match else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="git ref to diff against")
    args = parser.parse_args()
    changed = subprocess.run(
        ["git", "diff", "--name-only", args.base],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    violations = check_guard(
        [path.strip() for path in changed if path.strip()],
        _version_at(args.base),
        _version_at(None),
    )
    for violation in violations:
        print(f"VERSION GUARD: {violation}", file=sys.stderr)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
