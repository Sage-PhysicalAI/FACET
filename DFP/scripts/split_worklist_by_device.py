"""Split a discovered collection by exact device path components.

Run after installing dfp. Each output remains a standard collection worklist;
filtering uses the per-device dataset YAML and the same grouped statistics JSON.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from dfp.collection.worklist import load_worklist, write_worklist
from dfp.statistics.grouping import select_group, validate_grouping


def split_worklist(source: Path, devices: list[str], output_dir: Path) -> list[Path]:
    grouping = {"mode": "path_component", "devices": devices}
    validate_grouping(grouping)
    worklist = load_worklist(source)
    buckets = {device: [] for device in devices}
    for entry in worklist["datasets"]:
        buckets[select_group(entry["root_uri"], grouping)].append(entry)
    if any(not entries for entries in buckets.values()):
        raise ValueError("configured device has no input roots")
    targets = [output_dir / f"{device}.json" for device in devices]
    if any(path.exists() for path in targets):
        raise FileExistsError(
            "device worklist already exists; use a new output directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for device, target in zip(devices, targets):
        payload = deepcopy(worklist)
        payload["datasets"] = [
            dict(entry, index=i) for i, entry in enumerate(buckets[device])
        ]
        payload["discovery"]["discovered_v3"] = len(payload["datasets"])
        # Skip counters describe the original discovery, not a new scan.
        write_worklist(target, payload)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in split_worklist(args.worklist, args.devices, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
