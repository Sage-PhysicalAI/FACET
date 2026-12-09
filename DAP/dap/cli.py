"""Plan, execute and inspect annotation jobs from one CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dap.config import resolve_run
from dap.contracts import ObjectRef, canonical_json, fingerprint, relative_key
from dap.execution.plan import build_plan, output_store
from dap.execution.serialization import compact_plan, expand_plan
from dap.registry import NODES


def export_snapshot(config: dict[str, Any], node: str, dataset: str, revision: str, destination: Path) -> int:
    """Export a fixed revision to a new local directory for inspection."""
    store = output_store(config)
    prefix = f"_catalog/{relative_key(node)}/{relative_key(dataset)}"
    if revision == "current":
        pointer = store.read_json(f"{prefix}/CURRENT")
        manifest = store.read_json(pointer["manifest"])
        if fingerprint(manifest) != pointer["sha256"]:
            raise ValueError("Manifest hash mismatch")
    else:
        manifest = store.read_json(f"{prefix}/revisions/{relative_key(revision)}/manifest.json")
    destination.mkdir(parents=True, exist_ok=False)
    for logical, artifact in manifest["files"].items():
        reference = ObjectRef(**{key: artifact.get(key) for key in ("key", "etag", "size", "version_id")})
        store.download(reference, destination / relative_key(logical))
    (destination / "_revision.json").write_bytes(canonical_json({"revision": manifest["revision"], "signature": manifest["signature"]}))
    return len(manifest["files"])


def build_parser() -> argparse.ArgumentParser:
    """Describe public commands without performing storage or runtime operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List registered annotation nodes")
    plan_parser = sub.add_parser("plan", help="Pin source inputs and write a new execution plan")
    plan_parser.add_argument("config", type=Path)
    plan_parser.add_argument("--output", type=Path, required=True)
    for command, help_text in (
        ("run", "Execute a frozen plan and publish completed results"),
        ("publish", "Resume cached publication without starting Ray or models"),
        ("progress", "Report inference and delivery progress"),
    ):
        command_parser = sub.add_parser(command, help=help_text)
        command_parser.add_argument("--plan", type=Path, required=True)
        if command == "progress":
            command_parser.add_argument("--episodes-output", type=Path, help="Write the selected episode completion list as JSONL")
    export_parser = sub.add_parser("export", help="Export a published revision to a new local directory")
    export_parser.add_argument("config", type=Path)
    export_parser.add_argument("--node", required=True)
    export_parser.add_argument("--dataset", required=True)
    export_parser.add_argument("--revision", default="current")
    export_parser.add_argument("--destination", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run an explicit CLI operation and emit its JSON result.

    Args:
        argv: Command arguments, or None to read the process command line.

    Returns:
        One for failed or partial execution/publication; otherwise zero.
    """
    args = build_parser().parse_args(argv)
    if args.command == "list":
        result: Any = [{"name": item.name, "work_kind": item.work_kind, "schema_version": item.schema_version} for item in NODES.values()]
    elif args.command == "plan":
        plan = compact_plan(build_plan(resolve_run(args.config)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(canonical_json(plan))
        result = {"plan_id": plan["plan_id"], "tasks": len(plan["tasks"]), "path": str(args.output)}
    elif args.command in {"run", "progress", "publish"}:
        plan = expand_plan(json.loads(args.plan.read_bytes()))
        if args.command == "progress":
            from dap.execution.progress import plan_progress

            result = plan_progress(plan, episode_output=args.episodes_output)
        else:
            from dap.execution.runner import run_plan

            result = run_plan(plan, publication_only=True) if args.command == 'publish' else run_plan(plan)
    else:
        result = {"files": export_snapshot(resolve_run(args.config), args.node, args.dataset, args.revision, args.destination)}
    sys.stdout.write(canonical_json(result).decode() + "\n")
    return 1 if args.command in {'run', 'publish'} and (result.get("failed", 0) or result.get("status") == "partial") else 0


if __name__ == "__main__":
    raise SystemExit(main())
