from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from .runner.progress import DEFAULT_INTERVAL, MODES

# The success line `run` writes to stdout. Scripts that drive the CLI recover the
# written directory from this line, so producer and consumer share the prefix
# instead of each spelling the literal.
RUN_COMPLETE_PREFIX = "run complete: "


def parse_episode_list(raw: str | None) -> list[int] | None:
    """Parse --episodes into an explicit episode list, or None for auto-selection.

    An empty parse of a non-empty string (e.g. "," or a run of blanks) must
    not be treated the same as "no --episodes given": run_fk_diagnostic takes
    the explicit-selection branch whenever episodes is not None, so a typo
    that parses down to [] would make explicit_selection select nothing,
    write an empty manifest, and exit 0 -- the exact outcome that function's
    own docstring calls unacceptable for an out-of-range episode index.
    """
    if not raw:
        return None
    values = []
    for part in raw.split(","):
        if not part.strip():
            continue
        try:
            values.append(int(part))
        except ValueError:
            raise ValueError(
                f"--episodes {raw!r} has a non-integer value {part!r}"
            ) from None
    if not values:
        raise ValueError(f"--episodes {raw!r} did not parse to any episode index")
    return values


def _add_progress_arguments(parser, *, default_mode: str) -> None:
    parser.add_argument(
        "--progress",
        choices=MODES,
        default=default_mode,
        help=f"progress display mode (default: {default_mode})",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help=f"log-mode heartbeat interval in seconds (default: {DEFAULT_INTERVAL:g})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dfp", description="LeRobot V3 data filtering pipeline"
    )
    parser.add_argument(
        "--debug", action="store_true", help="print (redacted) traceback on errors"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    quantiles = sub.add_parser(
        "compute-quantiles", help="compute dataset-wide q1/q99 for selected columns"
    )
    quantiles.add_argument("--config", required=True)

    similarity = sub.add_parser(
        "compute-similarity",
        help="save 256D episode features and global deduplication decisions",
    )
    similarity.add_argument("--config", required=True)

    files = sub.add_parser(
        "run-files", help="dynamic file queue with resumable checkpoints"
    )
    files.add_argument("--config", required=True)
    files.add_argument("--work", type=Path, required=True)
    files.add_argument("--output", type=Path, required=True)
    files.add_argument(
        "--devices", default="cpu", help="physical GPU IDs, e.g. 0,1,2; or cpu"
    )
    files.add_argument("--force", action="store_true")
    files.add_argument("overrides", nargs="*")

    run = sub.add_parser("run", help="run filter pipeline over one dataset")
    run.add_argument("--config", required=True)
    destination = run.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--output", type=Path, help="final result root; requires num_shards == 1"
    )
    destination.add_argument(
        "--work", type=Path, help="work root for sharded runs; needs --shard-index"
    )
    run.add_argument("--shard-index", type=int, default=None)
    run.add_argument("--force", action="store_true")
    run.add_argument("--executor", choices=["serial", "pool"], default=None)
    run.add_argument("--workers", type=int, default=None)
    _add_progress_arguments(run, default_mode="auto")
    run.add_argument("overrides", nargs="*")

    agg = sub.add_parser("aggregate", help="merge shard outputs into final results")
    agg.add_argument("--work", type=Path, required=True)
    agg.add_argument("--output", type=Path, required=True)
    agg.add_argument("--force", action="store_true")
    agg.add_argument("--allow-incomplete", action="store_true")

    diag = sub.add_parser(
        "diagnose-fk", help="render FK diagnostic videos for a finished result"
    )
    diag.add_argument("--result", type=Path, required=True)
    diag.add_argument("--camera", required=True)
    diag.add_argument("--output", type=Path, required=True)
    diag.add_argument("--stage", default="fk_consistency")
    # The manifest records the producing host's paths, so a result rendered
    # elsewhere (a k8s run diagnosed on a workstation) needs both locators
    # repointed at whatever the local machine actually has.
    diag.add_argument(
        "--root-uri",
        default=None,
        help="dataset root URI, overriding the one recorded in the result",
    )
    diag.add_argument(
        "--model-path",
        default=None,
        help="FK model path, overriding the one recorded in the result",
    )
    diag.add_argument(
        "--episodes",
        default=None,
        help="comma-separated episode indices; overrides automatic selection",
    )
    diag.add_argument("--top-k", type=int, default=3)
    diag.add_argument("--axis-length", type=float, default=0.05)
    diag.add_argument("--crf", type=int, default=20)

    ins = sub.add_parser("inspect", help="print resolved config and signal layout")
    ins.add_argument("--config", required=True)
    ins.add_argument("--episode", type=int, default=None)
    ins.add_argument("overrides", nargs="*")

    collection = sub.add_parser(
        "collection", help="discover or process dataset collections"
    )
    collection_sub = collection.add_subparsers(dest="collection_command", required=True)

    discover = collection_sub.add_parser(
        "discover",
        help="discover nested LeRobot v3 datasets and write a worklist",
    )
    discover.add_argument("--root-uri", required=True)
    discover.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="WORKLIST",
        help="path for the discovered collection worklist",
    )
    discover.add_argument("--force", action="store_true")

    process = collection_sub.add_parser(
        "process",
        help="process selected datasets straight into their final outputs",
    )
    process.add_argument("--worklist", type=Path, required=True)
    process.add_argument("--config", type=Path, required=True)
    process.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_ROOT",
        help="absolute root for per-dataset final outputs",
    )
    selection = process.add_mutually_exclusive_group()
    selection.add_argument("--index", type=int, default=None)
    selection.add_argument("--start-index", type=int, default=None)
    process.add_argument(
        "--dataset-workers",
        type=int,
        default=1,
        help="maximum datasets processed concurrently (default: 1)",
    )
    process.add_argument("--workers", type=int, default=8)
    process.add_argument("--force", action="store_true")
    _add_progress_arguments(process, default_mode="log")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .config import load_run_config, resolve_config
    from .security import redact_error

    try:
        if args.command == "compute-quantiles":
            from .statistics.runner import compute_quantiles

            print(f"quantiles complete: {compute_quantiles(args.config)}")
        elif args.command == "compute-similarity":
            from .statistics.similarity_runner import compute_similarity

            print(f"similarity complete: {compute_similarity(args.config)}")
        elif args.command == "run-files":
            from .config.resolver import resolve_config
            from .runner.files import run_files

            cfg = resolve_config(args.config, args.overrides)
            written = run_files(
                cfg,
                work_root=args.work,
                output_root=args.output,
                devices=[d.strip() for d in args.devices.split(",")],
                force=args.force,
            )
            print(f"{RUN_COMPLETE_PREFIX}{written}")
        elif args.command == "run":
            # --output mode is single-shard by definition and pins the index to
            # 0, so the raw flag must not reach config validation: on a sharded
            # config it would report a missing --shard-index, sending the
            # operator to add a flag that this mode ignores, when the actual
            # problem is that --output requires num_shards == 1. run_shard
            # states that, and only sees it once validation has passed.
            shard_index = 0 if args.output is not None else args.shard_index
            cfg = load_run_config(
                args.config,
                dotlist=args.overrides,
                shard_index=shard_index,
                executor_kind=args.executor,
                workers=args.workers,
            )
            from .runner.pipeline import run_shard

            written = run_shard(
                cfg,
                output_root=args.output,
                work_root=args.work,
                shard_index=shard_index,
                force=args.force,
                progress_mode=args.progress,
                progress_interval=args.progress_interval,
            )
            print(f"{RUN_COMPLETE_PREFIX}{written}")
        elif args.command == "aggregate":
            from .runner.aggregate import run_aggregate

            written = run_aggregate(
                args.work,
                args.output,
                force=args.force,
                allow_incomplete=args.allow_incomplete,
            )
            print(f"aggregate complete: {written}")
        elif args.command == "diagnose-fk":
            from .diagnostics.fk_video import run_fk_diagnostic

            selected = parse_episode_list(args.episodes)
            out_dir = run_fk_diagnostic(
                args.result,
                camera_path=args.camera,
                output_dir=args.output,
                stage=args.stage,
                episodes=selected,
                top_k=args.top_k,
                axis_length=args.axis_length,
                crf=args.crf,
                root_uri=args.root_uri,
                model_path=args.model_path,
            )
            print(f"diagnostics written: {out_dir}")
        elif args.command == "collection":
            if args.collection_command == "discover":
                from .collection.discovery import (
                    discover_to_worklist,
                    format_discovery_summary,
                )

                payload = discover_to_worklist(
                    args.root_uri, args.output, force=args.force
                )
                print(format_discovery_summary(payload["discovery"]), flush=True)
            else:
                from .collection.processor import process_worklist

                return process_worklist(
                    worklist=args.worklist,
                    config=args.config,
                    output=args.output,
                    index=args.index,
                    start_index=args.start_index,
                    dataset_workers=args.dataset_workers,
                    workers=args.workers,
                    progress=args.progress,
                    progress_interval=args.progress_interval,
                    force=args.force,
                )
        else:
            cfg = resolve_config(args.config, dotlist=args.overrides)
            _inspect(cfg, args.episode)
        return 0
    except Exception as err:
        # Tracebacks are opt-in, and all diagnostic text is redacted.
        if getattr(args, "debug", False):
            print(redact_error(traceback.format_exc()), file=sys.stderr)
        print(f"error: {redact_error(str(err))}", file=sys.stderr)
        return 1


def _inspect(cfg, episode_index: int | None) -> None:
    from .config import validate_runtime_config
    from .utils.serialization import canonical_json
    from .lerobot.meta import flatten_feature_names, load_meta
    from .lerobot.signals import derive_layout
    from .storage import open_storage

    storage = open_storage(cfg.dataset["root_uri"])
    meta = load_meta(storage, cfg.dataset.get("duplicate_episode_policy", "error"))
    layouts = {
        n: derive_layout(s, flatten_feature_names(meta.features[s.source_key]))
        for n, s in cfg.dataset["signals"].items()
    }
    validate_runtime_config(cfg, meta, layouts)
    print(
        f"dataset: {cfg.dataset['name']}  episodes: {len(meta.episodes)}  fps: {meta.fps}"
    )
    for name, spec in cfg.dataset["signals"].items():
        layout = layouts[name]
        print(f"signal {name} ({spec.source_key}) final layout:")
        for d, (dim_name, role) in enumerate(
            zip(layout.final_names, layout.final_roles)
        ):
            print(f"  [{d:3d}] {dim_name}  role={role}")
        for g in layout.groups:
            print(
                f"  group pre[{g['pre_start']}:{g['pre_start'] + g['pre_width']}] "
                f"-> final[{g['final_start']}:{g['final_start'] + 3}] "
                f"{g['representation']}/{g['unit']}"
                + (f"/{g['quat_order']}" if g["representation"] == "quaternion" else "")
                + f" output={g['output_name']}"
            )
    for group in cfg.groups:
        print(f"group {group.name}:")
        for stage_name, stage in group.stages.items():
            print(f"  stage {stage_name} ({stage.type}):")
            # Filter-specific schemas remain opaque to the CLI.
            print(f"    config={canonical_json(stage.config)}")
    if episode_index is not None:
        from .lerobot.reader import EpisodeReadError, read_file_episodes

        row = next(r for r in meta.episodes if r.episode_index == episode_index)
        ep = read_file_episodes(storage, meta, cfg.dataset["signals"], layouts, [row])[
            episode_index
        ]
        if isinstance(ep, EpisodeReadError):
            print(f"episode {episode_index}: read failed: {ep}")
            return
        for sig, arr in ep.signals.items():
            print(
                f"episode {episode_index} signal {sig}: shape={arr.shape} "
                f"valid_dims={ep.valid_dims[sig].tolist()}"
            )


if __name__ == "__main__":
    sys.exit(main())
