"""Stage evaluation, result merging, and shard execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..filters.base import (
    BaseFilter,
    StageResult,
    StageStatus,
    resolve_not_applicable,
    validate_stage_result,
)
from ..filters.events import unavailable_event
from ..media.review import attach_review_media, episode_video_segments
from ..filters.registry import FILTERS, register_builtins
from ..lerobot.reader import EpisodeReadError, make_slice, read_file_episodes
from ..utils.segments import intersect_many, normalize_segments
from .progress import DEFAULT_INTERVAL, EpisodeProgress, make_progress


@dataclass
class EpisodeOutcome:
    episode_index: int
    status: str
    keep_segments: list[list[int]]
    stages: dict
    preprocess: dict
    groups: list[dict] = field(default_factory=list)
    error: str | None = None
    errors: list[dict] = field(default_factory=list)
    source: dict = field(default_factory=dict)
    video_segments: list[dict] = field(default_factory=list)
    video_error: str | None = None
    events: list[dict] = field(default_factory=list)


@dataclass
class RuntimeGroup:
    name: str
    stages: dict[str, BaseFilter]


def build_groups(group_cfgs) -> list[RuntimeGroup]:
    register_builtins()
    groups: list[RuntimeGroup] = []
    for group_cfg in group_cfgs:
        stages: dict[str, BaseFilter] = {}
        for name in sorted(group_cfg.stages):
            cfg = group_cfg.stages[name]
            definition = FILTERS.get(cfg.type)
            stages[name] = definition.filter_class(name, cfg.config)
        groups.append(RuntimeGroup(group_cfg.name, stages))
    return groups


def _build_skipped_audit(
    groups: Sequence[RuntimeGroup], reason: str
) -> tuple[dict[str, dict], list[dict]]:
    """Return skipped stage and group records in declaration order."""
    if reason not in ("upstream_failed", "upstream_filtered"):
        raise ValueError(f"invalid skip reason {reason!r}")
    stages: dict[str, dict] = {}
    group_rows: list[dict] = []
    for group in groups:
        for stage_name in sorted(group.stages):
            stages[stage_name] = {"status": "skipped", "reason": reason}
        group_rows.append(
            {
                "group": group.name,
                "status": "skipped",
                "reason": reason,
                "segments_after": None,
            }
        )
    return stages, group_rows


def _map_segments(
    segments: list[list[int]], offset: int, episode_length: int
) -> list[list[int]]:
    return normalize_segments(
        [[start + offset, end + offset] for start, end in segments],
        episode_length,
    )


def _map_events(events: list[dict], offset: int) -> list[dict]:
    mapped: list[dict] = []
    for event in events:
        row = dict(event)
        row["frame_index"] = event["frame_index"] + offset
        mapped.append(row)
    return mapped


def _slice_metrics(filt: BaseFilter, metrics: dict) -> dict:
    preprocessing = metrics.get("preprocessing")
    if preprocessing is not None and "interpolation" in preprocessing:
        return metrics
    copied = dict(metrics)
    copied["preprocessing"] = {
        "interpolation": filt.INTERPOLATION,
        **(preprocessing or {}),
    }
    return copied


def _abort_episode(
    episode,
    groups: Sequence[RuntimeGroup],
    group_index: int,
    stage_rows: dict[str, dict],
    group_rows: list[dict],
    events: list[dict],
    *,
    status: str,
    reason: str,
    segments_after: list[list[int]] | None,
    error: str | None = None,
    errors: list[dict] | None = None,
) -> EpisodeOutcome:
    group_rows.append(
        {
            "group": groups[group_index].name,
            "status": status,
            "segments_after": segments_after,
        }
    )
    skipped_stages, skipped_groups = _build_skipped_audit(
        groups[group_index + 1 :], reason
    )
    stage_rows.update(skipped_stages)
    group_rows.extend(skipped_groups)
    return EpisodeOutcome(
        episode_index=episode.index,
        status=status,
        keep_segments=[],
        stages=stage_rows,
        preprocess=episode.preprocess_metrics,
        error=error,
        errors=errors or [],
        events=events,
        groups=group_rows,
    )


def _failure_result(filt: BaseFilter, error: Exception) -> StageResult:
    return StageResult(
        StageStatus.FAILED,
        [] if filt.unit == "frame" else None,
        {},
        error=f"{type(error).__name__}: {error}",
    )


def evaluate_episode(
    episode,
    groups: Sequence[RuntimeGroup],
    specs,
    layouts,
    min_slice_frames: int,
) -> EpisodeOutcome:
    episode_length = episode.length
    current_segments = [[0, episode_length]]
    stage_rows: dict[str, dict] = {}
    group_rows: list[dict] = []
    all_errors: list[dict] = []
    events: list[dict] = []

    for group_index, group in enumerate(groups):
        slices = [
            (
                start,
                end,
                (
                    None
                    if end - start < min_slice_frames
                    else make_slice(episode, start, end, specs, layouts)
                ),
            )
            for start, end in current_segments
        ]
        frame_stage_segments: list[list[list[int]]] = []
        group_failed = False
        group_episode_filtered = False

        for stage_name in sorted(group.stages):
            filt = group.stages[stage_name]
            slice_rows: list[dict] = []
            mapped_keep: list[list[int]] = []
            stage_failed = False
            stage_episode_filtered = False
            stage_error_messages: list[str] = []

            for start, end, sliced_episode in slices:
                slice_length = end - start
                if sliced_episode is None:
                    slice_rows.append(
                        {
                            "segment": [start, end],
                            "status": "skipped_short_slice",
                            "effective_status": "pass",
                        }
                    )
                    if filt.unit == "frame":
                        mapped_keep.append([start, end])
                    continue

                try:
                    raw = filt.evaluate(sliced_episode)
                    if raw.status is StageStatus.NOT_APPLICABLE and not raw.events:
                        raw.events.append(
                            unavailable_event(sliced_episode, stage_name, raw)
                        )
                    validate_stage_result(
                        raw,
                        filt.unit,
                        slice_length,
                        episode_index=episode.index,
                        stage_name=stage_name,
                    )
                    effective = resolve_not_applicable(
                        raw,
                        filt.config.get("not_applicable_policy", "keep"),
                    )
                    for event in raw.events:
                        event.setdefault(
                            "error_reason", f"{stage_name}: {event['event_type']}"
                        )
                        event.setdefault("video_key", None)
                        event.setdefault("video_uri", None)
                        event.setdefault("video_time_range", None)
                    mapped_events = _map_events(raw.events, start)
                except Exception as error:
                    raw = _failure_result(filt, error)
                    effective = raw
                    mapped_events = []

                metrics = _slice_metrics(filt, effective.metrics)
                slice_row = {
                    "segment": [start, end],
                    "status": raw.status.value,
                    "effective_status": effective.status.value,
                    "metrics": metrics,
                }
                if effective.error:
                    message = str(effective.error)
                    slice_row["error"] = message
                    stage_error_messages.append(message)
                    all_errors.append(
                        {
                            "group": group.name,
                            "stage": stage_name,
                            "segment": [start, end],
                            "error": message,
                        }
                    )
                slice_rows.append(slice_row)
                events.extend(mapped_events)

                if effective.status is StageStatus.FAILED:
                    stage_failed = True
                elif filt.unit == "episode":
                    if effective.status is StageStatus.FILTER:
                        stage_episode_filtered = True
                elif effective.status is StageStatus.PASS:
                    mapped_keep.extend(
                        _map_segments(
                            effective.keep_segments or [],
                            start,
                            episode_length,
                        )
                    )

            if stage_failed:
                stage_status = "failed"
                group_failed = True
            elif filt.unit == "episode" and stage_episode_filtered:
                stage_status = "filter"
                group_episode_filtered = True
            elif filt.unit == "frame":
                normalized = normalize_segments(mapped_keep, episode_length)
                stage_status = "pass" if normalized else "filter"
                frame_stage_segments.append(normalized)
            else:
                stage_status = "pass"

            stage_row: dict = {"status": stage_status, "slices": slice_rows}
            if stage_error_messages:
                stage_row["error"] = "; ".join(stage_error_messages)
            stage_rows[stage_name] = stage_row

        if group_failed:
            error_text = "; ".join(
                f"{item['group']}/{item['stage']} {item['segment']}: {item['error']}"
                for item in all_errors
            )
            return _abort_episode(
                episode,
                groups,
                group_index,
                stage_rows,
                group_rows,
                events,
                status="failed",
                reason="upstream_failed",
                segments_after=None,
                error=error_text or "stage failed",
                errors=all_errors,
            )

        next_segments = (
            []
            if group_episode_filtered
            else intersect_many(
                [current_segments, *frame_stage_segments], episode_length
            )
        )
        if not next_segments:
            return _abort_episode(
                episode,
                groups,
                group_index,
                stage_rows,
                group_rows,
                events,
                status="filtered",
                reason="upstream_filtered",
                segments_after=[],
            )

        current_segments = next_segments
        group_rows.append(
            {
                "group": group.name,
                "status": "completed",
                "segments_after": current_segments,
            }
        )

    return EpisodeOutcome(
        episode_index=episode.index,
        status="kept",
        keep_segments=current_segments,
        stages=stage_rows,
        preprocess=episode.preprocess_metrics,
        events=events,
        groups=group_rows,
    )


def _failed_episode_outcome(
    ep_index: int, groups: Sequence[RuntimeGroup], scope: str, message: str
) -> EpisodeOutcome:
    skipped_stages, skipped_groups = _build_skipped_audit(groups, "upstream_failed")
    return EpisodeOutcome(
        episode_index=ep_index,
        status="failed",
        keep_segments=[],
        stages=skipped_stages,
        preprocess={},
        groups=skipped_groups,
        error=message,
        errors=[{"scope": scope, "error": message}],
    )


def process_work_item(
    item,
    storage,
    meta,
    specs,
    layouts,
    groups: Sequence[RuntimeGroup],
    min_slice_frames: int,
    progress_reporter=None,
) -> list[EpisodeOutcome]:
    needs_media = any(f.REQUIRES_MEDIA for g in groups for f in g.stages.values())
    needs_review = any(
        getattr(f, "review_video_key", None) for g in groups for f in g.stages.values()
    )
    reader_options = {"with_context": True} if needs_media or needs_review else {}
    if needs_review and not needs_media:
        # Supplemental video metadata must not invalidate numerical filtering.
        reader_options["strict_context"] = False
    episodes = read_file_episodes(
        storage, meta, specs, layouts, item.episode_rows, **reader_options
    )
    rows_by_index = {row.episode_index: row for row in item.episode_rows}

    def attach_source(outcome: EpisodeOutcome) -> EpisodeOutcome:
        row = rows_by_index[outcome.episode_index]
        outcome.source = {
            "data_path": item.relpath,
            "frame_count": row.length,
            "dataset_from_index": row.dataset_from_index,
            "dataset_to_index": row.dataset_to_index,
        }
        return outcome

    outcomes = []

    def record(outcome: EpisodeOutcome) -> None:
        attached = attach_source(outcome)
        outcomes.append(attached)
        if progress_reporter is not None:
            progress_reporter(EpisodeProgress(attached.status))

    for ep_index in sorted(episodes):
        result = episodes[ep_index]
        if isinstance(result, EpisodeReadError):
            message = str(result)
            record(_failed_episode_outcome(ep_index, groups, "reader", message))
            continue
        try:
            outcome = evaluate_episode(result, groups, specs, layouts, min_slice_frames)
            filters = {
                name: filt for group in groups for name, filt in group.stages.items()
            }
            reviewer = next((f for f in filters.values() if getattr(f, "review_video_key", None)), None)
            outcome.video_segments, outcome.video_error = episode_video_segments(
                result, getattr(reviewer, "review_media", None),
                getattr(reviewer, "review_video_key", None),
            )
            by_stage = {}
            for event in outcome.events:
                by_stage.setdefault(event["stage"], []).append(event)
            for name, events in by_stage.items():
                filt = filters[name]
                attach_review_media(
                    events,
                    result,
                    getattr(filt, "review_media", None),
                    getattr(filt, "review_video_key", None),
                )
            record(outcome)
        except Exception as err:
            # An unexpected episode failure must not affect adjacent episodes.
            message = f"{type(err).__name__}: {err}"
            record(_failed_episode_outcome(ep_index, groups, "episode", message))
    return outcomes


class _WorkFn:
    """Pickle-safe callable that initializes runtime resources per worker.

    Only data context crosses the process boundary. Each worker opens storage
    and builds groups once, while each task transfers only a lightweight work
    item instead of repeating the full metadata snapshot.
    """

    def __init__(
        self,
        root_uri,
        meta,
        specs,
        layouts,
        group_cfgs,
        min_slice_frames,
        review_video_key=None,
        media_snapshot=None,
    ):
        self.review_video_key = review_video_key
        self.media_snapshot = media_snapshot
        self.root_uri = root_uri
        self.meta = meta
        self.specs = specs
        self.layouts = layouts
        self.group_cfgs = group_cfgs
        self.min_slice_frames = min_slice_frames
        self._storage = None
        self._groups = None
        self._progress_sink = None

    def __getstate__(self):
        state = dict(self.__dict__)
        # Runtime handles must never cross a process boundary if a callable is
        # validated/reused after serial execution.
        state["_storage"] = None
        state["_groups"] = None
        state["_progress_sink"] = None
        return state

    def set_progress_sink(self, sink) -> None:
        self._progress_sink = sink

    def initialize(self) -> None:
        if self._storage is None:
            from ..storage import open_storage

            self._storage = open_storage(self.root_uri)
        if self._groups is None:
            self._groups = build_groups(self.group_cfgs)
            from ..media.source import MediaSource

            media = MediaSource(
                self._storage,
                self.meta,
                self.root_uri,
                video_snapshot=getattr(self, "media_snapshot", None),
            )
            filters = [f for g in self._groups for f in g.stages.values()]
            configured_keys = {
                key for f in filters for key in f.config.get("video_keys", [])
            }
            dataset_keys = {
                key
                for key, feature in self.meta.info.get("features", {}).items()
                if feature.get("dtype") == "video"
            }
            default_key = self.review_video_key
            if default_key is None:
                if len(configured_keys) == 1:
                    default_key = next(iter(configured_keys))
                elif len(dataset_keys) == 1:
                    default_key = next(iter(dataset_keys))
            for filt in filters:
                filt.review_media = media
                filt.review_video_key = default_key
                if filt.REQUIRES_MEDIA:
                    filt.media = media

    def __call__(self, item):
        self.initialize()
        return process_work_item(
            item,
            self._storage,
            self.meta,
            self.specs,
            self.layouts,
            self._groups,
            self.min_slice_frames,
            progress_reporter=self._progress_sink,
        )


def run_shard(
    cfg,
    *,
    output_root: Path | None = None,
    work_root: Path | None = None,
    shard_index: int | None = None,
    force: bool = False,
    progress_mode: str = "off",
    progress_interval: float = DEFAULT_INTERVAL,
    progress_context: Mapping[str, int] | None = None,
) -> Path:
    from ..config import validate_runtime_config
    from ..io import results as io_results
    from ..lerobot.meta import flatten_feature_names, load_meta
    from ..lerobot.signal_config import validate_signal_features
    from ..lerobot.signals import derive_layout
    from ..storage import open_storage
    from . import layout as layout_mod
    from .executor import make_executor
    from .partition import partition_items
    from .work import build_work_items
    import fcntl

    if (output_root is None) == (work_root is None):
        raise ValueError("exactly one of output_root or work_root is required")

    num_shards = int(cfg.partition["num_shards"])
    if output_root is not None:
        if num_shards != 1:
            raise ValueError(
                "direct --output mode requires partition.num_shards == 1, got "
                f"{num_shards}; use --work with --shard-index for sharded runs"
            )
        shard_index = 0
    else:
        if shard_index is None:
            raise ValueError("work mode requires an explicit shard_index")
        if not 0 <= shard_index < num_shards:
            raise ValueError(
                f"shard_index {shard_index} out of range [0, {num_shards})"
            )

    storage = open_storage(cfg.dataset["root_uri"])
    meta = load_meta(storage, cfg.dataset.get("duplicate_episode_policy", "error"))
    specs = cfg.dataset["signals"]
    # validate_runtime_config re-checks this, but only after the layouts below
    # have already subscripted meta.features: a source_key the dataset does not
    # carry would surface as a bare KeyError('observation.state') naming no
    # signal and no dataset.
    validate_signal_features(specs, meta.features)
    layouts = {
        name: derive_layout(spec, flatten_feature_names(meta.features[spec.source_key]))
        for name, spec in specs.items()
    }
    validate_runtime_config(cfg, meta, layouts)
    # Constructors and registry lookup must fail before anything is published.
    build_groups(cfg.groups)

    counts = layout_mod.dataset_counts(meta)
    config_snapshot = cfg.resolved_snapshot
    if output_root is not None:
        target = layout_mod.dataset_dir(output_root, cfg.dataset["name"])
        marker_name = layout_mod.MANIFEST_NAME
        existing_config_key = "config"
        existing_schema_key = "schema_version"
    else:
        # A work root's dataset directory holds shards/ and nothing else, so a
        # manifest.json there means --work was pointed at an already-published
        # result. Writing shards/ inside it breaks the "exactly four files,
        # safe to ship as-is" contract of a shipped directory, and nothing
        # downstream would ever notice.
        work_dataset_dir = layout_mod.dataset_dir(work_root, cfg.dataset["name"])
        if (work_dataset_dir / layout_mod.MANIFEST_NAME).exists():
            raise ValueError(
                f"--work {work_root} points at a published result directory "
                f"({work_dataset_dir / layout_mod.MANIFEST_NAME} exists); use a "
                "scratch path, or --output for direct single-shard runs"
            )
        target = layout_mod.shard_dir(work_root, cfg.dataset["name"], shard_index)
        marker_name = layout_mod.COMPLETE_NAME
        existing_config_key = None
        existing_schema_key = "output_schema_version"
    layout_mod.validate_input_output_disjoint(cfg.dataset["root_uri"], target)

    existing = layout_mod.read_json_dict(target, marker_name)
    if existing is not None and not force:
        if existing_config_key is not None:
            previous_config = existing.get(existing_config_key)
            config_source = f"{marker_name} has no {existing_config_key!r} field"
        else:
            previous_config = layout_mod.read_json_dict(target, layout_mod.CONFIG_NAME)
            config_source = f"{layout_mod.CONFIG_NAME} is missing or not valid JSON"
        reason = layout_mod.mismatch_reason(
            label_a="existing",
            label_b="this run",
            config_a=previous_config,
            config_b=config_snapshot,
            counts_a=existing.get("dataset"),
            counts_b=counts,
            schema_version_a=existing.get(existing_schema_key),
            schema_version_b=layout_mod.OUTPUT_SCHEMA_VERSION,
        )
        if reason is None:
            print(f"results already up to date, skipping: {target}", flush=True)
            return target
        if previous_config is None:
            # Naming the unreadable file is the whole message here. Falling
            # through to mismatch_reason would flatten None to a single empty
            # field path and render a blank field name instead.
            raise ValueError(
                f"{target} has a completion marker but no config to compare "
                f"against: {config_source}\n"
                "use a different target path, or pass --force to overwrite"
            )
        raise ValueError(
            f"{target} exists with a different config or dataset state:\n"
            + reason
            + "\nuse a different target path, or pass --force to overwrite"
        )

    items = partition_items(build_work_items(meta), shard_index, num_shards)
    executor = make_executor(cfg.execution["executor_kind"], cfg.execution["workers"])
    fn = _WorkFn(
        cfg.dataset["root_uri"],
        meta,
        specs,
        layouts,
        list(cfg.groups),
        cfg.min_slice_frames,
        review_video_key=cfg.dataset.get("review_video_key"),
    )
    executor.validate(fn, items)

    total_episodes = sum(len(item.episode_rows) for item in items)
    with make_progress(
        progress_mode,
        total_episodes,
        shard_index,
        num_shards,
        interval=progress_interval,
        context=progress_context,
    ) as progress:
        results = executor.map(fn, items, progress_callback=progress.sink)
        outcomes = [outcome for res in results for outcome in res]
        outcomes.sort(key=lambda o: o.episode_index)

        ep_rows = [io_results.episode_row(outcome) for outcome in outcomes]
        events = io_results.assign_event_seq([e for o in outcomes for e in o.events])

        if output_root is not None:
            manifest = layout_mod.build_manifest(
                dataset_name=cfg.dataset["name"],
                # config_snapshot's root_uri has already been through
                # redact_tree (resolver.py); cfg.dataset["root_uri"] has not,
                # so using it here would publish an unredacted URI into a
                # directory whose stated purpose is being shipped out, and it
                # would disagree with run_aggregate's redacted copy.
                root_uri=config_snapshot["dataset"]["root_uri"],
                counts=counts,
                config=config_snapshot,
                num_shards=num_shards,
                completed_shards=num_shards,
                complete=True,
                created_at=layout_mod.utc_timestamp(),
            )
            summary = io_results.summarize(ep_rows)
            summary["partition"] = manifest["partition"]
            layout_mod.publish_result(
                target,
                episode_rows=ep_rows,
                events=events,
                summary=summary,
                manifest=manifest,
            )
        else:
            # A shard generation is several files. Serialize publication so two
            # concurrent reruns cannot interleave and leave the marker describing
            # another writer's results; publish_directory writes it last.
            target.mkdir(parents=True, exist_ok=True)
            complete = {
                "shard_index": shard_index,
                "num_shards": num_shards,
                "episode_count": len(ep_rows),
                "dataset": counts,
                "output_schema_version": layout_mod.OUTPUT_SCHEMA_VERSION,
                "created_at": layout_mod.utc_timestamp(),
            }
            lock_path = target / ".publish.lock"
            with lock_path.open("a+b") as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    layout_mod.publish_directory(
                        target,
                        episode_rows=ep_rows,
                        events=events,
                        payload_name=layout_mod.CONFIG_NAME,
                        payload=config_snapshot,
                        marker_name=layout_mod.COMPLETE_NAME,
                        marker=complete,
                    )
                finally:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return target
