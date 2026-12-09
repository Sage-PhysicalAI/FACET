"""Render FK diagnostic videos for representative episodes of a finished run."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..filters.fk_consistency import (
    arm_chain_poses,
    arm_frame_poses,
    arm_valid_mask,
    pose_errors,
)
from ..io.results import OUTPUT_SCHEMA_VERSION, read_jsonl, write_json_atomic
from ..security import REDACTION_MARKER
from ..storage.base import parquet_table
from .camera import load_camera
from .dataset import read_row_times, read_video_index
from .overlay import ArmDrawing, draw_frame
from .select import Selection, sampled_frame_indices, select_episodes
from .video import FrameWriter, decode_frames

MANIFEST_SCHEMA_VERSION = 1
FK_FILTER_TYPE = "FKConsistencyFilter"


def _lookup(mapping: dict[int, Any], episode_index: int, source: str) -> Any:
    """Subscript a per-episode dict, naming the source instead of a bare KeyError.

    rows_by_index, meta_rows and video_index are built from three independent
    files (episodes.jsonl, meta.episodes and meta/episodes/*.parquet); any
    drift between them must not surface as an unlabelled KeyError(37) -- the
    CLI's error handler renders bare exceptions as "error: <str(err)>", which
    for a KeyError is just the missing key with no file or context at all.
    """
    try:
        return mapping[episode_index]
    except KeyError:
        raise ValueError(f"episode {episode_index}: not found in {source}") from None


def explicit_selection(
    rows: list[dict], result_name: str, episodes: list[int]
) -> list[Selection]:
    """Resolve an explicit --episodes list, refusing indices the run never saw.

    _stage_config_from_snapshot and this function both name the offending
    value on a bad lookup; an --episodes typo deserves the same treatment
    instead of silently rendering nothing and exiting 0.
    """
    wanted = set(episodes)
    available = {int(row["episode_index"]) for row in rows}
    missing = sorted(wanted - available)
    if missing:
        raise ValueError(
            f"--episodes {missing} not found in result {result_name!r} "
            "episodes.jsonl"
        )
    return [
        Selection(int(row["episode_index"]), "explicit", None)
        for row in rows
        if int(row["episode_index"]) in wanted
    ]


def hud_lines(
    *,
    frame_index: int,
    total: int,
    kept: bool,
    sampled: bool,
    arm_text: Sequence[str],
    verdict: str,
    reasons: Sequence[str],
) -> list[str]:
    """Build the per-frame HUD, tying the picture back to the verdict."""
    flags = ["kept" if kept else "trimmed"]
    if sampled:
        flags.append("sampled")
    lines = [f"frame {frame_index}/{total}  {' '.join(flags)}"]
    lines.extend(arm_text)
    lines.append(f"verdict={verdict}")
    if reasons:
        lines.append("reasons=" + ",".join(reasons))
    return lines


def _frame_in_segments(frame_index: int, segments: Sequence[Sequence[int]]) -> bool:
    return any(int(segment[0]) <= frame_index < int(segment[1]) for segment in segments)


def _fetch_video(
    storage: Any, relpath: str, temp_files: list, video_cache: dict[str, Path]
) -> Path:
    """Return a local path for a video object, downloading it at most once.

    load_meta's snapshot covers only meta/ and data/, so video objects carry no
    ObjectInfo to condition the read on. video_cache memoizes by relpath: one
    video file usually backs many episodes, and without this a remote (S3)
    dataset would re-download the same multi-gigabyte object once per episode
    rendered from it.
    """
    from ..storage.local import LocalStorage

    cached = video_cache.get(relpath)
    if cached is not None:
        return cached
    # A local dataset already holds the video on disk; every other backend
    # falls through to the download branch.
    if isinstance(storage, LocalStorage):
        candidate = storage.root_path / relpath
        if candidate.exists():
            video_cache[relpath] = candidate
            return candidate
    handle = tempfile.NamedTemporaryFile(suffix=Path(relpath).suffix, delete=False)
    handle.write(storage.get_bytes(relpath))
    handle.close()
    path = Path(handle.name)
    temp_files.append(path)
    video_cache[relpath] = path
    return path


def _stage_config_from_snapshot(config: dict, stage: str) -> dict:
    """Find one stage's resolved config, refusing anything that is not FK.

    resolver.py enforces that a resolved stage config's "type" field always
    matches its declared filter type, so this is a reliable way to name the
    actual filter behind a --stage typo instead of failing opaquely deep
    inside FKConsistencyFilter-specific field lookups (e.g. KeyError('arms')
    for a MotionlessTrimFilter stage, which has no such field).
    """
    for group in config["groups"]:
        if stage in group["stages"]:
            stage_config = group["stages"][stage]
            stage_type = stage_config.get("type")
            if stage_type != FK_FILTER_TYPE:
                raise ValueError(
                    f"stage {stage!r} is a {stage_type}, not a {FK_FILTER_TYPE}"
                )
            return stage_config
    raise ValueError(f"no stage named {stage!r} in the result config snapshot")


def _result_config(result_dir: Path) -> dict:
    """Return a result directory's resolved config, naming what is wrong with it.

    Any directory holding a JSON-object manifest.json reaches this point, and
    diagnose-fk's own output directory is one of them: it carries no "config"
    key and a schema_version from an unrelated namespace. A bare
    manifest["config"] would surface through cli.py as "error: 'config'" --
    naming neither the file nor the path -- which is the unlabelled-KeyError
    outcome _lookup exists to prevent.

    Takes the directory rather than a pre-read manifest so the file it names in
    an error is always the file it opened.
    """
    from ..runner import layout as layout_mod

    manifest_path = Path(result_dir) / layout_mod.MANIFEST_NAME
    manifest = layout_mod.read_json_dict(result_dir, layout_mod.MANIFEST_NAME)
    if manifest is None:
        raise ValueError(f"{result_dir}: not a complete dfp result directory")
    version = manifest.get("schema_version")
    if version != OUTPUT_SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path}: output schema_version {version!r}, expected "
            f"{OUTPUT_SCHEMA_VERSION}; this is not a result directory written "
            "by the current dfp version"
        )
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError(
            f"{manifest_path}: no resolved config snapshot; this manifest may "
            "have been overwritten by another tool"
        )
    return config


def _override_model_path(stage_config: dict, model_path: str) -> dict:
    """Replace the model locator, refusing a file that is not the pinned model.

    Only the locator is meant to change: the thresholds and arm definitions the
    verdict was made with still drive the video. The manifest records the
    producing host's absolute, symlink-resolved path, which need not exist on
    the machine rendering the diagnostic -- but the asset it is redirected to
    must still be the model the verdict was computed from, or every FK axis
    triad, the arm wireframe and the trans=/rot= HUD numbers illustrate a model
    that never produced them, silently and with a zero exit code.

    The check is therefore on content, not on the path: resolve_model_source
    re-derives the digest from the file's own bytes (for MJCF, the main XML
    plus its recursive includes, which is the same coverage the run's own
    model_sha256 has) and raises on a mismatch.
    """
    from ..utils.robot_fk import resolve_model_source

    expected = stage_config.get("model_sha256")
    if not expected:
        raise ValueError(
            "the result's stage config records no model_sha256, so --model-path "
            "cannot be checked against the model the verdict was computed from"
        )
    resolved = resolve_model_source(
        model_path,
        requested_format=stage_config["model_format"],
        expected_sha256=expected,
    )
    return {**stage_config, "model_path": str(resolved.path)}


def _validate_output_dir(result_dir: Path, out_dir: Path) -> Path:
    """Refuse an --output that would write inside the result directory.

    A published result is a fixed set of files meant to be shipped as-is, and
    its manifest.json doubles as the completion marker holding the only copy of
    the resolved config. Writing the diagnostic manifest there destroys that
    snapshot: a later `dfp run` then sees no config to match, refuses the
    directory as holding "a different config", and recomputes the whole
    dataset.
    """
    resolved_result = Path(result_dir).resolve()
    resolved_out = Path(out_dir).resolve()
    # is_relative_to is reflexive, so this also covers out_dir == result_dir.
    if resolved_out.is_relative_to(resolved_result):
        raise ValueError(
            "--output must not write inside the result directory: "
            f"result={resolved_result}, output={resolved_out}"
        )
    return Path(out_dir)


def _dataset_root_uri(recorded: Any, override: str | None) -> str:
    """Choose the dataset root URI, refusing a redacted one without an override.

    The manifest's copy has been through redact_tree (resolver.py), so a root
    whose URI carries a query string is stored with that query replaced.
    Opening it would fail against a path the operator never configured, and
    --root-uri is the only way left to supply the real one.
    """
    if override is not None:
        return override
    if not isinstance(recorded, str):
        raise ValueError("the result manifest records no dataset root_uri")
    if REDACTION_MARKER in recorded:
        raise ValueError(
            f"the result manifest's dataset root_uri is redacted ({recorded}); "
            "pass --root-uri to supply the real one"
        )
    return recorded


def run_fk_diagnostic(
    result_dir: Path,
    *,
    camera_path: str,
    output_dir: Path,
    stage: str = "fk_consistency",
    episodes: list[int] | None = None,
    top_k: int = 3,
    axis_length: float = 0.05,
    crf: int = 20,
    root_uri: str | None = None,
    model_path: str | None = None,
) -> Path:
    """Render diagnostic videos and return the directory they were written to."""
    from ..filters.fk_consistency import FKConsistencyFilter
    from ..lerobot.meta import flatten_feature_names, load_meta
    from ..lerobot.signal_config import build_signal_specs, validate_signal_features
    from ..lerobot.signals import derive_layout
    from ..runner import layout as layout_mod
    from ..storage import open_storage

    result_dir = Path(result_dir)
    out_dir = _validate_output_dir(result_dir, output_dir)
    config = _result_config(result_dir)
    stage_config = _stage_config_from_snapshot(config, stage)
    if model_path is not None:
        stage_config = _override_model_path(stage_config, model_path)
    arm_names = [arm["name"] for arm in stage_config["arms"]]
    camera = load_camera(camera_path, arm_names)

    rows = read_jsonl(result_dir / layout_mod.EPISODES_NAME)
    dataset = config["dataset"]
    # dataset["signals"] is already a plain dict read back from manifest.json
    # (via serialize_signal_spec), not an OmegaConf node, so it is handed to
    # build_signal_specs directly rather than through config_container.
    specs = build_signal_specs(dataset["signals"])
    storage = open_storage(_dataset_root_uri(dataset.get("root_uri"), root_uri))
    meta = load_meta(storage, dataset["duplicate_episode_policy"])
    # --root-uri can point at any dataset, and this path never goes through
    # validate_runtime_config, so nothing else would catch a root that does not
    # carry the signals the verdict was computed from. derive_layout below
    # subscripts meta.features bare: without this, a typo pointing at a
    # neighbouring dataset surfaces through cli.py as
    # "error: 'observation.state'" -- no file, no dataset, no signal name.
    validate_signal_features(specs, meta.features)
    out_dir.mkdir(parents=True, exist_ok=True)

    if episodes is None:
        chosen, skipped = select_episodes(rows, stage, top_k)
    else:
        chosen = explicit_selection(rows, result_dir.name, episodes)
        skipped = []

    wanted = {selection.episode_index for selection in chosen}
    video_index = read_video_index(storage, meta.info, camera.video_key, wanted)
    video_refs = {
        index: _lookup(video_index, index, "video index (meta/episodes/*.parquet)")
        for index in wanted
    }

    layouts = {
        name: derive_layout(spec, flatten_feature_names(meta.features[spec.source_key]))
        for name, spec in specs.items()
    }
    # Reuse the filter's own model and contexts so the video cannot disagree
    # with the verdict it illustrates.
    fk_filter = FKConsistencyFilter(stage, stage_config)

    rows_by_index = {int(row["episode_index"]): row for row in rows}
    meta_rows = {row.episode_index: row for row in meta.episodes}

    entries: list[dict] = []
    # One video file usually holds many episodes. Sorting by relpath keeps
    # same-file episodes adjacent, and _fetch_video memoizes by relpath in
    # video_cache, so a shared file is fetched at most once across every
    # episode rendered here rather than once per episode.
    ordered = sorted(
        chosen,
        key=lambda item: (video_refs[item.episode_index].relpath, item.episode_index),
    )
    context = _RenderContext(
        storage=storage,
        meta=meta,
        specs=specs,
        layouts=layouts,
        stage=stage,
        stage_config=stage_config,
        camera=camera,
        model=fk_filter.model,
        contexts=fk_filter.contexts,
        out_dir=out_dir,
        axis_length=axis_length,
        crf=crf,
    )
    try:
        for selection in ordered:
            index = selection.episode_index
            entries.append(
                _render_episode(
                    context,
                    row=_lookup(rows_by_index, index, "episodes.jsonl"),
                    meta_row=_lookup(meta_rows, index, "meta.episodes"),
                    video_ref=video_refs[index],
                    selection=selection,
                )
            )
    finally:
        for path in context.temp_files:
            path.unlink(missing_ok=True)

    diagnostic_manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "result_dir": str(result_dir),
        "stage": stage,
        "camera": {
            "path": str(camera_path),
            "sha256": hashlib.sha256(Path(camera_path).read_bytes()).hexdigest(),
            "video_key": camera.video_key,
        },
        "selection": {
            "mode": "explicit" if episodes is not None else "auto",
            "top_k": top_k,
            "score": "max trans_l2_max over slices and arms",
        },
        "episodes": entries,
        "skipped": skipped,
    }
    write_json_atomic(out_dir / "manifest.json", diagnostic_manifest)
    return out_dir


class _CachingParquetStorage:
    """Storage proxy that memoizes get_bytes by relpath for its own lifetime.

    read_file_episodes and read_row_times each independently read the same
    data-parquet object for one episode (different column subsets); without
    this, a remote (S3) run issues a second full GetObject purely to re-read
    bytes already fetched moments earlier. Scoped to one _render_episode call
    (not shared across episodes) so it never competes with video_cache for
    the same relpath namespace or holds onto bytes longer than needed.
    """

    def __init__(self, storage: Any) -> None:
        self._storage = storage
        self._cache: dict[str, bytes] = {}

    def get_bytes(self, relpath: str, *, expect: Any = None) -> bytes:
        cached = self._cache.get(relpath)
        if cached is not None:
            return cached
        data = self._storage.get_bytes(relpath, expect=expect)
        self._cache[relpath] = data
        return data

    def read_parquet(
        self,
        relpath: str,
        columns: list[str] | None = None,
        *,
        optional_columns: list[str] | None = None,
        expect: Any = None,
    ):
        data = self.get_bytes(relpath, expect=expect)
        return parquet_table(data, columns, optional_columns)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._storage, name)


@dataclass(frozen=True)
class _RenderContext:
    """The render inputs shared by every episode of one diagnostic run.

    temp_files and video_cache are shared deliberately: a video object fetched
    for one episode is reused by every later episode backed by the same file,
    and the whole set is unlinked once the run finishes.
    """

    storage: Any
    meta: Any
    specs: Any
    layouts: Any
    stage: str
    stage_config: dict
    camera: Any
    model: Any
    contexts: dict
    out_dir: Path
    axis_length: float
    crf: int
    temp_files: list[Path] = field(default_factory=list)
    video_cache: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class _ArmRender:
    """One arm's per-episode render inputs, hoisted out of the frame loop."""

    arm: dict
    base: np.ndarray
    context: Any
    valid: np.ndarray


def _render_episode(
    ctx: _RenderContext, *, row, meta_row, video_ref, selection
) -> dict:
    """Render one episode and return its manifest entry."""
    from ..lerobot.reader import read_file_episodes

    parquet_storage = _CachingParquetStorage(ctx.storage)
    episodes = read_file_episodes(
        parquet_storage, ctx.meta, ctx.specs, ctx.layouts, [meta_row]
    )
    episode = episodes[meta_row.episode_index]
    if not hasattr(episode, "signals"):
        # read_file_episodes returns an EpisodeReadError in place of a bad row.
        raise ValueError(f"episode {meta_row.episode_index}: {episode}")

    row_times, row_time_source = read_row_times(
        parquet_storage, ctx.meta.data_path_template, meta_row, ctx.meta.fps
    )
    query = [video_ref.from_timestamp + float(value) for value in row_times]
    tolerance = 0.5 / float(ctx.meta.fps)
    if (
        video_ref.to_timestamp is not None
        and query
        and query[-1] - video_ref.to_timestamp > tolerance
    ):
        # A near-free guard on the design spec's single core correction: this
        # catches a double-applied or missing from_timestamp, or a timestamp
        # column that turns out to be file-relative rather than episode-relative.
        raise ValueError(
            f"episode {meta_row.episode_index}: last row time {query[-1]:.6f}s "
            f"exceeds the video index's to_timestamp {video_ref.to_timestamp:.6f}s "
            "by more than one frame; from_timestamp may be double-applied or "
            "missing, or the timestamp column may not be episode-relative"
        )

    sampled = sampled_frame_indices(
        row,
        ctx.stage,
        ctx.stage_config["frame_stride"],
        ctx.stage_config["max_samples"],
    )
    keep_segments = row.get("keep_segments") or []
    stage_result = (row.get("stages") or {}).get(ctx.stage) or {}
    verdict = str(stage_result.get("status", "unknown"))
    reasons = sorted(
        {
            reason
            for entry in stage_result.get("slices") or []
            for reason in ((entry.get("metrics") or {}).get("filter_reasons") or [])
        }
    )

    video_path = _fetch_video(
        ctx.storage, video_ref.relpath, ctx.temp_files, ctx.video_cache
    )
    # Frame validity and the camera-frame base are per-episode constants; the
    # filter reduces the same mask once per episode rather than once per frame.
    arm_renders = [
        _ArmRender(
            arm=arm,
            base=ctx.camera.arm_bases[arm["name"]],
            context=ctx.contexts[arm["name"]],
            valid=arm_valid_mask(episode, arm),
        )
        for arm in ctx.stage_config["arms"]
    ]
    output = ctx.out_dir / f"episode_{meta_row.episode_index:06d}.mp4"
    unmatched = 0
    writer: FrameWriter | None = None
    try:
        for query_index, frame in decode_frames(video_path, query, tolerance):
            if frame is None:
                unmatched += 1
                continue
            if writer is None:
                ctx.camera.require_frame_size(frame.shape[1], frame.shape[0])
                writer = FrameWriter(
                    output, frame.shape[1], frame.shape[0], ctx.meta.fps, ctx.crf
                )
            arms, arm_text = _frame_drawings(
                episode, arm_renders, ctx.model, query_index
            )
            annotated = draw_frame(
                frame,
                ctx.camera,
                arms,
                hud_lines(
                    frame_index=query_index,
                    total=len(query),
                    kept=_frame_in_segments(query_index, keep_segments),
                    sampled=query_index in sampled,
                    arm_text=arm_text,
                    verdict=verdict,
                    reasons=reasons,
                ),
                axis_length=ctx.axis_length,
            )
            writer.write(annotated)
    finally:
        if writer is not None:
            writer.close()

    return {
        "episode_index": meta_row.episode_index,
        "bucket": selection.bucket,
        "score": selection.score,
        "verdict": verdict,
        "frames": len(query),
        "unmatched_frames": unmatched,
        "row_time_source": row_time_source,
        "output": output.name,
    }


def _frame_drawings(
    episode, arm_renders: Sequence[_ArmRender], model, frame_index: int
) -> tuple[list[ArmDrawing], list[str]]:
    """Per-arm world-frame drawings and HUD text for one frame.

    Validity and the reported errors come from the filter's own helpers, so a
    frame the filter skipped is never drawn as evidence and the HUD numbers are
    the ones the verdict was made on.
    """
    drawings: list[ArmDrawing] = []
    text: list[str] = []
    for item in arm_renders:
        arm = item.arm
        name = arm["name"]
        if not item.valid[frame_index]:
            text.append(f"{name} invalid")
            continue
        joint_row = episode.signals[arm["joint_signal"]][frame_index, arm["joint_dims"]]
        ee_row = episode.signals[arm["ee_signal"]][frame_index]
        fk_pose, logged_pose = arm_frame_poses(
            model, item.context, arm, joint_row, ee_row
        )
        chain = arm_chain_poses(model, item.context, arm)
        base = item.base
        drawings.append(
            ArmDrawing(
                name=name,
                logged_pose=base @ logged_pose,
                fk_pose=base @ fk_pose,
                chain_points=np.stack([(base @ pose)[:3, 3] for pose in chain], axis=0),
            )
        )
        trans, rot = pose_errors(fk_pose, logged_pose)
        text.append(f"{name} trans={trans:.4f} rot={rot:.2f}")
    return drawings, text
