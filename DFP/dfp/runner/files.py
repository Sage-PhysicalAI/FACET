"""Dynamic file scheduling with durable, hardware-independent checkpoints."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
import copy
import hashlib
import json
import multiprocessing
import os
import time
import threading
import signal
import xml.etree.ElementTree as ET

from ..config.validation import validate_runtime_config, validate_signal_features
from ..io import results as io_results
from ..lerobot.meta import flatten_feature_names, load_meta
from ..lerobot.signals import derive_layout
from ..storage import open_storage
from ..storage.artifacts import cache_timings, digest, file_lock
from ..utils.serialization import canonical_json_bytes
from . import layout
from .pipeline import _WorkFn
from .work import build_work_items

_FILE_WORKER = None


def implementation_digest():
    """Invalidate checkpoints after changes to the installed pipeline code."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def task_id(item):
    return digest(
        {"path": item.relpath, "episodes": [asdict(r) for r in item.episode_rows]}
    )


def resource_digest(groups):
    """Pin local models, camera calibration and URDF visual mesh dependencies."""
    files = set()

    def include(value):
        path = Path(value)
        if path.is_dir():
            files.update(p.resolve() for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            files.add(path.resolve())
        else:
            raise ValueError(f"missing runtime resource: {path}")

    for group in groups:
        for stage in group.stages.values():
            cfg = stage.config
            for path in cfg.get("camera_paths", []):
                include(path)
            if cfg.get("model_path"):
                include(cfg["model_path"])
            if cfg.get("sam3", {}).get("model_path"):
                include(cfg["sam3"]["model_path"])
            for arm in cfg.get("arms", []):
                if not arm.get("urdf_path"):
                    continue
                urdf = Path(arm["urdf_path"])
                include(urdf)
                for mesh in ET.parse(urdf).getroot().iter("mesh"):
                    name = mesh.attrib["filename"]
                    if name.startswith("package://"):
                        package, relative = name[len("package://") :].split("/", 1)
                        include(Path(arm["package_dirs"][package]) / relative)
                    else:
                        include(urdf.parent / name)
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(str(path).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def estimated_cost(item, groups):
    """Relative cost: fixed per-episode sampling plus frame-linear stages."""
    frames = sum(r.length for r in item.episode_rows)
    cost = frames / 1000 + len(item.episode_rows)
    for group in groups:
        for stage in group.stages.values():
            cfg = stage.config
            if stage.type in ("VideoStateConsistencyFilter", "FKConsistencyFilter"):
                stride = cfg.get("frame_stride", 1)
                limit = cfg.get("max_samples", 0)
                samples = sum(
                    (
                        min((r.length + stride - 1) // stride, limit)
                        if limit
                        else (r.length + stride - 1) // stride
                    )
                    for r in item.episode_rows
                )
                cost += samples * (
                    10 if stage.type == "VideoStateConsistencyFilter" else 1
                )
            elif stage.type == "VideoQualityFilter":
                cost += frames / 100
            elif stage.type == "InstructionConsistencyFilter":
                cost += 100 * len(item.episode_rows)
    return cost


def atomic_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as out:
            out.write(canonical_json_bytes(value))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path, identity, item):
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("sha256")
        if (
            digest(value) != checksum
            or value["identity"] != identity
            or value["task_id"] != task_id(item)
        ):
            return None
        indices = [r["episode_index"] for r in value["rows"]]
        if sorted(indices) != sorted(r.episode_index for r in item.episode_rows):
            return None
        if any(e["episode_index"] not in indices for e in value["events"]):
            return None
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _initialize_files(fn, directory, identity, devices):
    global _FILE_WORKER
    device = devices.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else device
    parent = os.getppid()

    def watch_parent():
        while True:
            time.sleep(1)
            if os.getppid() != parent:
                os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    fn.initialize()
    # Only this worker uses its filter instances. Timing does not alter results.
    timings = {}
    for group in fn._groups:
        for name, filt in group.stages.items():
            original = filt.evaluate

            def timed(episode, original=original, name=name):
                start = time.perf_counter()
                try:
                    return original(episode)
                finally:
                    timings[name] = timings.get(name, 0.0) + time.perf_counter() - start

            filt.evaluate = timed
    _FILE_WORKER = (fn, Path(directory), identity, device, timings)


def _process_file(item):
    _, directory, identity, _, _ = _FILE_WORKER
    with file_lock(directory / (task_id(item) + ".lock")):
        checkpoint = read_checkpoint(
            directory / (task_id(item) + ".json"), identity, item
        )
        if checkpoint is not None and not any(
            r["status"] == "failed" for r in checkpoint["rows"]
        ):
            return {"episodes": len(checkpoint["rows"]), "reused": True}
        for temporary in directory.glob(task_id(item) + ".json.*.tmp"):
            temporary.unlink(missing_ok=True)
        return _process_owned_file(item)


def _process_owned_file(item):
    fn, directory, identity, device, timings = _FILE_WORKER
    timings.clear()
    cache_timings(reset=True)
    start = time.perf_counter()
    print(
        f"file start: device={device} path={item.relpath} episodes={len(item.episode_rows)}",
        flush=True,
    )
    outcomes = fn(item)
    rows = [io_results.episode_row(o) for o in outcomes]
    events = [e for o in outcomes for e in o.events]
    # Apply the same sanitization/redaction as normal result publication.
    rows = io_results.redact_persisted_text(io_results.sanitize_nonfinite(rows)[0])
    events = io_results.redact_persisted_text(io_results.sanitize_nonfinite(events)[0])
    payload = {
        "identity": identity,
        "task_id": task_id(item),
        "rows": rows,
        "events": events,
        "telemetry": {
            "device": device,
            "seconds": time.perf_counter() - start,
            "stages": dict(timings),
            "cache": cache_timings(),
        },
    }
    payload["sha256"] = digest(payload)
    atomic_json(directory / (task_id(item) + ".json"), payload)
    return {
        "episodes": len(rows),
        "failed": sum(r["status"] == "failed" for r in rows),
        **payload["telemetry"],
    }


def execute_files(fn, items, directory, identity, devices, progress=True):
    """Bounded shared process-pool queue; only file metadata crosses processes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pending_items = []
    for item in items:
        value = read_checkpoint(directory / (task_id(item) + ".json"), identity, item)
        if value is None or any(r["status"] == "failed" for r in value["rows"]):
            pending_items.append(item)
    if progress:
        print(
            f"file queue: total={len(items)} reused={len(items)-len(pending_items)} pending={len(pending_items)} workers={len(devices)}",
            flush=True,
        )
    if not pending_items:
        return
    ctx = multiprocessing.get_context("spawn")
    assignment = ctx.Queue()
    for device in devices:
        assignment.put(device)
    previous_term = None
    if threading.current_thread() is threading.main_thread():
        previous_term = signal.getsignal(signal.SIGTERM)

        def interrupted(signum, frame):
            raise KeyboardInterrupt("file queue interrupted")

        signal.signal(signal.SIGTERM, interrupted)
    try:
        with ProcessPoolExecutor(
            max_workers=len(devices),
            mp_context=ctx,
            initializer=_initialize_files,
            initargs=(fn, str(directory), identity, assignment),
        ) as pool:
            iterator = iter(pending_items)
            pending = {}

            def submit():
                item = next(iterator, None)
                if item is not None:
                    pending[pool.submit(_process_file, item)] = item

            for _ in range(len(devices) * 2):
                submit()
            completed = len(items) - len(pending_items)
            try:
                while pending:
                    done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                    if not done and progress:
                        print(
                            f"file progress: completed={completed}/{len(items)} active={len(pending)}",
                            flush=True,
                        )
                    for future in done:
                        item = pending.pop(future)
                        result = future.result()
                        completed += 1
                        if progress:
                            print(
                                f"file progress: completed={completed}/{len(items)} path={item.relpath} "
                                + json.dumps(result, sort_keys=True),
                                flush=True,
                            )
                        submit()
            except BaseException:
                # Python <3.14 has no public terminate_workers API. Stop only
                # processes owned by this pool, so Ctrl-C does not wait for a
                # long video decode to finish. Durable checkpoints survive.
                for process in list((pool._processes or {}).values()):
                    process.terminate()
                raise
    finally:
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)
        assignment.close()
        assignment.join_thread()


def run_files(cfg, *, work_root, output_root, devices, force=False):
    if (
        not devices
        or any(
            not d
            or (d != "cpu" and not d.isdigit() and not d.startswith(("GPU-", "MIG-")))
            for d in devices
        )
        or len(devices) != len(set(devices))
    ):
        raise ValueError("devices must be a nonempty unique list (GPU indices or cpu)")
    if "cpu" in devices and len(devices) != 1:
        raise ValueError("cpu mode uses one worker")
    work = layout.dataset_dir(Path(work_root), cfg.dataset["name"])
    target = layout.dataset_dir(Path(output_root), cfg.dataset["name"])
    layout.validate_input_output_disjoint(cfg.dataset["root_uri"], work)
    layout.validate_input_output_disjoint(cfg.dataset["root_uri"], target)
    layout.validate_work_output_disjoint(work, target)
    if (work / "shards").exists() or (work / layout.MANIFEST_NAME).exists():
        raise ValueError(
            "file queue requires a work directory separate from legacy shards/results"
        )
    work.mkdir(parents=True, exist_ok=True)
    # One coordinator owns this job; a crashed process releases the lock.
    with file_lock(work / ".coordinator.lock"):
        storage = open_storage(cfg.dataset["root_uri"])
        meta = load_meta(storage, cfg.dataset.get("duplicate_episode_policy", "error"))
        specs = cfg.dataset["signals"]
        validate_signal_features(specs, meta.features)
        layouts = {
            n: derive_layout(s, flatten_feature_names(meta.features[s.source_key]))
            for n, s in specs.items()
        }
        validate_runtime_config(cfg, meta, layouts)
        snapshot = copy.deepcopy(cfg.resolved_snapshot)
        snapshot["partition"] = {"num_shards": 1, "strategy": "file_queue"}
        snapshot["implementation_sha256"] = implementation_digest()
        snapshot["resources_sha256"] = resource_digest(cfg.groups)
        inputs = {k: asdict(v) for k, v in sorted(meta.snapshot.items())}
        videos = {}
        if any(
            stage.type
            in (
                "VideoQualityFilter",
                "VideoStateConsistencyFilter",
                "InstructionConsistencyFilter",
            )
            for stage in cfg.iter_stages()
        ):
            videos = {obj.relpath: obj for obj in storage.list_objects("videos/")}
            inputs.update({path: asdict(obj) for path, obj in videos.items()})
        identity = digest(
            {
                "config": snapshot,
                "input_snapshot": inputs,
                "schema": layout.OUTPUT_SCHEMA_VERSION,
            }
        )
        snapshot["input_snapshot_sha256"] = digest(inputs)
        state_path = work / "job.json"
        if (
            state_path.exists()
            and json.loads(state_path.read_bytes()).get("identity") != identity
        ):
            raise ValueError(
                "checkpoint input/config/implementation changed; use a new work directory"
            )
        atomic_json(state_path, {"identity": identity, "config": snapshot})
        items = build_work_items(meta)
        items.sort(key=lambda item: (-estimated_cost(item, cfg.groups), item.relpath))
        fn = _WorkFn(
            cfg.dataset["root_uri"],
            meta,
            specs,
            layouts,
            cfg.groups,
            cfg.min_slice_frames,
            review_video_key=cfg.dataset.get("review_video_key"),
            media_snapshot=videos or None,
        )
        directory = work / "files"
        directory.mkdir(exist_ok=True)
        execute_files(fn, items, directory, identity, devices)
        if implementation_digest() != snapshot["implementation_sha256"]:
            raise RuntimeError("pipeline implementation changed while job was running")
        rows, events = [], []
        for item in items:
            value = read_checkpoint(
                directory / (task_id(item) + ".json"), identity, item
            )
            if value is None:
                raise RuntimeError(
                    f"missing or invalid file checkpoint: {item.relpath}"
                )
            rows.extend(value["rows"])
            events.extend(value["events"])
        rows.sort(key=lambda row: row["episode_index"])
        if [r["episode_index"] for r in rows] != sorted(
            r.episode_index for r in meta.episodes
        ):
            raise RuntimeError("missing or duplicate episodes in file results")
        counts = layout.dataset_counts(meta)
        existing = layout.read_json_dict(target, layout.MANIFEST_NAME)
        if existing is not None and not force:
            if not layout.config_matches(
                existing.get("config", {}), snapshot
            ) or not layout.counts_match(existing.get("dataset"), counts):
                raise ValueError(
                    "output differs; use a new output directory or --force"
                )
        manifest = layout.build_manifest(
            dataset_name=cfg.dataset["name"],
            root_uri=snapshot["dataset"]["root_uri"],
            counts=counts,
            config=snapshot,
            num_shards=1,
            completed_shards=1,
            complete=True,
            created_at=layout.utc_timestamp(),
        )
        manifest["execution"] = {
            "strategy": "file_queue",
            "files": len(items),
            "devices": devices,
            "identity": identity,
        }
        summary = io_results.summarize(rows)
        summary["partition"] = manifest["partition"]
        layout.publish_result(
            target,
            episode_rows=rows,
            events=io_results.assign_event_seq(events),
            summary=summary,
            manifest=manifest,
        )
        failed = sum(row["status"] == "failed" for row in rows)
        if failed:
            raise RuntimeError(
                f"{failed} failed episodes; results published for diagnosis, rerun to retry failed files"
            )
        return target
