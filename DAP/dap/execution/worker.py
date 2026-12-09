"""A sequential Ray-compatible worker owning a resident model process."""

from __future__ import annotations

import shutil
import os
import socket
import time
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from dap.contracts import ArtifactWriter, ObjectRef, relative_key
from dap.execution.plan import output_store, source_store
from dap.execution.resident import ResidentClient
from dap.lerobot.reader import read_episode_index
from dap.outputs.publication import accept, accepted
from dap.registry import NodeDefinition, definition, load
from dap.provenance import code_revision
from dap.storage.cache import stage_input
from dap.storage.temporary import attempt_directory
from dap.runtime.failures import InterruptedModelRequest


class Worker:
    """Retain one model between tasks; only immutable object references leave it."""

    def __init__(self, config: dict[str, Any], node: dict[str, Any]) -> None:
        """Capture deployment configuration without eagerly importing/loading models."""
        self.config = config
        self.node = node
        self.code_revision = code_revision()
        self.resident_lock = threading.Lock()
        self.task_slots = threading.BoundedSemaphore(node.get('max_in_flight_per_worker', 1))
        self.active_task = threading.local()
        self.resident_failed = False
        self.failure_owner: str | None = None
        self.failure_detail: str | None = None
        self.resident: ResidentClient | None = None
        self.destination = output_store(config)

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        """Bound complete attempts, including staging and immutable persistence."""
        if not self.task_slots.acquire(timeout=self.config['execution']['task_timeout_seconds']):
            raise TimeoutError('Worker task admission timed out')
        self.active_task.owner = task.get('unit_id')
        self.active_task.was_model_interrupted = False
        work = {**task, '_failure_owner': task['unit_id']} if task.get('unit_id') else task
        try:
            return self._execute(work)
        except BaseException as error:
            if self.active_task.was_model_interrupted:
                raise InterruptedModelRequest('Interrupted by shared model failure',
                                              self.failure_owner, self.failure_detail) from error
            raise
        finally:
            self.active_task.owner = None
            self.active_task.was_model_interrupted = False
            self.task_slots.release()

    def _execute(self, task: dict[str, Any]) -> dict[str, Any]:
        """Stage pinned inputs, annotate and atomically accept local artifacts."""
        if task["node_id"] != self.node["id"]:
            raise ValueError("Task belongs to a different model worker")
        if task["code_revision"] != self.code_revision:
            raise ValueError("Worker code differs from the planned revision")
        self._progress(task, 'staging')
        spec = definition(task["node"])
        if spec.episode_runner and task.get("kind") == "episode":
            return load(spec.episode_runner)(self, task)
        is_video_file = spec.work_kind == "video_file" and task.get("kind") == "video_file"
        if is_video_file and self.node.get('max_in_flight_per_worker', 1) > 1:
            raise ValueError('File tasks cannot use episode overlap')
        if (not is_video_file and (task.get("kind") != spec.episode_kind or len(task["episodes"]) != 1)) or not task.get("camera"):
            raise ValueError("Workers require one episode and camera; regenerate the frozen plan")
        existing = accepted(self.destination, task["unit_id"], task["signature"])
        if existing is not None:
            if spec.receipt_check:
                load(spec.receipt_check)(task, existing)
            self._index(existing)
            return existing
        started_task = time.monotonic()
        scratch = self.config["environment"]["scratch"]
        directory = Path(scratch["directory"])
        directory.mkdir(parents=True, exist_ok=True)
        required = sum(ref["size"] for ref in task["files"].values())
        if is_video_file and (required > scratch["max_task_bytes"] or (not scratch.get("cache_bytes", 0) and required >= shutil.disk_usage(directory).free)):
            raise ValueError(f"Task source bytes exceed scratch capacity: {task['unit_id']}")
        with attempt_directory(directory) as root, ExitStack() as inputs:
            source_root = root / "source" / task["dataset_key"]
            destination = root / "output"
            source = source_store(self.config, task["dataset_uri"])
            if not is_video_file:
                from dap.storage.episode import prepare_episode_inputs

                inputs.enter_context(prepare_episode_inputs(source, task, source_root,
                                                            max_bytes=scratch['max_task_bytes']))
            for key, reference in task["files"].items() if is_video_file else []:
                stage_input(source, ObjectRef(**reference), source_root / relative_key(key), directory / "cache", scratch.get("cache_bytes", 0))
            for episode in task["episodes"]:
                read_episode_index(source_root, episode)
            self._progress(task, 'inference')
            logger.debug("Task staged node={} unit={} seconds={:.3f}",
                         task["node"], task["unit_id"], time.monotonic() - started_task)
            resident = self._get_resident(task, directory)
            inference_task = ({**task, 'episodes': task['video_episodes']}
                              if spec.work_kind == "video_file" and not is_video_file else task)
            started_inference = time.monotonic()
            try:
                if is_video_file:
                    files = self._annotate_video_file(task, source_root, destination)
                elif spec.camera_runner:
                    files = load(spec.camera_runner)(self, task, source_root, destination)
                elif (spec.encode_spans_separately
                      and len(task["episodes"][0]["videos"][task["camera"]]) > 1):
                    files = self._annotate_video_spans(inference_task, source_root, destination)
                else:
                    files = resident.request("annotate", work={**inference_task, "local_source": str(source_root)}, output=str(destination))
            except BaseException:
                self._discard_resident(resident)
                raise
            # Validate source/range reads before accepting any output artifacts.
            inputs.close()
            if not isinstance(files, list) or not files:
                raise ValueError("Annotator did not return any validated artifacts")
            logger.debug("Task inferred node={} unit={} seconds={:.3f} artifacts={}",
                         task["node"], task["unit_id"], time.monotonic() - started_inference, len(files))
            return self._accept(task, files, destination, resident, spec, is_video_file, started_task)

    def _upload_artifacts(self, task: dict[str, Any], files: list[dict[str, Any]], destination: Path,
                          spec: NodeDefinition, is_video_file: bool) -> list[dict[str, Any]]:
        """Validate each annotator artifact and upload its bytes once per attempt."""
        attempt = uuid4().hex
        artifacts = []
        seen_paths: set[tuple[Path, str]] = set()
        uploads: dict[Path, dict[str, Any]] = {}
        targets: dict[str, dict[str, Any]] = {}
        for item in files:
            local = destination / relative_key(item["path"])
            logical = relative_key(item["logical_path"])
            resolved = local.resolve()
            if (resolved, logical) in seen_paths or not resolved.is_relative_to(destination.resolve()) or not local.is_file():
                raise ValueError("Invalid or duplicate annotator artifact")
            metadata = item.get("metadata", {})
            kind = metadata.get("kind")
            # Video fragments share a logical target; table parts may only repeat when identical.
            is_repeated_fragment = is_video_file and kind in spec.fragment_kinds
            is_repeated_part = kind == "parquet_part" and targets.get(logical) == metadata
            if logical in targets and not is_repeated_fragment and not is_repeated_part:
                raise ValueError("Duplicate target requires compatible Parquet parts")
            if item.get("quality_status") != "passed":
                raise ValueError(f"Artifact failed validation: {logical}")
            seen_paths.add((resolved, logical))
            targets[logical] = metadata
            if resolved not in uploads:
                uploads[resolved] = self.destination.upload_unique(f"_units/{task['unit_id']}/{attempt}/{item['path']}", local)
            artifacts.append({**uploads[resolved], "logical_path": logical, "metadata": metadata})
        return artifacts

    def _accept(self, task: dict[str, Any], files: list[dict[str, Any]], destination: Path, resident: ResidentClient,
                spec: NodeDefinition, is_video_file: bool, started_task: float) -> dict[str, Any]:
        """Persist validated artifacts and atomically record the accepted receipt."""
        upload_started = time.monotonic()
        artifacts = self._upload_artifacts(task, files, destination, spec, is_video_file)
        receipt = {"schema_version": 1, "status": "accepted", "unit_id": task["unit_id"], "signature": task["signature"],
                   "node": task["node"], "dataset_key": task["dataset_key"], "artifacts": artifacts,
                   "camera": task["camera"], "episodes": [ep["episode_index"] for ep in task["episodes"]],
                   "episode_mappings": task["episodes"], "params": task["params"],
                   "code_revision": self.code_revision,
                   "runtime": {"identity": self.config["environment"]["runtimes"][self.node["runtime"]]["identity"],
                               "python": resident.hello["python"], "host": socket.gethostname(),
                               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
                   "source_versions": task["files"], "row_mapping": task.get("row_mapping")}
        if not is_video_file:
            receipt['episode_metadata'] = task['episode_metadata']
        else:
            receipt.update(work_contract=task["work_contract"], kind="video_file",
                           video_path=task["video_path"], video_frames=task["video_frames"],
                           video_episode_mappings=task["video_episodes"])
        if spec.receipt_fields:
            receipt.update({name: task[name] for name in spec.receipt_fields}, work_contract=spec.receipt_contract)
        winner = accept(self.destination, receipt)
        if is_video_file:
            from dap.outputs.cache import discard_video_checkpoints

            discard_video_checkpoints(self.destination, winner)
        self.destination._path(f"_activity/{task['unit_id']}.json").unlink(missing_ok=True)
        self._index(winner)
        logger.info("Accepted node={} dataset={} unit={} persist_seconds={:.3f} total_seconds={:.3f}",
                    task["node"], task["dataset_key"], task["unit_id"],
                    time.monotonic() - upload_started, time.monotonic() - started_task)
        return winner

    def _get_resident(self, task: dict[str, Any], directory: Path) -> ResidentClient:
        """Initialize exactly once, including joint-instance inventory requests."""
        with self.resident_lock:
            if self.resident_failed:
                raise InterruptedModelRequest('Worker model failed; replace this worker',
                                              self.failure_owner, self.failure_detail)
            if self.resident is None:
                limit = self.node.get('max_in_flight_per_worker', 1)
                runtime = self.config['environment']['runtimes'][self.node['runtime']]
                options = {'max_concurrency': limit} if limit > 1 else {}
                try:
                    self.resident = ResidentClient(runtime, definition(self.node['type']).implementation,
                        task['params'], self.config['execution']['task_timeout_seconds'],
                        lease_directory=directory / 'gpu-leases', **options)
                except BaseException as error:
                    self.resident_failed = limit > 1
                    self.failure_owner = getattr(self.active_task, 'owner', None) or task['unit_id']
                    self.failure_detail = str(error)
                    raise
            return self.resident

    def _discard_resident(self, resident: ResidentClient) -> None:
        """Mark peers interrupted before tearing down their shared process."""
        with self.resident_lock:
            self.resident_failed = self.node.get('max_in_flight_per_worker', 1) > 1
            if self.resident_failed and self.failure_owner is None:
                self.failure_owner = resident.failure_owner or getattr(self.active_task, 'owner', None)
                self.failure_detail = resident.failure_detail or str(resident.failure or 'Shared model failed')
            self.active_task.was_model_interrupted = bool(
                self.resident_failed and self.failure_owner
                and self.failure_owner != getattr(self.active_task, 'owner', None))
            if not self.resident_failed:
                self.resident = None
        resident.terminate()

    def _annotate_video_file(self, task: dict[str, Any], source: Path,
                             destination: Path) -> list[dict[str, Any]]:
        """Checkpoint physical episode fragments locally within one file task.

        A file is accepted only after all fragments succeed. Retrying the file
        reuses verified fragment bytes without rerunning their model calls.
        """
        from dap.contracts import fingerprint
        from dap.media.video import probe
        from filelock import FileLock

        assert self.destination.root is not None
        locks = self.destination.root / ".video-fragment-locks"
        locks.mkdir(parents=True, exist_ok=True)
        details = probe(source / task["video_path"])
        height, width = task["info"]["features"][task["camera"]]["shape"][:2]
        if (details["frames"] != task["video_frames"] or (details["height"], details["width"]) != (height, width)
                or abs(details["fps"] - task["info"]["fps"]) > 1e-3):
            raise ValueError("Physical video does not match the planned frame coverage/geometry/FPS")
        artifacts = []
        assert self.resident is not None
        for number, episode in enumerate(task["video_episodes"]):
            fragment_id = fingerprint({"contract": "video-fragment", "file_unit": task["unit_id"],
                                       "episode": episode})
            manifest_key = f"_video_fragments/{fragment_id}.json"
            prefix = f"fragments/{number:08d}"
            with FileLock(str(locks / fragment_id)):
                try:
                    manifest = self.destination.read_json(manifest_key)
                except FileNotFoundError:
                    manifest = None
                if manifest is not None:
                    if manifest.get("file_unit") != task["unit_id"] or not manifest.get("artifacts"):
                        raise ValueError("Video fragment checkpoint has incompatible identity or no artifacts")
                    for item in manifest["artifacts"]:
                        reference = ObjectRef(**item["reference"])
                        if self.destination.stat(reference.key) != reference:
                            raise ValueError("Accepted video fragment changed before file completion")
                        relative = relative_key(item["artifact"]["path"])
                        self.destination.download(reference, destination / prefix / relative)
                    files = [item["artifact"] for item in manifest["artifacts"]]
                else:
                    segment = ArtifactWriter(destination / prefix)
                    work = {**task, "unit_id": fragment_id, "episodes": [episode], "video_selection": "selected",
                            "local_source": str(source)}
                    files = self.resident.request("annotate", work=work, output=str(segment.root))
                    if not isinstance(files, list) or not files or any(item.get("quality_status") != "passed" for item in files):
                        raise ValueError("Video fragment did not return validated artifacts")
                    saved = []
                    logical_paths: set[str] = set()
                    for item in files:
                        # Depth may infer a crossing episode, retaining only this file's output.
                        if item["metadata"].get("kind") == "depth_segment" and item["metadata"]["source_video"] != task["video_path"]:
                            continue
                        artifact = {**item, "path": relative_key(item["path"])}
                        local = segment.root / artifact["path"]
                        relative_key(artifact["logical_path"])
                        if artifact["logical_path"] in logical_paths:
                            raise ValueError("Duplicate video fragment target")
                        logical_paths.add(artifact["logical_path"])
                        if not local.resolve().is_relative_to(segment.root.resolve()) or not local.is_file():
                            raise ValueError("Invalid video fragment artifact path")
                        stored = self.destination.upload_unique(f"_units/{fragment_id}/{uuid4().hex}/{artifact['path']}", local)
                        saved.append({"artifact": artifact, "reference": {key: stored.get(key) for key in ("key", "etag", "size", "version_id")}})
                    if not saved:
                        raise ValueError("Video fragment produced no artifacts for the target file")
                    kinds = [item["artifact"]["metadata"]["kind"] for item in saved]
                    if sorted(kinds) != sorted(definition(task["node"]).fragment_kinds):
                        raise ValueError("Video fragment has missing or unexpected artifact kinds")
                    self.destination.write_json(manifest_key, {"file_unit": task["unit_id"], "artifacts": saved}, create=True)
                    files = [item["artifact"] for item in saved]
            self._progress(task, 'inference', completed_fragments=number + 1)
            artifacts.extend({**item, "path": f"{prefix}/{item['path']}"} for item in files)
        return artifacts

    def _progress(self, task: dict[str, Any], stage: str, *, completed_fragments: int = 0) -> None:
        """Persist real stage/fragment progress, separately from process liveness."""
        self.destination.write_json(f"_activity/{task['unit_id']}.json", {
            'stage': stage, 'updated_at': time.time(), 'completed_fragments': completed_fragments,
        })

    def _annotate_video_spans(self, task: dict[str, Any], source_root: Path,
                              destination: Path) -> list[dict[str, Any]]:
        """Encode each physical span while keeping one episode-camera task."""
        assert self.resident is not None
        episode = task["episodes"][0]
        camera = task["camera"]
        artifacts = []
        videos = list(dict.fromkeys(span["path"] for span in episode["videos"][camera]))
        for index, video in enumerate(videos):
            spans = [span for span in episode["videos"][camera] if span["path"] == video]
            prefix = f"spans/{index:04d}"
            member = {**episode, "videos": {camera: spans}}
            files = self.resident.request("annotate", work={**task, "episodes": [member],
                "video_path": video, "local_source": str(source_root)}, output=str(destination / prefix))
            if not isinstance(files, list) or not files:
                raise ValueError(f"Video span produced no validated artifacts: {video}")
            for item in files:
                artifacts.append({**item, "path": f"{prefix}/{relative_key(item['path'])}"})
        return artifacts

    def _index(self, receipt: dict[str, Any]) -> None:
        """Make accepted units discoverable when later plans complete partial videos."""
        from dap.storage.objects import ConflictError

        from dap.outputs.paths import catalog_prefix

        prefix = catalog_prefix(receipt["node"], receipt["dataset_key"], self.config["output"].get("prefix_mapping", {}))
        key = f"{prefix}/accepted/{receipt['unit_id']}.json"
        try:
            self.destination.write_json(key, {"unit_id": receipt["unit_id"], "signature": receipt["signature"]}, create=True)
        except ConflictError:
            if self.destination.read_json(key) != {"unit_id": receipt["unit_id"], "signature": receipt["signature"]}:
                raise

    def close(self) -> None:
        """Release the model process before releasing its Ray resources."""
        if self.resident is not None:
            if self.node.get('max_in_flight_per_worker', 1) > 1:
                self.resident.terminate()
            else:
                self.resident.close()
            self.resident = None
