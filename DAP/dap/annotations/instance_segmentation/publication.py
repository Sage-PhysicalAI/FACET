"""Publish complete instance files and small dataset metadata without rerunning ReID."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef, canonical_json, fingerprint
from dap.lerobot.reader import INDEX_COLUMNS
from dap.media.row_mapping import preserved_columns
from dap.outputs.paths import native_output_key
from dap.outputs.publication import Publisher
from dap.outputs.tabular import DENSE_INFO_KEYS
from dap.storage.local_artifacts import LocalArtifactStore
from dap.storage.objects import ConflictError, ObjectStore
from dap.registry import camera_feature_key, definition


def publish(source: ObjectStore, destination: ObjectStore, publisher: Publisher, catalog: dict[str, Any],
            receipts: list[dict[str, Any]], scratch: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Commit the node's file layout: camera parts first, complete files once a group is ready."""
    if catalog.get("file_groups"):
        from dap.annotations.instance_segmentation.camera_publication import publish_cameras

        return publish_cameras(source, destination, publisher, catalog, receipts, scratch, config=config)
    return publish_files(source, destination, publisher, catalog, receipts, scratch)


def describe_annotation(annotation: dict[str, Any], namespace: str, coverage: dict[str, set[int]],
                        qualities: dict[str, Any]) -> None:
    """Point readers of either instance table at the shared prompt metadata."""
    annotation["sam_prompt_metadata"] = "meta/task.json"


def _published_metadata(destination: LocalArtifactStore, publisher: Publisher, dataset_key: str) -> dict[str, Any]:
    """Read the delivered info.json and task.json that the next publication must extend."""
    previous = {}
    prefix = f"instance_segmentation/{dataset_key}/meta"
    for name in ("info.json", "task.json"):
        logical = f"{prefix}/{name}"
        key = native_output_key(logical, publisher.prefix_mapping)
        journal = f"{publisher.prefix}/delivered/{fingerprint(logical)}.json"
        delivery = destination.metadata_delivery(journal, key)
        if delivery is not None:
            data = destination.destination.read(key, ObjectRef(**delivery["reference"]))
            if hashlib.sha256(data).hexdigest() != delivery["sha256"]:
                raise ConflictError(f"Previous instance metadata checksum differs: {key}")
            previous[name] = json.loads(data)
    return previous


def publish_files(source: ObjectStore, destination: ObjectStore, publisher: Publisher,
                   catalog: dict[str, Any], receipts: list[dict[str, Any]], scratch: Path) -> dict[str, Any]:
    """Publish worker-completed files; immutable owners cannot replace older files."""

    def assemble(parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Combine coverage/prompts while preserving complete Parquet artifacts."""
        from dap.annotations.instance_segmentation.schema import feature_info

        changed = {}
        owners: dict[str, str] = {}
        coverage: dict[str, set[int]] = defaultdict(set)
        tasks = []
        namespaces = {"instance_segmentation"}
        previous = (_published_metadata(destination, publisher, catalog["dataset_key"])
                    if isinstance(destination, LocalArtifactStore) else {})
        if "info.json" in previous:
            annotation = previous["info.json"].get("annotation", {})
            if annotation.get("source_dataset") != catalog["dataset_uri"] or annotation.get("pipeline") != catalog["node"]:
                raise ValueError("Previous instance metadata identifies a different source or pipeline")
            for camera, episodes in annotation.get("coverage", {}).items():
                coverage[camera].update(episodes)
        if "task.json" in previous:
            payload = previous["task.json"]
            if (payload.get("schema") != "anno_sam_prompt_task"
                    or payload.get("source_dataset") != catalog["dataset_uri"] or payload.get("pipeline") != catalog["node"]):
                raise ValueError("Previous instance prompts identify a different source, pipeline or schema")
            tasks.extend(payload["episodes"])
        for receipt in receipts:
            if receipt.get("work_contract") != "instance_segmentation-file":
                raise ValueError("Instance publication requires new file-level receipts")
            with_reid = bool(receipt["params"].get("reid", True))
            if with_reid:
                namespaces.add("instance_segmentation_reid")
            for camera in receipt["cameras"]:
                coverage[camera].update(receipt["episodes"])
            expected = {f"{namespace}/{catalog['dataset_key']}/{path}"
                        for namespace in (["instance_segmentation", "instance_segmentation_reid"]
                                          if with_reid else ["instance_segmentation"])
                        for path in receipt["data_paths"]}
            actual = {item["logical_path"] for item in receipt["artifacts"] if item["metadata"]["kind"] == "parquet"}
            if actual != expected:
                raise ValueError("Instance receipt lacks complete native/ReID files")
            for artifact in receipt["artifacts"]:
                logical = artifact["logical_path"]
                if logical in owners and owners[logical] != receipt["unit_id"]:
                    raise ConflictError(f"Different instance selections target the same output; use a new output root: {logical}")
                owners[logical] = receipt["unit_id"]
                if artifact["metadata"]["kind"] == "task":
                    reference = ObjectRef(**{name: artifact.get(name) for name in ("key", "etag", "size", "version_id")})
                    tasks.append(json.loads(destination.read(reference.key, reference)))
                if set(receipt.get("publication_units", [receipt["unit_id"]])) <= set(parent["units"]):
                    continue
                if logical in parent["files"]:
                    raise ConflictError(f"Instance output already published; use a new output root: {logical}")
                if artifact["metadata"]["kind"] not in {"parquet", "task", "reid_audit"}:
                    raise ValueError("Instance publication cannot accept temporary parts")
                changed[logical] = artifact

        if isinstance(destination, LocalArtifactStore):
            tasks_by_camera = {(item["camera"], item["episode_index"]): item for item in tasks}
            tasks = list(tasks_by_camera.values())

        def save(logical: str, payload: dict[str, Any]) -> None:
            """Stage only small metadata under immutable recovery references."""
            path = scratch / logical
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(canonical_json(payload))
            value = destination.upload_unique(f"_objects/{uuid4().hex}/{path.name}", path)
            changed[logical] = {**value, "logical_path": logical, "metadata": {"kind": "metadata"}}

        mapping = catalog.get("row_mapping")
        carried = preserved_columns(mapping)
        for namespace in sorted(namespaces):
            prefix = f"{namespace}/{catalog['dataset_key']}"
            source_info = catalog["layout"]["info"]
            info = {key: value for key, value in source_info.items() if key in DENSE_INFO_KEYS}
            info["features"] = {key: value for key, value in source_info.get("features", {}).items() if key in (*INDEX_COLUMNS, *carried)}
            for camera in coverage:
                info["features"][camera_feature_key(camera, "instance_segmentation")] = feature_info()
            info["video_path"] = None
            info["annotation"] = {"source_dataset": catalog["dataset_uri"], "pipeline": catalog["node"],
                "row_alignment": list(INDEX_COLUMNS), "episode_isolation": True, "work_contract": "instance_segmentation-file",
                "sam_prompt_metadata": "meta/task.json", "coverage": {camera: sorted(values) for camera, values in coverage.items()}}
            if mapping:
                info["annotation"]["row_mapping"] = mapping["version"]
                info["annotation"]["validity"] = "payload retained on invalid rows; usable only where every declared validity flag is true"
            if namespace.endswith("reid"):
                info["annotation"]["instance_reid"] = {"method": "episode_local_hard_constrained_reid",
                    "identity_scope": "(episode_index, camera, track_id)", "audit_schema_version": 1,
                    "audit_directory": "meta/reid", "validation_directory": "meta/reid_validation"}
            save(f"{prefix}/meta/info.json", info)
            save(f"{prefix}/meta/task.json", {"schema": definition(catalog["node"]).task_manifest, "pipeline": catalog["node"],
                 "source_dataset": catalog["dataset_uri"], "fps": catalog["layout"]["info"]["fps"],
                 "episodes": sorted(tasks, key=lambda item: (item["camera"], item["episode_index"]))})
            for key, reference in catalog["metadata_files"].items():
                logical = f"{prefix}/{key}"
                if key == "meta/info.json" or logical in parent["files"]:
                    continue
                local = scratch / logical
                local.parent.mkdir(parents=True, exist_ok=True)
                source.download(ObjectRef(**reference), local)
                value = destination.upload_unique(f"_objects/{uuid4().hex}/{local.name}", local)
                changed[logical] = {**value, "logical_path": logical, "metadata": {"kind": "metadata"}}
        return changed

    result = publisher.publish([unit for receipt in receipts
                                for unit in receipt.get("publication_units", [receipt["unit_id"]])], assemble)
    return {"status": "published", "revision": result["revision"], "published_units": len(result["units"]),
            "accepted_units": len(receipts)}
