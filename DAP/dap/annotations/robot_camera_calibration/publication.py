"""Publish immutable worker-completed calibration files and episode diagnostics."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.annotations.robot_camera_calibration.quality import qa_report
from dap.annotations.robot_camera_calibration.schema import OUTPUT_DIRECTORIES
from dap.contracts import ArtifactWriter, ObjectRef, canonical_json
from dap.lerobot.reader import INDEX_COLUMNS
from dap.media.row_mapping import preserved_columns
from dap.outputs.publication import Publisher, accept, accepted
from dap.registry import camera_feature_key
from dap.storage.objects import ConflictError, ObjectStore


def assemble_episode_files(source: ObjectStore, destination: ObjectStore, catalog: dict[str, Any],
                           receipts: list[dict[str, Any]], scratch: Path) -> list[dict[str, Any]]:
    """Durably assemble paired files only when all selected episodes are accepted.

    Previously assembled groups are reused after publication failures. Episode
    parts remain independently accepted, so a missing member never reruns others.
    """
    from dap.annotations.robot_camera_calibration.file_output import finish_file

    expected = {member: group for group in catalog["file_groups"] for member in group["members"]}
    by_unit = {}
    for receipt in receipts:
        group = expected.get(receipt["unit_id"])
        if group is None:
            continue
        if (receipt.get("work_contract") != "robot_camera_calibration-episode"
                or receipt.get("file_group_id") != group["unit_id"]
                or receipt["data_path"] != group["data_path"] or len(receipt["episode_mappings"]) != 1):
            raise ValueError("Incompatible calibration episode receipt")
        by_unit[receipt["unit_id"]] = receipt
    ready = []
    for group in catalog["file_groups"]:
        if not set(group["members"]) <= by_unit.keys():
            continue
        result = accepted(destination, group["unit_id"], catalog["signature"])
        if result is None:
            members = [by_unit[unit] for unit in group["members"]]
            versions = {}
            episodes = []
            for member in members:
                for key, reference in member["source_versions"].items():
                    if key in versions and versions[key] != reference:
                        raise ValueError(f"Inconsistent pinned calibration input: {key}")
                    versions[key] = reference
                episodes.extend(member["episode_mappings"])
            if sorted(episode["episode_index"] for episode in episodes) != sorted(group["episodes"]):
                raise ValueError("Calibration group episode coverage differs from plan")
            with tempfile.TemporaryDirectory(prefix="calibration-file-", dir=scratch) as temporary:
                root = Path(temporary)
                parts = []
                for member_index, member in enumerate(members):
                    for artifact_index, artifact in enumerate(member["artifacts"]):
                        path = root / f"parts/{member_index:06d}/{artifact_index:06d}"
                        destination.download(ObjectRef(**{key: artifact.get(key)
                            for key in ("key", "etag", "size", "version_id")}), path)
                        parts.append({"path": path.relative_to(root).as_posix(),
                                      "logical_path": artifact["logical_path"], "metadata": artifact["metadata"],
                                      "quality_status": "passed"})
                source_root = root / "source"
                source.download(ObjectRef(**versions[group["data_path"]]), source_root / group["data_path"])
                work = {**members[0], "episodes": sorted(episodes, key=lambda episode: episode["first_index"]),
                        "local_source": str(source_root)}
                files = finish_file(work, ArtifactWriter(root), parts)
                artifacts = []
                attempt = uuid4().hex
                for item in files:
                    uploaded = destination.upload_unique(f"_units/{group['unit_id']}/{attempt}/{item['path']}",
                                                         root / item["path"])
                    artifacts.append({**uploaded, "logical_path": item["logical_path"], "metadata": item["metadata"]})
                result = accept(destination, {**members[0], "unit_id": group["unit_id"],
                    "episodes": group["episodes"], "episode_mappings": work["episodes"],
                    "source_versions": versions, "artifacts": artifacts,
                    "work_contract": "robot_camera_calibration-file", "publication_units": group["members"],
                    "episode_quality": {str(member["episodes"][0]): any(
                        artifact["metadata"].get("quality", {}).get("passed", False)
                        for artifact in member["artifacts"]) for member in members}})
        ready.append(result)
    return ready


def publish(source: ObjectStore, destination: ObjectStore, publisher: Publisher, catalog: dict[str, Any],
            receipts: list[dict[str, Any]], scratch: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Commit the node's file layout: paired files are assembled once every member is accepted."""
    if catalog.get("file_groups"):
        receipts = assemble_episode_files(source, destination, catalog, receipts, scratch)
        if not receipts:
            return {"status": "computed_only", "published_units": 0}
    return publish_files(destination, publisher, catalog, receipts, scratch)


def describe_annotation(annotation: dict[str, Any], namespace: str, coverage: dict[str, set[int]],
                        qualities: dict[str, Any]) -> None:
    """Describe one calibration table and the episodes it covers."""
    kind = next(name for name, directory in OUTPUT_DIRECTORIES.items() if directory == namespace)
    annotation.update(output_kind=kind,
                      coverage={camera_feature_key(camera, kind): sorted(values)
                                for camera, values in coverage.items()},
                      quality_by_episode=qualities,
                      partial_dataset="source counts/indices retained; only touched shards materialized",
                      source_metadata="not copied; join meta/episodes and meta/tasks.parquet from source_dataset")


def publish_files(destination: ObjectStore, publisher: Publisher, catalog: dict[str, Any],
                  receipts: list[dict[str, Any]], scratch: Path) -> dict[str, Any]:
    """Reject competing file selections and combine only small feature metadata."""
    def assemble(parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Commit both namespaces and diagnostics together without reading features."""
        changed = {}
        owners: dict[str, str] = {}
        infos: dict[str, dict[str, Any]] = {}
        for receipt in receipts:
            if receipt.get("work_contract") != "robot_camera_calibration-file":
                raise ValueError("Calibration publication requires file-level receipts")
            expected = {f"{namespace}/{catalog['dataset_key']}/{receipt['data_path']}"
                        for namespace in OUTPUT_DIRECTORIES.values()}
            actual = {item["logical_path"] for item in receipt["artifacts"] if item["metadata"]["kind"] == "parquet"}
            if expected != actual:
                raise ValueError("Calibration receipt must contain both complete files")
            for artifact in receipt["artifacts"]:
                logical = artifact["logical_path"]
                if logical in owners and owners[logical] != receipt["unit_id"]:
                    raise ConflictError(f"Different calibration selections target {logical}; use a new output root")
                owners[logical] = receipt["unit_id"]
                if set(receipt.get("publication_units", [receipt["unit_id"]])) <= set(parent["units"]):
                    continue
                if logical in parent["files"]:
                    raise ConflictError(f"Calibration output already published: {logical}; use a new output root")
                kind = artifact["metadata"]["kind"]
                if kind not in {"parquet", "diagnostic"}:
                    raise ValueError("Calibration publication rejects temporary parts")
                changed[logical] = artifact
                if kind != "parquet":
                    continue
                if artifact["metadata"].get("work_contract") != "robot_camera_calibration-file":
                    raise ValueError("Calibration artifact lacks complete file contract")
                namespace = logical.split("/", 1)[0]
                info_path = f"{namespace}/{catalog['dataset_key']}/meta/info.json"
                if namespace not in infos:
                    if info_path in parent["files"]:
                        infos[namespace] = json.loads(destination.read(parent["files"][info_path]["key"]))
                    else:
                        info = copy.deepcopy(catalog["layout"]["info"])
                        preserved = (*INDEX_COLUMNS, *preserved_columns(receipt.get("row_mapping")))
                        info["features"] = {key: value for key, value in info.get("features", {}).items() if key in preserved}
                        info["video_path"] = None
                        info["annotation"] = {"pipeline": catalog["node"], "schema_version": 1,
                            "source_dataset": catalog["dataset_uri"], "work_contract": "robot_camera_calibration-file",
                            "coverage": {}, "usable_coverage": {}}
                        infos[namespace] = info
                info = infos[namespace]
                info["annotation"].setdefault("inference_by_episode", {}).update({
                    str(episode): {"code_revision": receipt["code_revision"],
                                   "model_revision": receipt["params"]["model_revision"],
                                   "method": receipt["params"]["method"],
                                   "robot": receipt["params"].get("robot"),
                                   "row_mapping": (receipt.get("row_mapping") or {}).get("version")}
                    for episode in receipt["episodes"]})
                for name, feature in artifact["metadata"]["info"]["features"].items():
                    if name in info["features"] and info["features"][name] != feature:
                        raise ValueError("Calibration feature semantics changed between files")
                    info["features"][name] = feature
                info["annotation"].setdefault("quality_by_episode", {}).update(
                    artifact["metadata"].get("episode_quality", {}))
                for field in ("coverage", "usable_coverage"):
                    coverage = info["annotation"][field]
                    camera = receipt["camera"]
                    if field == "coverage":
                        episodes = receipt["episodes"]
                    elif "episode_quality" in receipt:
                        episodes = [episode for episode in receipt["episodes"]
                                    if receipt["episode_quality"].get(str(episode), False)]
                    else:
                        episodes = [episode["episode_index"] for episode in receipt["episode_mappings"]
                                    if any(item["metadata"].get("quality", {}).get("passed")
                                           and f"/episode_{episode['episode_index']:06d}/status.json" in item["logical_path"]
                                           for item in receipt["artifacts"])]
                    coverage[camera] = sorted(set(coverage.get(camera, [])) | set(episodes))
        for namespace, info in infos.items():
            for name, payload in (("info", info), ("qa", qa_report(info["annotation"]))):
                path = scratch / f"{namespace}-{name}.json"
                path.write_bytes(canonical_json(payload))
                value = destination.upload_unique(f"_objects/{uuid4().hex}/{name}.json", path)
                logical = f"{namespace}/{catalog['dataset_key']}/meta/{name}.json"
                changed[logical] = {**value, "logical_path": logical, "metadata": {"kind": "metadata"}}
        return changed

    units = [unit for receipt in receipts for unit in receipt.get("publication_units", [receipt["unit_id"]])]
    result = publisher.publish(units, assemble)
    return {"status": "published", "revision": result["revision"], "published_units": len(result["units"]),
            "accepted_units": len(units)}
