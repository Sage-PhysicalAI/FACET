"""Recoverable CPU ReID and file assembly for independent camera inference."""

from __future__ import annotations

import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from dap.contracts import ArtifactWriter, ObjectRef, fingerprint, relative_key
from dap.outputs.publication import Publisher, accept, accepted
from dap.storage.objects import ObjectStore
from dap.storage.local_artifacts import LocalArtifactStore


def cleanup_group(store: LocalArtifactStore, publisher: Publisher,
                  group: dict[str, Any], result: dict[str, Any]) -> None:
    """Delete accepted mask/Parquet bytes after durable complete publication."""
    cleanup_key = f"_cleaned/{group['unit_id']}.json"
    try:
        cleanup = store.read_json(cleanup_key)
    except FileNotFoundError:
        cleanup = None
    if cleanup is not None:
        if cleanup != {"signature": result["signature"], "status": "cleaned"}:
            raise ValueError("Incompatible instance cleanup marker")
        return
    manifest, _ = publisher.current()
    delivered = store.read_json(f"{publisher.prefix}/DELIVERED")
    if delivered["revision"] != manifest["revision"] or not set(group["members"]) <= set(manifest["units"]):
        raise ValueError("Cannot clean up an unpublished instance file group")
    native = {}
    for artifact in result["artifacts"]:
        if artifact["metadata"]["kind"] == "parquet":
            journal = store.read_json(f"{publisher.prefix}/delivered/{fingerprint(artifact['logical_path'])}.json")
            if journal["sha256"] != artifact["sha256"]:
                raise ValueError("Cleanup delivery checksum differs from accepted file")
            native[artifact["logical_path"]] = ObjectRef(**journal["reference"])
    references = list(native.values())
    for reference in references:
        store.acknowledge_publication(reference)
    unit_ids = [group["unit_id"], *group["members"], *[
        fingerprint({"contract": "instance_segmentation-prepared-camera", "unit_id": unit})
        for unit in group["members"]]]
    for unit in unit_ids:
        receipt = store.read_json(f"_accepted/{unit}.json")
        for artifact in receipt["artifacts"]:
            if artifact["metadata"]["kind"] in {"parquet", "parquet_part"}:
                store.release(artifact, references, native=native.get(artifact["logical_path"])
                              if unit == group["unit_id"] else None)
    store.write_json(cleanup_key, {"signature": result["signature"], "status": "cleaned"})
    logger.info("Instance local cache cleaned dataset={} group={} cameras={}",
                result["dataset_key"], group["unit_id"], len(group["members"]))


def prepared_unit_id(unit_id: str) -> str:
    """Return the unit id of the CPU-prepared ReID/QC result of one camera receipt."""
    return fingerprint({"contract": "instance_segmentation-prepared-camera", "unit_id": unit_id})


def _download_parts(store: ObjectStore, receipt: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    """Materialize pinned inference or prepared artifacts under unique paths."""
    parts = []
    for index, artifact in enumerate(receipt["artifacts"]):
        path = f"parts/{index:06d}"
        store.download(ObjectRef(**{key: artifact.get(key) for key in ("key", "etag", "size", "version_id")}), root / path)
        parts.append({"path": path, "logical_path": artifact["logical_path"],
                      "metadata": artifact["metadata"], "quality_status": "passed"})
    return parts


def _accept_artifacts(store: ObjectStore, receipt: dict[str, Any], files: list[dict[str, Any]],
                      root: Path) -> dict[str, Any]:
    """Persist a complete CPU result before recording its immutable winner."""
    artifacts = []
    attempt = uuid4().hex
    for item in files:
        uploaded = store.upload_unique(f"_units/{receipt['unit_id']}/{attempt}/{item['path']}",
                                       root / relative_key(item["path"]))
        artifacts.append({**uploaded, "logical_path": item["logical_path"], "metadata": item["metadata"]})
    return accept(store, {**receipt, "artifacts": artifacts})


def _prepare_camera(config: dict[str, Any], catalog: dict[str, Any], receipt: dict[str, Any],
                    scratch: Path) -> dict[str, Any]:
    """Run one independent ReID/QC attempt in a spawned CPU process and checkpoint it."""
    from dap.execution.plan import source_store, output_store
    from dap.annotations.instance_segmentation.file_output import prepare_episode
    from dap.storage.episode import prepare_episode_inputs

    source = source_store(config, catalog['dataset_uri'])
    destination = output_store(config)
    prepared_id = prepared_unit_id(receipt['unit_id'])
    with tempfile.TemporaryDirectory(prefix='camera-', dir=scratch) as temporary:
        root = Path(temporary)
        parts = _download_parts(destination, receipt, root)
        source_root = root / 'source'
        for name in ('frames', 'algorithm'):
            (root / name).mkdir()
        work = {**receipt, 'dataset_uri': catalog['dataset_uri'], 'info': catalog['layout']['info'],
                'episode_metadata': receipt.get('episode_metadata', catalog.get('episode_metadata', {})),
                'episodes': receipt['episode_mappings'], 'local_source': str(source_root)}
        with prepare_episode_inputs(source, {**work, 'files': receipt['source_versions']}, source_root):
            files = prepare_episode(work, ArtifactWriter(root), parts)
        return _accept_artifacts(destination, {**receipt, 'unit_id': prepared_id}, files, root)


def _merge_camera_group(source: ObjectStore, destination: ObjectStore, catalog: dict[str, Any], group: dict[str, Any],
                        members: list[dict[str, Any]], scratch: Path) -> dict[str, Any]:
    """Assemble and accept the complete output files of one group from its prepared cameras."""
    from dap.annotations.instance_segmentation.file_output import finish_files

    versions = {}
    episodes = {}
    for member in members:
        for key, ref in member["source_versions"].items():
            if key in versions and versions[key] != ref:
                raise ValueError(f"Inconsistent pinned instance source: {key}")
            versions[key] = ref
        for episode in member["episode_mappings"]:
            episodes[episode["episode_index"]] = episode
    with tempfile.TemporaryDirectory(prefix="file-", dir=scratch) as temporary:
        root = Path(temporary)
        artifacts = []
        for index, member in enumerate(members):
            prefix = f"cameras/{index:06d}"
            artifacts.extend({**item, "path": f"{prefix}/{item['path']}"}
                             for item in _download_parts(destination, member, root / prefix))
        source_root = root / "source"
        for path in group["data_paths"]:
            source.download(ObjectRef(**versions[path]), source_root / relative_key(path))
        work = {**members[0], "dataset_uri": catalog["dataset_uri"],
                "cameras": group["cameras"], "data_paths": group["data_paths"],
                "episodes": sorted(episodes.values(), key=lambda episode: episode["first_index"]),
                "local_source": str(source_root)}
        files = finish_files(work, ArtifactWriter(root), artifacts)
        return _accept_artifacts(destination, {**members[0], **group, "status": "accepted",
            "camera": None, "episode_mappings": work["episodes"], "source_versions": versions,
            "work_contract": "instance_segmentation-file",
            "publication_units": [*group["members"], *group.get("episode_units", [])]}, files, root)


def publish_cameras(source: ObjectStore, destination: ObjectStore, publisher: Publisher,
                    catalog: dict[str, Any], receipts: list[dict[str, Any]], scratch: Path, *,
                    config: dict[str, Any]) -> dict[str, Any]:
    """Run CPU-only postprocessing once and publish only complete file groups.

    Native receipts prove inference completion. Prepared receipts additionally
    prove ReID/QC completion. Neither proves final file publication.
    """
    from dap.annotations.instance_segmentation.publication import publish_files

    expected = {member: group for group in catalog["file_groups"] for member in group["members"]}
    episode_versions: dict[int, set[str | None]] = {}
    for receipt in receipts:
        if receipt["unit_id"] not in expected:
            continue
        episode = receipt["episode_mappings"][0]["episode_index"]
        origin = receipt.get("code_revision")
        episode_versions.setdefault(episode, set()).add(origin)
    if any(len(versions) != 1 or None in versions for versions in episode_versions.values()):
        raise ValueError("Cannot publish mixed code versions within an instance episode")
    completed_groups = {}
    if isinstance(destination, LocalArtifactStore):
        for group in catalog["file_groups"]:
            result = accepted(destination, group["unit_id"], catalog["signature"])
            if result is not None:
                completed_groups[group["unit_id"]] = result
    prepared = {}
    pending = []
    for receipt in receipts:
        group = expected.get(receipt["unit_id"])
        if group is None:
            continue
        if (receipt.get("work_contract") != "instance_segmentation-episode-camera"
                or receipt.get("file_group_id") != group["unit_id"]
                or len(receipt["episode_mappings"]) != 1 or receipt["cameras"] != [receipt["camera"]]):
            raise ValueError("Incompatible instance camera receipt")
        if group["unit_id"] in completed_groups:
            continue
        result = accepted(destination, prepared_unit_id(receipt["unit_id"]), catalog["signature"])
        if result is None:
            pending.append(receipt)
        else:
            prepared[receipt["unit_id"]] = result

    if pending:
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context('spawn')) as pool:
            futures = {pool.submit(_prepare_camera, config, catalog, receipt, scratch): receipt for receipt in pending}
            for future in as_completed(futures):
                receipt = futures[future]
                prepared[receipt['unit_id']] = future.result()
                logger.info('Instance CPU camera complete dataset={} episode={} camera={}',
                            catalog['dataset_key'], receipt['episode_mappings'][0]['episode_index'], receipt['camera'])

    ready = []
    for group in catalog["file_groups"]:
        if group["unit_id"] in completed_groups:
            ready.append(completed_groups[group["unit_id"]])
            continue
        if any(accepted(destination, unit, catalog["signature"]) is None
               for unit in group.get("episode_units", [])):
            continue
        if not set(group["members"]) <= prepared.keys():
            continue
        result = accepted(destination, group["unit_id"], catalog["signature"])
        if result is None:
            result = _merge_camera_group(source, destination, catalog, group,
                                         [prepared[unit] for unit in group["members"]], scratch)
        ready.append(result)
    if not ready:
        return {"status": "computed_only", "accepted_units": len(prepared), "published_units": 0}
    publication = publish_files(source, destination, publisher, catalog, ready, scratch)
    if isinstance(destination, LocalArtifactStore):
        groups = {group["unit_id"]: group for group in catalog["file_groups"]}
        for result in ready:
            cleanup_group(destination, publisher, groups[result["unit_id"]], result)
    return publication
