"""CPU assembly and metadata materialization for accepted annotation units."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.execution.plan import output_store, result_store, source_store
from dap.outputs.publication import Publisher, accepted
from dap.registry import definition, load
from dap.storage.objects import ConflictError, file_hash


def assemble_catalog(config: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    """Assemble this dataset on a CPU worker and publish a consistent snapshot."""
    destination = output_store(config)
    source = source_store(config, catalog["dataset_uri"])
    spec = definition(catalog["node"])
    publisher = Publisher(destination, catalog["node"], catalog["dataset_key"], catalog["signature"], destination=result_store(config), prefix_mapping=config["output"].get("prefix_mapping", {}),
                          delivery_workers=config["output"].get("delivery_workers", 1))
    receipts = []
    current, _ = publisher.current()
    expected = {unit for group in catalog.get('publication_groups', []) for unit in group}
    # Nodes that deliver group members early reassemble until the whole group is delivered.
    if not spec.publishes_partial_groups and expected and expected <= set(current['units']):
        try:
            delivered = destination.read_json(f'{publisher.prefix}/DELIVERED')
        except FileNotFoundError:
            delivered = {}
        if delivered.get('revision') == current['revision']:
            publisher.cleanup(current)
            return {'status': 'published', 'revision': current['revision'],
                    'published_units': len(current['units']), 'accepted_units': 0}
    for key in destination.list(f"{publisher.prefix}/accepted"):
        entry = destination.read_json(key)
        if entry["signature"] != catalog["signature"]:
            continue
        if not spec.publishes_partial_groups and entry['unit_id'] in current['units']:
            continue
        receipt = accepted(destination, entry["unit_id"], catalog["signature"])
        assert receipt is not None
        receipts.append(receipt)
    if not spec.file_planner:
        # File-group nodes wait inside their own publisher; others publish complete groups only.
        from dap.execution.grouping import ready_receipts

        receipts = ready_receipts(catalog, receipts, set(current['units']))
    if not receipts:
        if current['units']:
            publisher.publish(current['units'], lambda parent: {})
            return {'status': 'published', 'revision': current['revision'],
                    'published_units': len(current['units']), 'accepted_units': 0}
        return {"status": "computed_only", "published_units": 0}
    scratch = Path(config["environment"]["scratch"]["directory"])
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="assembly-", dir=scratch) as temporary:
        root = Path(temporary)
        if spec.publisher:
            return load(spec.publisher).publish(source, destination, publisher, catalog, receipts, root, config)
        if any(artifact["metadata"]["kind"] in {"parquet_part", "subtasks"} for receipt in receipts for artifact in receipt["artifacts"]):
            from dap.outputs.tabular import assemble_tables

            return assemble_tables(source, destination, publisher, catalog, receipts, root)
        return _publish_videos(source, destination, publisher, catalog, receipts, root, current, config)


def _publish_videos(source, destination, publisher: Publisher, catalog: dict[str, Any], receipts: list[dict[str, Any]],
                    root: Path, current: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Assemble whole-video outputs and materialize the dataset metadata they need."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = definition(catalog["node"])
    if spec.video_assembly:
        videos, selected = load(spec.video_assembly)(destination, catalog, receipts, root, current["files"])
    else:
        from dap.outputs.videos import assemble_videos

        videos = assemble_videos(destination, receipts, root, current["files"])
        selected = receipts
    if not selected:
        return {"status": "computed_only", "accepted_units": len(receipts), "published_units": 0}
    if any(receipt.get("kind") == "video_file" for receipt in selected):
        from dap.outputs.videos import finalize_physical_videos, source_video_sidecars

        videos = {**{key: artifact for key, artifact in current["files"].items()
                     if artifact["metadata"]["kind"] in {"video", "selection_report", "normal_report"}}, **videos}
        videos = finalize_physical_videos(destination, selected, videos, root)
        videos.update(source_video_sidecars(source, destination, selected, root))
    namespace = f"{catalog['node']}/{catalog['dataset_key']}"
    node = next(item for item in config["nodes"] if item["id"] == catalog["node_id"])
    coverage: dict[str, set[int]] = {}
    for receipt in selected:
        coverage.setdefault(receipt["camera"], set()).update(receipt["episodes"])

    def assemble(parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Merge current coverage with a newly read parent on every CAS attempt."""
        # A concurrent publisher may have accepted more units since our first scan.
        parent_receipts = [accepted(destination, unit, catalog["signature"], should_verify_artifacts=False)
                           for unit in parent["units"]]
        merged_coverage = {camera: set(values) for camera, values in coverage.items()}
        for receipt in parent_receipts:
            assert receipt is not None
            merged_coverage.setdefault(receipt["camera"], set()).update(receipt["episodes"])
        changed = {path: artifact for path, artifact in videos.items() if path not in parent["files"]}
        for path, artifact in videos.items():
            old = parent["files"].get(path)
            # A deterministic unit winner may have been reassembled with different container metadata.
            if old and old["sha256"] != artifact["sha256"] and not spec.tolerates_reassembly:
                raise ConflictError(f"Incremental annotation would replace existing output: {path}")
        published = {**parent["files"], **videos}
        if spec.catalog_report:
            changed.update(load(spec.catalog_report)(destination, published, namespace, catalog["dataset_uri"], root))
            return changed
        from dap.lerobot.reader import INDEX_COLUMNS
        from dap.media.row_mapping import preserved_columns

        info = copy.deepcopy(catalog["layout"]["info"])
        carried = (*INDEX_COLUMNS, *preserved_columns(config["source"].get("row_mapping")))
        info["features"] = {key: value for key, value in info["features"].items() if key in carried}
        load(spec.video_info)(info, {"catalog": catalog, "params": {**spec.defaults, **node["params"]},
                                    "coverage": merged_coverage,
                                    "published": published, "videos": videos, "namespace": namespace,
                                    "destination": destination, "parent": parent})
        materialized: dict[str, Path] = {}
        info_path = root / "meta/info.json"
        info_path.parent.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2))
        materialized[f"{namespace}/meta/info.json"] = info_path
        for key, reference in catalog["metadata_files"].items():
            if key == "meta/info.json":
                continue
            if spec.metadata_prefixes and not key.startswith(spec.metadata_prefixes):
                continue
            source.download(ObjectRef(**reference), root / "source" / key)
            table = pq.ParquetFile(root / "source" / key).read()
            if key.startswith("meta/episodes/"):
                for camera, episode_ids in merged_coverage.items():
                    feature = spec.feature_key(camera)
                    if spec.episode_metadata == "selected_columns":
                        from dap.outputs.video_metadata import selected_video_columns

                        table = selected_video_columns(table, camera, feature, episode_ids, published, info["fps"])
                        continue
                    for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp", "spans"):
                        old_name = f"videos/{camera}/{suffix}"
                        if old_name not in table.column_names:
                            continue
                        column = table[old_name]
                        # Episodes without published video keep null pointers.
                        values = [value if episode in episode_ids else None
                                  for episode, value in zip(table["episode_index"].to_pylist(), column.to_pylist())]
                        table = table.append_column(f"videos/{feature}/{suffix}", pa.array(values, type=column.type))
            path = root / "published" / key
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path, compression="zstd")
            materialized[f"{namespace}/{key}"] = path
        if spec.publishes_index_tables:
            from dap.outputs.metadata import add_huggingface_metadata

            data_paths = {span["path"] for receipt in [*selected, *parent_receipts]
                          for episode in receipt["episode_mappings"] for span in episode["data_spans"]}
            data_paths.update(catalog["index_files"])
            for key in sorted(data_paths):
                versions = [receipt["source_versions"][key] for receipt in [*selected, *parent_receipts]
                            if key in receipt["source_versions"]]
                if key in catalog["index_files"]:
                    versions = [catalog["index_files"][key], *versions]
                if not versions or any(item != versions[0] for item in versions):
                    raise ConflictError(f"No consistent pinned source for {key}")
                source.download(ObjectRef(**versions[0]), root / "source" / key)
                parquet = pq.ParquetFile(root / "source" / key)
                names = [name for name in preserved_columns(config["source"].get("row_mapping"))
                         if name in parquet.schema_arrow.names]
                table = parquet.read(columns=[*INDEX_COLUMNS, *names])
                path = root / "published" / key
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(add_huggingface_metadata(table), path, compression="zstd")
                materialized[f"{namespace}/{key}"] = path
        for logical, path in materialized.items():
            previous = parent["files"].get(logical)
            if previous and previous["sha256"] == file_hash(path):
                continue
            obj = destination.upload_unique(f"_objects/{uuid4().hex}/{path.name}", path)
            changed[logical] = {**obj, "logical_path": logical, "metadata": {"kind": "metadata"}}
        return changed

    result = publisher.publish([receipt["unit_id"] for receipt in selected], assemble)
    return {"status": "published", "revision": result["revision"], "published_units": len(result["units"]),
            "accepted_units": len(receipts)}
