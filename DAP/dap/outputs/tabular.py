"""CPU assembly of episode and sampled-frame Parquet artifacts."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.lerobot.reader import INDEX_COLUMNS
from dap.outputs.parquet import merge_parts, verify_table
from dap.outputs.publication import Publisher, accepted
from dap.registry import definition, load
from dap.storage.objects import ConflictError, ObjectStore

DENSE_INFO_KEYS = {"codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks", "chunks_size",
                   "splits", "fps", "data_path"}


class _TableAssembly:
    """Assemble one catalog's changed tables and metadata against each fresh parent snapshot."""

    def __init__(self, source: ObjectStore, destination: ObjectStore, catalog: dict[str, Any],
                 receipts: list[dict[str, Any]], scratch: Path) -> None:
        self.source = source
        self.destination = destination
        self.catalog = catalog
        self.receipts = receipts
        self.scratch = scratch
        self.spec = definition(catalog["node"])
        self.changed: dict[str, dict[str, Any]] = {}

    def __call__(self, parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Preserve older rows/cameras while adding only newly accepted parts."""
        parts, leaves, self.changed = self._split_artifacts(parent)
        for logical, artifacts in leaves.items():
            self._merge_leaf(parent, logical, artifacts)
        infos: dict[str, dict[str, Any]] = {}
        for logical, artifacts in parts.items():
            self._merge_parts(parent, logical, artifacts, infos)
        all_receipts = self._all_receipts(parent)
        self._write_infos(parent, infos, *self._coverage(all_receipts))
        if self.spec.task_manifest:
            payload = self._task_manifest(all_receipts)
            for namespace in infos:
                self.save_metadata(f"{namespace}/{self.catalog['dataset_key']}/meta/task.json", payload)
        return self.changed

    def download(self, artifact: dict[str, Any]) -> Path:
        """Read immutable accepted or published objects with their recorded version."""
        path = self.scratch / "objects" / artifact["sha256"]
        if not path.exists():
            self.destination.download(ObjectRef(**{key: artifact.get(key) for key in ("key", "etag", "size", "version_id")}), path)
        return path

    def upload(self, path: Path, logical: str, metadata: dict[str, Any]) -> None:
        """Stage one assembled object under an immutable reference for this publication attempt."""
        obj = self.destination.upload_unique(f'_objects/{uuid4().hex}/{path.name}', path)
        self.changed[logical] = {**obj, 'logical_path': logical, 'metadata': metadata}

    def save_metadata(self, logical: str, payload: dict[str, Any]) -> None:
        """Stage immutable metadata for this publication attempt."""
        path = self.scratch / "metadata" / logical
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        self.upload(path, logical, {"kind": "metadata"})

    def _split_artifacts(self, parent: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
        """Group the artifacts of units new to this parent into parts, leaves and whole files."""
        parts: dict[str, list[dict[str, Any]]] = defaultdict(list)
        leaves: dict[str, list[dict[str, Any]]] = defaultdict(list)
        changed: dict[str, dict[str, Any]] = {}
        for receipt in self.receipts:
            if receipt["unit_id"] in parent["units"]:
                continue
            for artifact in receipt["artifacts"]:
                kind = artifact["metadata"]["kind"]
                if kind == "parquet_part":
                    parts[artifact["logical_path"]].append(artifact)
                elif kind == "subtasks":
                    leaves[artifact["logical_path"]].append(artifact)
                elif kind not in {"task", "audit"} and artifact["logical_path"] not in parent["files"]:
                    changed[artifact["logical_path"]] = artifact
        return parts, leaves, changed

    def _merge_leaf(self, parent: dict[str, Any], logical: str, artifacts: list[dict[str, Any]]) -> None:
        """Extend a shared output file that all selected episodes publish together."""
        if logical in parent['files']:
            raise ConflictError('Adding episodes would replace a published shared leaf; use a new output version')
        schema = artifacts[0]['metadata']['schema']
        output = self.scratch / 'tables' / logical
        load(self.spec.leaf_merge)([(self.download(artifact), artifact['metadata']['episode_index'],
                                    artifact['metadata']['episode_length']) for artifact in artifacts], output)
        self.upload(output, logical, {'kind': 'subtasks', 'schema': schema,
                                      'episodes': sorted(a['metadata']['episode_index'] for a in artifacts)})

    def _merge_parts(self, parent: dict[str, Any], logical: str, artifacts: list[dict[str, Any]],
                     infos: dict[str, dict[str, Any]]) -> None:
        """Align the new parts of one output file on its source rows and describe its features."""
        data_path = artifacts[0]["metadata"]["source_data"]
        reference = self.source.stat(data_path)
        # The source version was also pinned and verified by accepted receipts.
        for receipt in self.receipts:
            old = receipt["source_versions"].get(data_path)
            if old and (old["etag"], old["size"], old.get("version_id")) != (reference.etag, reference.size, reference.version_id):
                raise ValueError("Source changed before table assembly")
        source_path = self.scratch / "source" / data_path
        self.source.download(reference, source_path)
        output = self.scratch / "tables" / logical
        output.parent.mkdir(parents=True, exist_ok=True)
        merged = self._assemble_table(source_path, output, parent, logical, artifacts)
        self.upload(output, logical, {"kind": "parquet", "source_data": data_path})
        namespace = logical.split(f"/{self.catalog['dataset_key']}/", 1)[0]
        info_key = f"{namespace}/{self.catalog['dataset_key']}/meta/info.json"
        if namespace not in infos:
            infos[namespace] = self._initial_info(parent, info_key, artifacts)
        self._describe_features(merged, artifacts, infos[namespace])

    def _assemble_table(self, source_path: Path, output: Path, parent: dict[str, Any], logical: str,
                        artifacts: list[dict[str, Any]]) -> Any:
        """Merge the accepted parts with the parent revision; return the assembled feature columns."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.spec.table_layout != "sparse":
            original = pq.ParquetFile(source_path).read(columns=list(INDEX_COLUMNS))
            previous = pq.ParquetFile(self.download(parent["files"][logical])).read() if logical in parent["files"] else None
            tables = [pq.ParquetFile(self.download(artifact)).read() for artifact in artifacts]
            merged = merge_parts(original, previous, tables, dense=artifacts[0]["metadata"]["dense"])
            pq.write_table(merged, output, compression="zstd")
            verify_table(output, merged)
            return merged
        from dap.outputs.file_tables import assemble_file, split_sparse_file

        paths = [self.download(artifact) for artifact in artifacts]
        if logical in parent["files"]:
            paths = split_sparse_file(self.download(parent["files"][logical]), output.with_suffix('.parts')) + paths
        cameras = {artifact["metadata"]["camera"] for artifact in artifacts}
        assemble_file(source_path, output, paths, dense=False, max_cached_parts=max(1, len(cameras)))
        merged = pa.Table.from_batches([], schema=pq.ParquetFile(output).schema_arrow)
        load(self.spec.validate_output)(output)
        return merged

    def _initial_info(self, parent: dict[str, Any], info_key: str, artifacts: list[dict[str, Any]]) -> dict[str, Any]:
        """Start from the published info when extending a namespace, else from the part declarations."""
        if info_key in parent["files"]:
            return json.loads(self.download(parent["files"][info_key]).read_text())
        base = copy.deepcopy(artifacts[0]["metadata"].get("info", self.catalog["layout"]["info"]))
        if self.spec.table_layout == "sparse":
            return {**base, "features": {}}
        base = {key: value for key, value in base.items() if key in DENSE_INFO_KEYS}
        base["features"] = {key: value for key, value in self.catalog["layout"]["info"].get("features", {}).items()
                            if key in INDEX_COLUMNS}
        base["video_path"] = None
        return base

    def _declared_features(self, artifacts: list[dict[str, Any]]) -> dict[str, Any]:
        """Collect the feature descriptions the parts carry; one feature must be described one way."""
        declared = {}
        for artifact in artifacts:
            for name, feature in artifact["metadata"].get("info", {}).get("features", {}).items():
                if name in declared and declared[name] != feature:
                    raise ValueError(f"Conflicting feature metadata: {name}")
                declared[name] = feature
        return declared

    def _describe_features(self, merged: Any, artifacts: list[dict[str, Any]], info: dict[str, Any]) -> None:
        """Describe every feature column of an assembled file that the info does not list yet."""
        declared = self._declared_features(artifacts)
        for name in merged.column_names[len(INDEX_COLUMNS):]:
            if name in declared:
                info["features"][name] = declared[name]
            elif name not in info["features"]:
                info["features"][name] = (load(self.spec.default_feature)() if self.spec.default_feature
                                          else {"dtype": "list<struct>", "shape": [1]})

    def _all_receipts(self, parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Combine the units of this attempt with the parent's already published units."""
        all_receipts = {receipt["unit_id"]: receipt for receipt in self.receipts}
        for unit in parent["units"]:
            receipt = accepted(self.destination, unit, self.catalog["signature"], should_verify_artifacts=False)
            assert receipt is not None
            all_receipts[unit] = receipt
        return all_receipts

    @staticmethod
    def _coverage(all_receipts: dict[str, dict[str, Any]]) -> tuple[dict[str, set[int]], dict[str, Any]]:
        """Map each camera to its published episodes and each episode to its quality report."""
        coverage: dict[str, set[int]] = defaultdict(set)
        qualities = {}
        for receipt in all_receipts.values():
            coverage[receipt["camera"]].update(receipt["episodes"])
            reports = [artifact["metadata"]["quality"] for artifact in receipt["artifacts"] if "quality" in artifact["metadata"]]
            for report in reports:
                for episode in receipt["episodes"]:
                    qualities[str(episode)] = report
        return coverage, qualities

    def _write_infos(self, parent: dict[str, Any], infos: dict[str, dict[str, Any]], coverage: dict[str, set[int]],
                     qualities: dict[str, Any]) -> None:
        """Write each namespace's info.json and copy the source metadata the node publishes."""
        key = self.catalog['dataset_key']
        for namespace, info in infos.items():
            annotation = dict(source_dataset=self.catalog["dataset_uri"], pipeline=self.catalog["node"],
                              row_alignment=list(INDEX_COLUMNS), episode_isolation=True)
            if self.spec.annotation:
                load(self.spec.annotation)(annotation, namespace, coverage, qualities)
            elif self.spec.table_layout != "sparse":
                info["annotation"] = annotation
            if not self.spec.shared_leaf:
                self.save_metadata(f"{namespace}/{key}/meta/info.json", info)
            if self.spec.copies_source_metadata and not self.spec.shared_leaf:
                for path, reference in self.catalog["metadata_files"].items():
                    if path == "meta/info.json":
                        continue
                    local = self.scratch / "source" / path
                    self.source.download(ObjectRef(**reference), local)
                    self.upload(local, f"{namespace}/{key}/{path}", {"kind": "metadata"})

    def _task_manifest(self, all_receipts: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Collect the per-episode task prompts of every published unit."""
        tasks = []
        for receipt in all_receipts.values():
            for artifact in receipt["artifacts"]:
                if artifact["metadata"]["kind"] != "task":
                    continue
                value = json.loads(self.download(artifact).read_text())
                if len(value["video_spans"]) == 1:
                    span = value["video_spans"][0]
                    episode = next(ep for ep in receipt["episode_mappings"] if ep["episode_index"] == value["episode_index"])
                    value = dict(video=span["path"], episode_index=episode["episode_index"],
                                 row_start=episode["first_index"], row_stop=episode["first_index"] + episode["length"],
                                 frame_count=episode["length"], sam_prompts=value.get("sam_prompts", []))
                tasks.append(value)
        return {"schema": self.spec.task_manifest, "pipeline": self.catalog["node"],
                "source_dataset": self.catalog["dataset_uri"], "fps": self.catalog["layout"]["info"]["fps"],
                "episodes": sorted(tasks, key=lambda item: (item.get("camera", item.get("camera_key", "")), item["episode_index"]))}


def assemble_tables(source: ObjectStore, destination: ObjectStore, publisher: Publisher, catalog: dict[str, Any],
                    receipts: list[dict[str, Any]], scratch: Path) -> dict[str, Any]:
    """Build changed Parquet files and metadata against each fresh parent snapshot."""
    result = publisher.publish([receipt["unit_id"] for receipt in receipts],
                               _TableAssembly(source, destination, catalog, receipts, scratch))
    return {"status": "published", "revision": result["revision"], "published_units": len(result["units"]), "accepted_units": len(receipts)}
