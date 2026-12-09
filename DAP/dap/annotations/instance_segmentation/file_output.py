"""Episode-local ReID and bounded final files under exclusive worker ownership."""

from __future__ import annotations

from itertools import zip_longest
import json
from pathlib import Path
import shutil
from typing import Any

from dap.contracts import ArtifactWriter, canonical_json, relative_key
from dap.lerobot.reader import INDEX_COLUMNS
from dap.media.row_mapping import preserved_columns
from dap.registry import camera_feature_key


def prepare_episode(work: dict[str, Any], output: ArtifactWriter,
                    artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run ReID once over complete episode context and stage bounded camera parts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dap.annotations.instance_segmentation.reid import merge_episode_tracks, validate

    if work.get("row_mapping"):
        from dap.annotations.instance_segmentation.row_projection import prepare_episode as prepare_projected

        return prepare_projected(work, output, artifacts)
    episode = work["episodes"][0]
    parts = [item for item in artifacts if item["metadata"]["kind"] == "parquet_part"]
    tasks = [item for item in artifacts if item["metadata"]["kind"] == "task"]
    if len(parts) != len(episode["data_spans"]) or len(tasks) != 1:
        raise ValueError("Instance episode produced incomplete parts or prompt metadata")
    for part, span in zip(parts, episode["data_spans"], strict=True):
        if part["metadata"]["source_data"] != span["path"] or part["quality_status"] != "passed":
            raise ValueError("Instance episode part does not match its source span")
    original = pa.concat_tables([pq.ParquetFile(output.root / relative_key(item["path"])).read() for item in parts])
    if original.num_rows != episode["length"]:
        raise ValueError("Instance episode coverage is incomplete")
    feature = camera_feature_key(work["camera"], "instance_segmentation")
    task = tasks[0]
    payload = json.loads((output.root / task["path"]).read_text())
    payload.update(data_spans=episode["data_spans"], source_dataset=work["dataset_uri"])
    output.path(task["path"]).write_bytes(canonical_json(payload))
    result = [task]
    tables = {"instance_segmentation": original}
    if work["params"].get("reid", True):
        context = output.root / "reid-context"
        source_file = context / "native/data/chunk-000/file-000.parquet"
        source_file.parent.mkdir(parents=True)
        pq.write_table(original, source_file, compression="zstd")
        spans_file = context / "spans.json"
        spans_file.write_bytes(canonical_json({"root": work["local_source"], "spans": episode["videos"][work["camera"]]}))
        video = Path(work["local_source"]) / episode["videos"][work["camera"]][0]["path"]
        task_file = context / "task.json"
        task_file.write_bytes(canonical_json({"episodes": [{"episode_index": episode["episode_index"],
            "video": str(video), "row_start": episode["first_index"], "frame_count": episode["length"]}]}))
        derived = context / "derived"
        audit = output.path("audit/reid.json")
        report = output.path("audit/reid_validation.json")
        derived_file = derived / "data/chunk-000/file-000.parquet"
        try:
            has_tracks = any(original[feature].to_pylist())
            if has_tracks:
                merge_episode_tracks.main(["--input-parquet", str(source_file), "--column", feature,
                    "--video", str(video), "--frame-spans", str(spans_file), "--task-json", str(task_file),
                    "--output-dataset", str(derived), "--audit-json", str(audit),
                    "--episodes", str(episode["episode_index"])])
            else:
                derived_file.parent.mkdir(parents=True)
                pq.write_table(original, derived_file, compression="zstd")
                audit.write_bytes(canonical_json({"status": "passed", "counts": {"input_tracks": 0, "output_tracks": 0},
                                                   "empty_detections": True}))
            try:
                validate.main(["--source-parquet", str(source_file), "--output-parquet", str(derived_file),
                    "--column", feature, "--episodes", str(episode["episode_index"]),
                    "--expected-frames", str(episode["length"]), "--out-json", str(report)])
            except ValueError as exc:
                raise ValueError(f"Instance episode ReID validation failed: {episode['episode_index']}") from exc
            tables["instance_segmentation_reid"] = pq.ParquetFile(derived_file).read()
            provenance = {"schema": "episode_local_hard_constrained_reid", "code_revision": work["code_revision"],
                          "episode_index": episode["episode_index"],
                          "camera": work["camera"], "source_dataset": work["dataset_uri"],
                          "data_spans": episode["data_spans"], "video_spans": episode["videos"][work["camera"]]}
            for path, kind in ((audit, "reid"), (report, "reid_validation")):
                content = json.loads(path.read_text())
                if content.get("status") != "passed":
                    raise ValueError("Instance ReID output did not pass validation")
                for name in ("source_parquet", "output_parquet", "source_video", "source_parquet_mtime_ns"):
                    content.pop(name, None)
                content.update(provenance)
                path.write_bytes(canonical_json(content))
                logical = f"instance_segmentation_reid/{work['dataset_key']}/meta/{kind}/{feature}/episode_{episode['episode_index']:06d}.json"
                result.append({"path": path.relative_to(output.root).as_posix(), "logical_path": logical,
                               "quality_status": "passed", "metadata": {"kind": "reid_audit", "schema_version": 1}})
        finally:
            shutil.rmtree(context)
    for namespace, table in tables.items():
        for span in episode["data_spans"]:
            selected = table.slice(span["episode_start"], span["stop"] - span["start"])
            for batch in selected.to_batches(max_chunksize=512):
                relative = f"bounded/{namespace}/{len(result):06d}.parquet"
                pq.write_table(pa.Table.from_batches([batch]), output.path(relative), compression="zstd")
                result.append({"path": relative, "logical_path": f"{namespace}/{work['dataset_key']}/{span['path']}",
                               "quality_status": "passed", "metadata": {"kind": "parquet_part", "namespace": namespace,
                                                                         "source_data": span["path"], "camera": work["camera"], "dense": True}})
    for part in parts:
        (output.root / part["path"]).unlink()
    for directory in ("frames", "algorithm"):
        shutil.rmtree(output.root / directory, ignore_errors=False)
    return result


def finish_files(work: dict[str, Any], output: ArtifactWriter,
                 artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Emit complete native/ReID files; accept neither unfinished files nor parts."""
    from dap.outputs.file_tables import assemble_file
    from dap.annotations.instance_segmentation.receipts import EPISODE_VERSIONS_KEY
    result = [item for item in artifacts if item["metadata"]["kind"] != "parquet_part"]
    namespaces = ["instance_segmentation"] + (["instance_segmentation_reid"] if work["params"].get("reid", True) else [])
    for namespace in namespaces:
        for data_path in work["data_paths"]:
            parts = [item for item in artifacts if item["metadata"]["kind"] == "parquet_part"
                     and item["metadata"]["namespace"] == namespace and item["metadata"]["source_data"] == data_path]
            relative = f"files/{namespace}/{data_path}"
            path = output.path(relative)
            source_path = Path(work["local_source"]) / data_path
            count = assemble_file(source_path, path, [output.root / item["path"] for item in parts],
                                  dense=True, max_cached_parts=len(work["cameras"]),
                                  preserve_columns=preserved_columns(work.get("row_mapping")),
                                  schema_metadata={**({b'dap.instance_segmentation.row_mapping': work["row_mapping"]["version"].encode()}
                                                      if work.get("row_mapping") else {}),
                                                   EPISODE_VERSIONS_KEY: canonical_json({
                                      str(episode["episode_index"]): {camera: work["code_revision"] for camera in work["cameras"]}
                                      for episode in work["episodes"]
                                      if any(span["path"] == data_path for span in episode["data_spans"])
                                  })})
            _validate_file(path, source_path, work)
            result.append({"path": relative, "logical_path": f"{namespace}/{work['dataset_key']}/{data_path}",
                           "quality_status": "passed", "metadata": {"kind": "parquet", "source_data": data_path,
                             "row_count": count, "work_contract": "instance_segmentation-file"}})
    for item in artifacts:
        if item["metadata"]["kind"] == "parquet_part":
            (output.root / item["path"]).unlink()
    return result


def _validate_file(path: Path, source_path: Path, work: dict[str, Any]) -> None:
    """Check persisted indices, dense schema and selected camera/episode coverage."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from dap.annotations.instance_segmentation.schema import feature_arrow_type

    source = pq.ParquetFile(source_path)
    output = pq.ParquetFile(path, page_checksum_verification=True)
    columns = [camera_feature_key(camera, "instance_segmentation") for camera in work["cameras"]]
    carried = [name for name in preserved_columns(work.get("row_mapping")) if name in source.schema_arrow.names]
    indices = [*INDEX_COLUMNS, *carried]
    if set(output.schema_arrow.names) != {*indices, *columns}:
        raise ValueError("Instance file camera schema is incomplete")
    selected = pa.array([episode["episode_index"] for episode in work["episodes"]], type=pa.int64())
    for name in columns:
        if output.schema_arrow.field(name).type != feature_arrow_type():
            raise ValueError("Instance file feature schema differs")
    for expected, actual in zip_longest(source.iter_batches(batch_size=512, columns=indices),
                                       output.iter_batches(batch_size=512)):
        if expected is None or actual is None:
            raise ValueError("Instance file source indices changed")
        expected_table = pa.Table.from_batches([expected])
        if not pa.Table.from_batches([actual]).select(indices).equals(expected_table):
            raise ValueError("Instance file source indices changed")
        table = pa.Table.from_batches([actual])
        included = pc.is_in(table["episode_index"], value_set=selected)
        for name in columns:
            if pc.filter(table[name], included).null_count:
                raise ValueError("Instance file selected coverage is incomplete")
            if pc.filter(table[name], pc.invert(included)).null_count != pc.sum(pc.cast(pc.invert(included), pa.int64())).as_py():
                raise ValueError("Unselected instance rows must remain unavailable")
