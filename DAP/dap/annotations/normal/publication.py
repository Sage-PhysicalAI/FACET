"""Restore the native Normal run report alongside per-video diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.storage.objects import ObjectStore


def merge_fragment_reports(report: dict[str, Any], reports: list[dict[str, Any]], payloads: list[dict[str, Any]],
                           details: dict[str, Any], path: Path) -> None:
    """Sum fragment measurements of one assembled video; unknown timing stays unknown."""
    for key in ("predict_seconds", "streaming_seconds", "source_probe_seconds", "validation_seconds"):
        report[key] = sum(payload.get(key, 0.0) for payload in payloads)
    metadata = {}
    metadata["started_unix"] = min(item["metadata"]["started_unix"] for item in reports)
    metadata["finished_unix"] = max(item["metadata"]["finished_unix"] for item in reports)
    for key in ("model_load_seconds", "acceleration_setup_seconds"):
        metadata[key] = sum(item["metadata"].get(key, 0.0) for item in reports)
    devices = sorted({payload["gpu_id"] for payload in payloads})
    report.update(video_bytes=path.stat().st_size, video_probe=details,
                  output_mtime_ns=path.stat().st_mtime_ns, gpu_ids=devices,
                  gpu_id=devices[0] if len(devices) == 1 else None,
                  total_seconds=metadata["finished_unix"] - metadata["started_unix"],
                  timing_scope="episode fragment wall span; stage times sum fragment measurements")
    report.update(metadata)


INFO_KEYS = {"codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks", "chunks_size",
            "splits", "fps", "data_path", "video_path", "features"}


def describe_info(info: dict[str, Any], context: dict[str, Any]) -> None:
    """Describe each covered camera's normal video; the annotation lives in the per-video report."""
    from dap.outputs.video_metadata import retain_keys

    retain_keys(info, INFO_KEYS)
    for camera, _ in context["coverage"].items():
        height, width, _ = context["catalog"]["layout"]["info"]["features"][camera]["shape"]
        info["features"][camera] = {"dtype": "video", "shape": [height, width, 3],
                                    "info": {"video.fps": info["fps"], "video.codec": "h264", "is_depth_map": False,
                                             "annotation": "camera-frame normal visualization; RGB = (normal + 1) / 2"}}


def run_report(store: ObjectStore, files: dict[str, dict[str, Any]], namespace: str,
               source: str, scratch: Path) -> dict[str, dict[str, Any]]:
    """Aggregate measured successful video reports without inventing wall time."""
    reports = []
    intervals = []
    load = dict(model_load_seconds=0.0, acceleration_setup_seconds=0.0)
    for artifact in files.values():
        if artifact["metadata"]["kind"] != "normal_report":
            continue
        path = scratch / "normal-report.json"
        store.download(ObjectRef(**{key: artifact.get(key) for key in ("key", "etag", "size", "version_id")}), path)
        reports.append(json.loads(path.read_text()))
        if "started_unix" in artifact["metadata"]:
            intervals.append((artifact["metadata"]["started_unix"], artifact["metadata"]["finished_unix"]))
        for key in load:
            load[key] += artifact["metadata"].get(key, 0.0)
    if not reports:
        return {}
    has_unknown_timing = len(intervals) != len(reports)
    if has_unknown_timing:
        load = dict(model_load_seconds=None, acceleration_setup_seconds=None)
    gpu_ids = sorted({gpu for record in reports for gpu in record.get("gpu_ids", [record["gpu_id"]])})
    workers = {gpu: dict(status="complete", videos_completed=sum(
        gpu in record.get("gpu_ids", [record["gpu_id"]]) for record in reports)) for gpu in gpu_ids}
    summary = dict(status="complete", input_dir=source, output_dir=namespace, settings=reports[0]["settings"],
                   videos_total=len(reports), videos_skipped=0, videos_completed=len(reports),
                   frames_processed=sum(record["frames"] for record in reports),
                   video_bytes_written=sum(record["video_bytes"] for record in reports),
                   predict_seconds=sum(record.get("predict_seconds", 0) for record in reports),
                   streaming_seconds=sum(record.get("streaming_seconds", 0) for record in reports),
                   compile_dynamic=False, compile_fullgraph=True, gpu_ids_detected=gpu_ids,
                   gpu_ids=gpu_ids, worker_count=len(gpu_ids), workers=workers, total_seconds=None if has_unknown_timing else max(end for _, end in intervals) - min(start for start, _ in intervals),
                   historical_timing_unknown=has_unknown_timing, **load)
    path = scratch / "_normal_run.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    logical = f"{namespace}/_normal_run.json"
    artifact = store.upload_unique(f"_objects/{uuid4().hex}/_normal_run.json", path)
    return {logical: {**artifact, "logical_path": logical, "metadata": {"kind": "metadata"}}}
