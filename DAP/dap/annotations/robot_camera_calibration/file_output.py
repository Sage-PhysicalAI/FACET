"""Worker-local assembly of paired calibration output files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dap.contracts import ArtifactWriter
from dap.outputs.file_tables import assemble_file
from dap.annotations.robot_camera_calibration.schema import OUTPUT_DIRECTORIES
from dap.annotations.robot_camera_calibration.quality import publication_quality
from dap.media.row_mapping import preserved_columns


def finish_file(work: dict[str, Any], output: ArtifactWriter,
                artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep diagnostics and replace episode parts with two complete dense files."""
    finished = [item for item in artifacts if item["metadata"]["kind"] == "diagnostic"]
    for namespace in OUTPUT_DIRECTORIES.values():
        parts = [item for item in artifacts if item["metadata"]["kind"] == "parquet_part"
                 and item["logical_path"].startswith(namespace + "/")]
        if not parts or any(item["metadata"]["source_data"] != work["data_path"] for item in parts):
            raise ValueError("Calibration file has missing or mismatched episode parts")
        path = output.path(f"{namespace}.parquet")
        count = assemble_file(Path(work["local_source"]) / work["data_path"], path,
                              [output.root / item["path"] for item in parts], dense=True, max_cached_parts=1,
                              preserve_columns=preserved_columns(work.get("row_mapping")))
        info = parts[0]["metadata"]["info"]
        if any(item["metadata"]["info"] != info for item in parts):
            raise ValueError("Calibration feature metadata changed within a file")
        quality = {"passed": all(item["metadata"]["quality"]["passed"] for item in parts),
                   "policy": parts[0]["metadata"]["quality"]["policy"]}
        finished.append({"path": path.relative_to(output.root).as_posix(),
                         "logical_path": f"{namespace}/{work['dataset_key']}/{work['data_path']}",
                         "quality_status": "passed", "metadata": {"kind": "parquet", "info": info,
                         "source_data": work["data_path"], "row_count": count, "quality": quality,
                         "episode_quality": {str(item["metadata"]["episode_index"]):
                             publication_quality(item["metadata"]["quality"]) for item in parts
                             if "episode_index" in item["metadata"]},
                         "work_contract": "robot_camera_calibration-file"}})
    for item in artifacts:
        if item["metadata"]["kind"] == "parquet_part":
            (output.root / item["path"]).unlink()
    return finished
