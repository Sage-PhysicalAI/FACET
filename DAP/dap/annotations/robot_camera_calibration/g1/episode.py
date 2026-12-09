"""Run the G1 head-camera calibration of one converted episode."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any


def run_episode(work: dict[str, Any], params: dict[str, Any], output: Path, *, device_lock: Any = None) -> None:
    """Locate the episode's original source camera parameters, then prepare and fit.

    The source episode ID is read from the data rows; it never equals the
    converted LeRobot episode index. The task identity is the ``task_*`` component
    of the dataset key, as retained by the source parameter tree.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from dap.annotations.robot_camera_calibration.adapters import resolve_path
    from dap.annotations.robot_camera_calibration.g1.run import fit_prepared, prepare

    episode = work["episodes"][0]
    column = params["source_episode_column"]
    table = pq.ParquetFile(Path(work["local_source"]) / episode["data_spans"][0]["path"]).read(
        columns=["episode_index", column])
    ids = table.filter(pc.equal(table["episode_index"], episode["episode_index"]))[column].unique().to_pylist()
    if len(ids) != 1 or type(ids[0]) is not int or ids[0] < 0:
        raise ValueError("G1 calibration requires one original source episode ID")
    tasks = [part for part in Path(work["dataset_key"]).parts if part.startswith("task_")]
    if len(tasks) != 1:
        raise ValueError("G1 calibration requires the dataset key to retain its task_ identity")
    source_parameters = Path(params["parameters_root"]) / resolve_path(
        params["parameters_path"], {"task": tasks[0], "source_episode_id": ids[0]})
    names = {"samples", "iterations", "search_generations", "translation_bound", "rotation_bound", "video_frames",
             "sam3_python", "sam3_root", "sam3_checkpoint", "easyhec_root", "nvdiffrast_root", "urdf",
             "mesh_archive", "pad_sites", "seed", "prompt", "threshold", "min_iou", "min_valid_iou", "enforce_quality",
             "auto_init_review_objective"}
    paths = {"sam3_python", "sam3_root", "sam3_checkpoint", "easyhec_root", "nvdiffrast_root", "urdf", "mesh_archive", "pad_sites"}
    settings = {key: Path(params[key]) if key in paths else params[key] for key in names}
    args = Namespace(**settings, dataset=Path(work["local_source"]), episode=episode["episode_index"],
                     camera=work["camera"], state_columns=params["state_columns"],
                     source_episode_column=params["source_episode_column"], source_parameters=source_parameters,
                     output=output,
                     parameters_archive_root=Path(params["parameters_root"]) if params["parameters_format"] == "tar" else None)
    if work.get("row_mapping"):
        from dap.media.row_mapping import usable_frames

        args.sync_mapping = usable_frames(work)
    prepare(args)
    fit_prepared(output, **({"device_lock": device_lock} if device_lock is not None else {}))
