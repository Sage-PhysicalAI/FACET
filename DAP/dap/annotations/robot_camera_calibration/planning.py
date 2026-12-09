"""Lightweight calibration scheduling by output Parquet."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from dap.annotations.robot_camera_calibration.adapters import (
    adapter_of,
    check_scene_paths,
    check_source,
    source_files,
)
from dap.contracts import fingerprint
from dap.execution.video_tasks import sidecar_path


def file_tasks(dataset: dict[str, Any], layout: dict[str, Any], episodes: list[dict[str, Any]],
               cameras: list[str], node: dict[str, Any], params: dict[str, Any], signature: str,
               revision: str, pin: Callable[[str], dict[str, Any]], row_mapping: dict[str, Any] | None,
               table_files: Callable[[list[dict[str, Any]]], list[str]],
               read: Callable[[str], bytes]) -> list[dict[str, Any]]:
    """Assign both derived output files to the same worker for each source shard.

    Args:
        read: Returns the bytes of a dataset-relative file, for plan-time checks.
    """
    check_source(params, layout["info"])
    selected = sorted(set(cameras))
    if len(selected) != 1:
        raise ValueError("Calibration requires exactly one selected camera")
    camera = selected[0]
    check_scene_paths(params, episodes, read, table_files)
    adapter = adapter_of(params)
    if adapter.plan_check:
        import importlib

        module, name = adapter.plan_check.split(":")
        getattr(importlib.import_module(module), name)(dataset, params, episodes)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        if len(episode["data_spans"]) != 1 or len(episode["videos"][camera]) != 1:
            raise ValueError("Calibration requires one data/video span per episode")
        groups[episode["data_spans"][0]["path"]].append(episode)
    tasks = []
    for path, members in sorted(groups.items()):
        members.sort(key=lambda episode: episode["first_index"])
        keys = {path, "meta/info.json", *(episode["metadata_file"] for episode in members)}
        keys.update(span["path"] for episode in members for span in episode["videos"][camera])
        keys.update(source_files(params))
        if row_mapping:
            keys.update(sidecar_path(span["path"]) for episode in members for span in episode["videos"][camera])
        table_shards = table_files(members)
        keys.update(table_shards)
        files = {key: pin(key) for key in sorted(keys)}
        semantic = [{key: value for key, value in episode.items() if key != "metadata_row"} for episode in members]
        identity = {"contract": "robot_camera_calibration-file", "dataset_uri": dataset["uri"],
                    "dataset_key": dataset["key"], "signature": signature, "data_path": path,
                    "camera": camera, "episodes": semantic, "sources": files, "row_mapping": row_mapping}
        tasks.append({"unit_id": fingerprint(identity), "node_id": node["id"], "node": "robot_camera_calibration",
                      "signature": signature, "code_revision": revision, "kind": "data_file", "data_path": path,
                      "dataset_key": dataset["key"], "dataset_uri": dataset["uri"], "cameras": selected,
                      "camera": camera, "episodes": members, "video_path": None, "row_mapping": row_mapping,
                      "source_files": sorted(source_files(params)), "table_shards": table_shards,
                      "info": layout["info"], "files": files, "params": params})
    return tasks


def split_file_tasks(files: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Schedule independent episodes while retaining paired file ownership.

    A complete selected file group is assembled on CPU only after every member
    has a durable episode receipt. GPU failures therefore retain other episodes.
    """
    tasks = []
    groups = []
    for file in files:
        members = []
        for episode in file["episodes"]:
            keys = {file["data_path"], "meta/info.json", episode["metadata_file"],
                    *(span["path"] for span in episode["videos"][file["camera"]]),
                    *file.get("source_files", ())}
            if file.get("row_mapping"):
                keys.update(sidecar_path(span["path"]) for span in episode["videos"][file["camera"]])
            keys.update(file.get("table_shards", ()))
            inputs = {key: file["files"][key] for key in sorted(keys)}
            identity = {"contract": "robot_camera_calibration-episode",
                        "file_group_id": file["unit_id"],
                        "episode_index": episode["episode_index"],
                        "sources": inputs}
            unit_id = fingerprint(identity)
            tasks.append({**file, "unit_id": unit_id, "kind": "episode",
                          "file_group_id": file["unit_id"], "episodes": [episode], "files": inputs})
            members.append(unit_id)
        groups.append({"unit_id": file["unit_id"], "members": members, "data_path": file["data_path"],
                       "episodes": [episode["episode_index"] for episode in file["episodes"]]})
    return tasks, groups
