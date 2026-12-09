"""Split file ownership groups into independently recoverable camera tasks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from dap.contracts import fingerprint
from dap.execution.video_tasks import sidecar_path
from dap.lerobot.reader import TASKS_METADATA, pin_tasks_metadata


def file_tasks(dataset: dict[str, Any], layout: dict[str, Any], episodes: list[dict[str, Any]],
               cameras: list[str], node: dict[str, Any], params: dict[str, Any], signature: str,
               revision: str, pin: Callable[[str], dict[str, Any]], row_mapping: dict[str, Any] | None,
               table_files: Callable[[list[dict[str, Any]]], list[str]],
               read: Callable[[str], bytes]) -> list[dict[str, Any]]:
    """Own connected data files together so no episode loses tracking context.

    Args:
        read: Unused; file-planning nodes share one signature.

    Returns:
        One file-level task per connected component of data files.
    """
    owners: dict[str, str] = {}

    def owner(path: str) -> str:
        """Find and compress a file's connected component."""
        owners.setdefault(path, path)
        if owners[path] != path:
            owners[path] = owner(owners[path])
        return owners[path]

    for episode in episodes:
        paths = sorted({span["path"] for span in episode["data_spans"]})
        representative = owner(paths[0])
        for path in paths[1:]:
            owners[owner(path)] = representative
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        groups[owner(episode["data_spans"][0]["path"])].append(episode)
    tasks = []
    for members in groups.values():
        members = sorted(members, key=lambda episode: episode["first_index"])
        data_paths = sorted({span["path"] for episode in members for span in episode["data_spans"]})
        keys = {*data_paths, "meta/info.json", *(episode["metadata_file"] for episode in members)}
        keys.update(span["path"] for episode in members for camera in cameras for span in episode["videos"][camera])
        if row_mapping:
            keys.update(sidecar_path(span["path"]) for episode in members for camera in cameras
                        for span in episode["videos"][camera])
        keys.update(table_files(members))
        keys.update(pin_tasks_metadata(pin))
        files = {key: pin(key) for key in sorted(keys)}
        semantic = [{**{key: value for key, value in episode.items() if key not in {"metadata_row", "metadata_file", "videos"}},
                     "videos": {camera: episode["videos"][camera] for camera in cameras}} for episode in members]
        identity = {"contract": "instance_segmentation-file", "dataset_uri": dataset["uri"],
                    "dataset_key": dataset["key"], "signature": signature, "data_paths": data_paths,
                    "cameras": sorted(cameras), "episodes": semantic, "sources": files, "row_mapping": row_mapping}
        tasks.append({"unit_id": fingerprint(identity), "node_id": node["id"], "node": "instance_segmentation",
                      "signature": signature, "code_revision": revision, "kind": "data_file", "data_paths": data_paths,
                      "dataset_key": dataset["key"], "dataset_uri": dataset["uri"], "cameras": sorted(cameras),
                      "camera": None, "episodes": members, "video_path": None, "row_mapping": row_mapping,
                      "table_shards": sorted(table_files(members)),
                      "info": layout["info"], "files": files, "params": params})
    return sorted(tasks, key=lambda task: task["data_paths"])


def split_file_tasks(files: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep file publication ownership while assigning each camera its own task.

    Args:
        files: Connected file groups containing complete selected episodes.

    Returns:
        Camera tasks and the dependency groups required for complete publication.
    """
    tasks = []
    groups = []
    for group in files:
        members = []
        for episode in group["episodes"]:
            for camera in group["cameras"]:
                keys = {"meta/info.json", episode["metadata_file"],
                        *(span["path"] for span in episode["data_spans"]),
                        *(span["path"] for span in episode["videos"][camera])}
                if group.get("row_mapping"):
                    keys.update(sidecar_path(span["path"]) for span in episode["videos"][camera])
                keys.update(group.get("table_shards", ()))
                if TASKS_METADATA in group["files"]:
                    keys.add(TASKS_METADATA)
                inputs = {key: group["files"][key] for key in sorted(keys)}
                semantic = {key: value for key, value in episode.items()
                            if key not in {"metadata_row", "metadata_file", "videos"}}
                identity = {"contract": "instance_segmentation-episode-camera",
                            "file_group_id": group["unit_id"],
                            "dataset_uri": group["dataset_uri"], "dataset_key": group["dataset_key"],
                            "signature": group["signature"], "camera": camera,
                            "episode": semantic, "videos": episode["videos"][camera], "sources": inputs}
                unit_id = fingerprint(identity)
                tasks.append({**group, "unit_id": unit_id, "kind": "episode_camera",
                              "camera": camera, "cameras": [camera], "episodes": [episode], "files": inputs,
                              "data_paths": sorted({span["path"] for span in episode["data_spans"]}),
                              "publication_data_paths": group["data_paths"], "file_group_id": group["unit_id"]})
                members.append(unit_id)
        groups.append({"unit_id": group["unit_id"], "members": members,
                       "data_paths": group["data_paths"], "cameras": group["cameras"],
                       "episodes": [episode["episode_index"] for episode in group["episodes"]]})
    if not files or files[0]["params"].get("task_granularity") != "episode":
        return tasks, groups
    by_episode: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for task in tasks:
        by_episode.setdefault((task["file_group_id"], task["episodes"][0]["episode_index"]), []).append(task)
    episodes = []
    for group in groups:
        group["episode_units"] = []
        for episode_index in group["episodes"]:
            cameras = by_episode[group["unit_id"], episode_index]
            unit_id = fingerprint({"contract": "instance_segmentation-multiview-episode",
                                   "cameras": [task["unit_id"] for task in cameras]})
            episodes.append({**cameras[0], "unit_id": unit_id, "kind": "episode", "camera": None,
                             "cameras": [task["camera"] for task in cameras], "camera_tasks": cameras,
                             "files": {key: ref for task in cameras for key, ref in task["files"].items()}})
            group["episode_units"].append(unit_id)
    return episodes, groups
