"""Plan full physical videos independently of resampled dataset row counts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dap.contracts import fingerprint
from dap.lerobot.reader import pin_tasks_metadata, validate_video_spans
from dap.media.row_mapping import sidecar_path
from dap.registry import definition

VIDEO_WORK_CONTRACT = "physical-video"


def physical_episodes(episodes: list[dict[str, Any]], camera: str) -> list[dict[str, Any]]:
    """Retain episode boundaries while separating video lengths from data rows."""
    result = []
    for episode in episodes:
        cursor = 0
        spans = []
        for span in episode["videos"][camera]:
            spans.append({**span, "episode_start": cursor})
            cursor += span["stop"] - span["start"]
        result.append({**episode, "length": cursor, "videos": {camera: spans}})
    return result


def video_file_tasks(
    dataset: dict[str, Any], layout: dict[str, Any], selected: list[dict[str, Any]],
    cameras: list[str], node: dict[str, Any], params: dict[str, Any], signature: str,
    revision: str, pin: Callable[[str], dict[str, Any]], row_mapping: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Select complete source files, preserving episode-local inference context.

    Selection of any episode selects its physical files for each camera. Every
    episode intersecting a selected file is included, even under strict row
    selection. Depth retains additional files needed by a crossing episode.
    """
    tasks = []
    spec = definition(node["type"])
    for camera in cameras:
        paths = sorted({span["path"] for episode in selected for span in episode["videos"][camera]})
        for path in paths:
            members = [{**episode, "videos": {camera: episode["videos"][camera]}}
                       for episode in layout["episodes"]
                       if any(span["path"] == path for span in episode["videos"][camera])]
            inference = physical_episodes(members, camera)
            spans = sorted(((episode["episode_index"], span["start"], span["stop"])
                            for episode in inference for span in episode["videos"][camera]
                            if span["path"] == path), key=lambda item: item[1])
            validate_video_spans(spans)
            if spec.single_video_span and any(len(ep["videos"][camera]) != 1 for ep in inference):
                raise ValueError(f"{spec.name} requires each episode to occupy one physical video")
            keys = {"meta/info.json", path, *(episode["metadata_file"] for episode in members)}
            keys.update(span["path"] for episode in members for span in episode["data_spans"])
            if row_mapping:
                keys.add(sidecar_path(path))
            if spec.stage_all_spans:
                keys.update(span["path"] for episode in inference for span in episode["videos"][camera])
            keys.update(pin_tasks_metadata(pin))
            files = {key: pin(key) for key in sorted(keys)}
            identity = {"contract": VIDEO_WORK_CONTRACT, "dataset_uri": dataset["uri"],
                        "dataset_key": dataset["key"], "signature": signature,
                        "camera": camera, "video_path": path, "sources": files,
                        "episodes": members, "inference_episodes": inference}
            tasks.append({"unit_id": fingerprint(identity), "node_id": node["id"], "node": node["type"],
                          "signature": signature, "code_revision": revision, "kind": "video_file",
                          "work_contract": VIDEO_WORK_CONTRACT, "dataset_key": dataset["key"],
                          "dataset_uri": dataset["uri"], "camera": camera, "cameras": [camera],
                          "episodes": members, "video_episodes": inference,
                          "video_path": path, "video_frames": spans[-1][2],
                          "video_selection": "full", "info": layout["info"],
                          "files": files, "params": params, "row_mapping": row_mapping})
    return tasks


def video_episode_tasks(
    dataset: dict[str, Any], layout: dict[str, Any], selected: list[dict[str, Any]],
    cameras: list[str], node: dict[str, Any], params: dict[str, Any], signature: str,
    revision: str, pin: Callable[[str], dict[str, Any]], row_mapping: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Plan selected episode-camera work without changing the default file path.

    Numeric rows remain unchanged in receipts; model spans use physical frame
    lengths. A crossing depth episode retains all source spans in one task.
    """
    tasks = []
    for camera in cameras:
        for original in selected:
            episode = {**original, 'videos': {camera: original['videos'][camera]}}
            physical = physical_episodes([episode], camera)[0]
            spans = physical['videos'][camera]
            if definition(node['type']).single_video_span and len(spans) != 1:
                raise ValueError(f"{node['type']} requires each episode to occupy one physical video")
            keys = {'meta/info.json', episode['metadata_file']}
            keys.update(part['path'] for part in episode['data_spans'])
            keys.update(span['path'] for span in spans)
            if row_mapping:
                keys.update(sidecar_path(span['path']) for span in spans)
            files = {key: pin(key) for key in sorted(keys)}
            identity = {'contract': 'video-episode-camera', 'dataset_uri': dataset['uri'],
                        'dataset_key': dataset['key'], 'signature': signature, 'camera': camera,
                        'episode': episode, 'sources': files}
            tasks.append({'unit_id': fingerprint(identity), 'node_id': node['id'], 'node': node['type'],
                'signature': signature, 'code_revision': revision, 'kind': 'episode_camera',
                'work_contract': 'video-episode-camera', 'dataset_uri': dataset['uri'],
                'dataset_key': dataset['key'], 'camera': camera, 'cameras': [camera],
                'episodes': [episode], 'video_episodes': [physical], 'video_path': spans[0]['path'],
                'video_selection': 'selected', 'info': layout['info'], 'files': files, 'params': params,
                'row_mapping': row_mapping})
    return tasks
