"""CPU-only depth video assembly; this module never imports DA3 or Torch."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.media.video import concat_segments
from dap.annotations.depth.schema import OUTPUT_SCHEMA_VERSION, RESIZE_POLICY, video_output_path
from dap.storage.objects import ObjectStore


def depth_feature(video: dict[str, Any]) -> dict[str, Any]:
    """Describe the existing log-quantized metric depth video representation."""
    return {"dtype": "video", "shape": [video["height"], video["width"], 1], "names": ["height", "width", "channel"],
            "info": {"video.height": video["height"], "video.width": video["width"], "video.fps": video["fps"],
                     "depth.schema_version": OUTPUT_SCHEMA_VERSION, "depth.resize_policy": RESIZE_POLICY,
                     "video.codec": "hevc", "video.pix_fmt": "gray12le", "video.channels": 1, "has_audio": False,
                     "is_depth_map": True, "video.depth_min": .01, "video.depth_max": 10.0, "video.shift": 3.5,
                     "video.use_log": True, "video.g": 2, "video.crf": None, "video.preset": None,
                     "video.fast_decode": 0, "video.video_backend": "pyav",
                     "video.extra_options": {"x265-params": "lossless=1:pools=4:frame-threads=2"}}}


def assemble_depth(store: ObjectStore, catalog: dict[str, Any], receipts: list[dict[str, Any]], scratch: Path,
                   published_files: dict[str, dict[str, Any]] | None = None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Materialize only complete source videos, keeping partial units accepted."""
    from dap.media.selection import video_frame_mapping

    episodes = {(receipt["camera"], episode["episode_index"]): episode
                for receipt in receipts for episode in receipt.get("video_episode_mappings", receipt["episode_mappings"])}
    expected: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    for receipt in receipts:
        camera = receipt['camera']
        for episode in receipt.get('video_episode_mappings', receipt['episode_mappings']):
            for span in episode["videos"][camera]:
                if receipt.get('kind') == 'video_file' and span['path'] != receipt['video_path']:
                    continue
                member = (span["start"], span["stop"], episode["episode_index"])
                group = expected.setdefault((camera, span["path"]), [])
                if member not in group:
                    group.append(member)
    native_videos = {}
    native_reports = {}
    available: dict[tuple[str, str], dict[tuple[int, int, int], dict[str, Any]]] = {}
    for receipt in receipts:
        for artifact in receipt["artifacts"]:
            meta = artifact["metadata"]
            if meta["kind"] == "selection_report":
                native_reports[artifact["logical_path"]] = artifact
                continue
            if meta["kind"] == "video":
                key = (meta["camera"], meta["source_video"])
                native_videos[key] = artifact
                for episode in receipt["episode_mappings"]:
                    for span in episode["videos"][receipt["camera"]]:
                        if span["path"] == meta["source_video"]:
                            available.setdefault(key, {})[(span["start"], span["stop"], episode["episode_index"])] = artifact
                continue
            identity = (meta["start"], meta["stop"], meta["episode"])
            members = available.setdefault((meta["camera"], meta["source_video"]), {})
            if identity in members and members[identity]["sha256"] != artifact["sha256"]:
                raise ValueError("Conflicting accepted depth segments for one source range")
            members[identity] = artifact
    if any(set(members) != set(available.get(key, {})) for key, members in expected.items()):
        raise ValueError("Depth publication group has incomplete selected frame coverage")
    videos = {}
    for camera, source_video in sorted(expected):
        relative = video_output_path(Path(source_video), camera).as_posix()
        logical = f"depth/{catalog['dataset_key']}/{relative}"
        if published_files and logical in published_files:
            videos[logical] = published_files[logical]
            continue
        if (camera, source_video) in native_videos:
            videos[logical] = native_videos[camera, source_video]
            videos[logical + '.selection.json'] = native_reports[logical + '.selection.json']
            continue
        segments = []
        cursor = 0
        for identity in sorted(expected[(camera, source_video)]):
            artifact = available[(camera, source_video)][identity]
            local = scratch / "segments" / f"{uuid4().hex}.mp4"
            reference = ObjectRef(**{name: artifact.get(name) for name in ("key", "etag", "size", "version_id")})
            store.download(reference, local)
            length = identity[1] - identity[0]
            segments.append((cursor, cursor + length, local))
            cursor += length
        path = scratch / "assembled" / relative
        details = concat_segments(segments, path, cursor, decode_threads=4)
        artifact = store.upload_unique(f"_objects/{uuid4().hex}/{path.name}", path)
        videos[logical] = {**artifact, "logical_path": logical, "metadata": {"kind": "video", "camera": camera,
                                                                                 "source_video": source_video, "video_info": details,
                                                                                 "frame_mapping": video_frame_mapping(
                                                                                     [episode for (view, _), episode in episodes.items() if view == camera], camera, source_video)}}
        import json
        report_path = path.with_suffix('.selection.json')
        report_path.write_text(json.dumps({"source_video": f"{catalog['dataset_uri']}/{source_video}",
            "frames": cursor, "frame_mapping": videos[logical]["metadata"]["frame_mapping"]}))
        report = store.upload_unique(f"_objects/{uuid4().hex}/selection.json", report_path)
        videos[logical + '.selection.json'] = {**report, "logical_path": logical + '.selection.json',
                                               "metadata": {"kind": "selection_report"}}
    return videos, receipts
