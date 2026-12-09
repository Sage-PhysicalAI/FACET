"""Dataset metadata of published edge videos."""
from __future__ import annotations

from typing import Any


def describe_info(info: dict[str, Any], context: dict[str, Any]) -> None:
    """Describe each covered camera's edge video and the output-level contract."""
    params = context["params"]
    for camera, _ in context["coverage"].items():
        height, width, _ = context["catalog"]["layout"]["info"]["features"][camera]["shape"]
        source_info = context["catalog"]["layout"]["info"]["features"][camera].get("info", {})
        info["features"][camera] = {
            "dtype": "video", "shape": [height, width, 3], "names": ["height", "width", "channel"],
            "info": {**{key: value for key, value in source_info.items() if not key.startswith("video.")},
                     "video.fps": info["fps"], "video.codec": "hevc", "video.pix_fmt": "yuv420p",
                     "video.crf": params.get("crf", 26), "video.preset": "ultrafast",
                     "video.g": 30, "video.has_b_frames": False, "is_depth_map": False,
                     "is_edge_map": True, "source_video_key": camera,
                     "edge.encoding": "uint8 0/255 grayscale masks encoded as lossy HEVC"},
        }
    info["edge_output"] = dict(
        schema_version=1, layout="input-relative", source_dataset_root=context["catalog"]["dataset_uri"],
        max_frames_per_video=0,
        selected_video_count=sum(value.get("metadata", {}).get("kind") == "video"
                                 for value in context["videos"].values()),
        note="Feature supplement; complete physical source-video timeline. Rows align through the index columns or the declared row mapping. Only validated HEVC MP4 files count as completed outputs. CRF encoding is lossy; decoded pixels need not be binary.")
