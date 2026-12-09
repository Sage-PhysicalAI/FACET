"""Optical-flow feature metadata; publication is owned by dap.outputs."""
from __future__ import annotations

from typing import Any

from dap.annotations.optical_flow.jobs import ShardJob
from dap.annotations.optical_flow.encoding import (
    VIDEO_CODEC_NAME, VIDEO_GOP, VIDEO_PRESET,
    flow_output_size, source_pixel_scales, visualization_pix_fmt,
)


def flow_feature_info(shard: ShardJob, settings: dict[str, Any]) -> dict[str, Any]:
    """Standard video metadata and noninvertible color visualization provenance."""
    encoding = settings["encoding"]
    width, height = flow_output_size(shard.width, shard.height)
    scale_x, scale_y = source_pixel_scales(shard.width, shard.height, width, height)
    return {
        "dtype": "video",
        "shape": [shard.height, shard.width, 3],
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": shard.height,
            "video.width": shard.width,
            "video.codec": VIDEO_CODEC_NAME,
            "video.pix_fmt": visualization_pix_fmt(shard.width, shard.height),
            "video.fps": shard.fps,
            "video.channels": 3,
            "has_audio": False,
            "is_optical_flow": True,
            "video.g": VIDEO_GOP,
            "video.crf": encoding["crf"],
            "video.preset": VIDEO_PRESET,
            "video.fast_decode": 0,
            "video.video_backend": "pyav",
            "flow.representation": "color_visualization",
            "flow.recoverable_displacements": False,
            "flow.color_mapping": encoding["color_mapping"],
            "flow.cap": encoding["flow_cap"],
            "flow.layout": encoding["layout"],
            "flow.units": "source_pixels",
            "flow.source_width": shard.width,
            "flow.source_height": shard.height,
            "flow.grid_width": width,
            "flow.grid_height": height,
            "flow.scale_x": scale_x,
            "flow.scale_y": scale_y,
            "flow.resize": encoding["resolution"],
            "flow.inference_resize": encoding["inference_resolution"],
            "flow.frame_semantics": (
                "frame i visualizes forward flow from source frame i-1 to i; "
                "grid vectors are converted to source pixels and bilinearly resized "
                "to source dimensions before coloring. Each episode begins with a "
                "black zero-flow sentinel. Selected source frames remain 1:1 aligned; "
                "compacted intervals are recorded in .selection.json"),
        },
    }
