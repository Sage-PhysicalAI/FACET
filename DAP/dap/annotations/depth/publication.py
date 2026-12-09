"""Dataset metadata of published depth videos."""
from __future__ import annotations

from typing import Any

from dap.annotations.depth.assembly import depth_feature
from dap.registry import definition
from dap.outputs.video_metadata import retain_keys

INFO_KEYS = {"codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks", "chunks_size",
             "splits", "fps", "data_path", "video_path", "features", "data_files_size_in_mb", "video_files_size_in_mb"}


def describe_info(info: dict[str, Any], context: dict[str, Any]) -> None:
    """Describe each covered camera's depth video and the dataset-level annotation."""
    retain_keys(info, INFO_KEYS)
    published = context["published"]
    for camera, _ in context["coverage"].items():
        feature = definition("depth").feature_key(camera)
        artifact = next(value for value in published.values()
                        if value.get("metadata", {}).get("camera") == camera
                        and value.get("metadata", {}).get("kind") == "video")
        video_info = artifact["metadata"].get("video_info")
        if video_info is None:
            # Restored native videos already have a published feature contract.
            # Reuse it without probing or downloading their media again.
            contract = context["parent"]["files"][f"{context['namespace']}/meta/info.json"]
            info["features"][feature] = context["destination"].read_json(contract["key"])["features"][feature]
        else:
            info["features"][feature] = depth_feature(video_info)
    info["annotation"] = dict(
        pipeline="depth_episode_aware", source_dataset=context["catalog"]["dataset_uri"], episode_isolation=True,
        episode_boundary_source="meta/episodes",
        episode_state_reset=["DA3 inference window", "overlap depth", "scale alignment"],
        depth_row_alignment="physical source video timeline; rows align through the index columns or the declared row mapping")
