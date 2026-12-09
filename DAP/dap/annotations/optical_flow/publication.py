"""Dataset metadata of published optical-flow videos."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from dap.annotations.optical_flow.encoding import encoding_settings
from dap.annotations.optical_flow.schema import flow_feature_info
from dap.outputs.video_metadata import retain_keys
from dap.registry import definition

INFO_KEYS = {"codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks", "chunks_size",
             "splits", "fps", "data_path", "video_path", "features"}


def describe_info(info: dict[str, Any], context: dict[str, Any]) -> None:
    """Describe each covered camera's flow video and the dataset-level annotation."""
    retain_keys(info, INFO_KEYS)
    params = context["params"]
    encoding = encoding_settings(params["flow_cap"], params["crf"])
    for camera, episodes in context["coverage"].items():
        height, width, _ = context["catalog"]["layout"]["info"]["features"][camera]["shape"]
        info["features"][definition("optical_flow").feature_key(camera)] = flow_feature_info(
            SimpleNamespace(height=height, width=width, fps=info["fps"]), {"encoding": encoding})
    info["annotation"] = dict(
        pipeline="optical_flow", source_dataset=context["catalog"]["dataset_uri"],
        schema_version=1, video_timeline="physical source video timeline; rows align through the index columns or the declared row mapping",
        settings=dict(model=params["model"], precision="bf16", encoding=encoding),
        row_alignment=["timestamp", "frame_index", "episode_index", "index", "task_index"], episode_isolation=True,
        partial_dataset="Only touched index shards materialized; source indices/counts retained",
        source_metadata="Read source frames/actions from source_dataset",
        direction="frame t-1 to t within the same episode; dx right, dy down; pixels; see the feature's flow.* info keys",
        coverage={definition("optical_flow").feature_key(camera): sorted(values)
                  for camera, values in context["coverage"].items()})
