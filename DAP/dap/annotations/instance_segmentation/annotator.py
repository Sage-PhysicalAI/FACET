"""Own the existing VLM and SAM residents inside a single Ray GPU allocation."""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import threading
from pathlib import Path
from typing import Any

from dap.contracts import ArtifactWriter
from dap.media.video import frames
from dap.outputs.parquet import write_episode_part
from dap.registry import camera_feature_key


class InstanceSegmentationAnnotator:
    """Keep both incompatible model environments behind one episode interface."""

    supports_concurrent_requests = True

    def setup(self, params: dict[str, Any]) -> None:
        """Configure tracking and explicitly own its resident clients."""
        self.params = params
        self.clients: dict[str, Any] = {}
        self.clients_lock = threading.Lock()
        for name in ("SAM3_PY", "VLM_PY"):
            if not os.environ.get(name):
                raise ValueError(f"Instance runtime must configure {name}")
        for key, value in params.items():
            if key.isupper():
                os.environ[key] = str(value)

    def _client(self, kind: str) -> Any:
        """Retain inference children while preserving Ray's inherited device mask."""
        from dap.annotations.instance_segmentation.resident import ResidentClient

        with self.clients_lock:
            if kind not in self.clients:
                self.clients[kind] = ResidentClient(os.environ["SAM3_PY" if kind == "sam" else "VLM_PY"],
                                                     kind)
            return self.clients[kind]

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Produce native masks and prompts; defer ReID and dataset writes to CPU."""
        if work.get("instance_phase") == "inventory":
            from dap.annotations.instance_segmentation.multiview import annotate_inventory

            return annotate_inventory(work, output, self.params, self._client)
        import cv2
        from dap.annotations.instance_segmentation.records import EpisodeFrames
        from dap.annotations.instance_segmentation.schema import feature_arrow_type
        from dap.annotations.instance_segmentation.schema import feature_info
        from dap.annotations.instance_segmentation.inference import annotate_episode

        episode = work["episodes"][0]
        is_mapped = bool(work.get("row_mapping"))
        if is_mapped:
            from dap.media.row_mapping import row_mapping

            row_mapping(work)
        directory = output.path("frames/000000.jpg").parent
        count = 0
        for index, frame in enumerate(frames(Path(work["local_source"]), episode["videos"][work["camera"]])):
            if not cv2.imwrite(str(directory / f"{index:06d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self.params["jpeg_quality"]]):
                raise RuntimeError(f"Could not encode instance input frame {index}")
            count += 1
        expected_count = (sum(span["stop"] - span["start"] for span in episode["videos"][work["camera"]])
                          if is_mapped else episode["length"])
        if count != expected_count:
            raise ValueError("Instance frame count differs from episode mapping")
        options = {}
        if self.params.get("inventory_prompt"):
            options["inventory_prompt"] = self.params["inventory_prompt"]
        if "joint_inventory" in work:
            inventory = work["joint_inventory"]
            prompts = [entry["name"] for entry in inventory["objects"]
                       if entry["visibility"][work["camera"]] != "absent"]
            inventory_path = output.path("joint_camera_inventory.json")
            inventory_path.write_text(json.dumps({"objects": prompts}))
            options["inventory_path"] = inventory_path
        result = annotate_episode(EpisodeFrames(episode["episode_index"], 0, count, directory),
                                  output.path("algorithm/placeholder").parent, float(work["info"]["fps"]),
                                  client_factory=self._client, **options)
        feature = camera_feature_key(work["camera"], "instance_segmentation")
        if is_mapped:
            import pyarrow as pa
            import pyarrow.parquet as pq
            from dap.annotations.instance_segmentation.row_projection import physical_index
            table = physical_index(work, count).append_column(feature, pa.array(result.rows, type=feature_arrow_type()))
            if len(result.rows) != count or table[feature].null_count:
                raise ValueError("Physical-frame inference returned incomplete masks")
            path = "physical.parquet"
            pq.write_table(table, output.path(path), compression="zstd")
            artifacts = [{"path": path, "logical_path": f"instance_segmentation/{work['dataset_key']}/{episode['data_spans'][0]['path']}",
                "quality_status": "passed", "metadata": {"kind": "parquet_part", "camera": work["camera"],
                    "source_data": episode["data_spans"][0]["path"], "dense": True, "physical_timeline": True}}]
        else:
            artifacts = write_episode_part(work, output, result.rows, feature_arrow_type(), feature)
        for artifact in artifacts:
            artifact["metadata"]["info"] = {**work["info"], "features": {feature: feature_info()}}
        task = {"schema": "anno_sam_prompt_task", "episode_index": episode["episode_index"],
                "camera": work["camera"], "video_spans": episode["videos"][work["camera"]],
                "frame_count": count, **(result.vlm_task or {"sam_prompts": []})}
        if "joint_inventory" in work:
            task["joint_inventory"] = work["joint_inventory"]
        relative = "task.json"
        output.path(relative).write_text(json.dumps(task, ensure_ascii=False))
        logical = f"instance_segmentation/{work['dataset_key']}/tasks/{work['camera']}/episode_{episode['episode_index']:06d}.json"
        artifacts.append({"path": relative, "logical_path": logical, "quality_status": "passed", "metadata": {"kind": "task"}})
        return artifacts

    def close(self) -> None:
        """Reap both model interpreters before the Ray allocation is released."""
        clients, self.clients = self.clients, {}
        with ExitStack() as cleanup:
            for client in clients.values():
                cleanup.callback(client.close)
