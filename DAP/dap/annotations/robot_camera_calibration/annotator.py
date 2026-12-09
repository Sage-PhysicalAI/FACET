"""Calibrate selected episodes and assemble exclusively owned output files."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from loguru import logger

from dap.annotations.robot_camera_calibration.adapters import adapter_of, runner_of
from dap.annotations.robot_camera_calibration.schema import OUTPUT_DIRECTORIES, annotation_features, episode_values
from dap.contracts import ArtifactWriter
from dap.lerobot.reader import INDEX_COLUMNS, read_episode_index
from dap.outputs.parquet import write_episode_part
from dap.registry import camera_feature_key


class RobotCameraCalibrationAnnotator:
    """Run the configured calibration adapter within one assigned GPU allocation."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Serialize all device stages while retaining per-episode geometry."""
        self.device_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Retain validated node parameters; calibration state is episode-scoped."""
        import cv2

        cv2.setNumThreads(2)
        self.params = params

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Persist the coupled pose and endpoint results for one episode."""
        import pyarrow.parquet as pq

        if work.get("kind") != "episode" or len(work["episodes"]) != 1 or not work.get("file_group_id"):
            raise ValueError("Calibration requires one episode and a publication file group")
        episode = work["episodes"][0]
        adapter = adapter_of(self.params)
        diagnostics = output.root / "diagnostics"
        # Overlapping episodes of one worker serialize their device stages through the shared lock.
        options = {"device_lock": self.device_lock} if work.get("_episode_overlap") else {}
        runner_of(self.params)(work, self.params, diagnostics, **options)
        status = json.loads((diagnostics / "status.json").read_text())
        if status.get("status") != "complete":
            raise ValueError("Calibration did not complete the episode")
        points = pq.ParquetFile(diagnostics / "points.parquet").read()
        expected = read_episode_index(Path(work["local_source"]), episode)
        if not points.select(list(INDEX_COLUMNS)).equals(expected):
            raise ValueError("Calibration point indices differ from the assigned episode")
        pose = json.loads((diagnostics / "final_extrinsics.json").read_text())
        quality = {**pose.get("quality", {}), "passed": status["quality_passed"], "policy": status["quality_policy"]}
        if self.params["method"] == "silhouette_fit":
            quality["silhouette_passed"] = quality["passed"]
            if adapter.pose_source == "fitted":
                calibration = json.loads((diagnostics / "episode.json").read_text())
                if pose["episode_uuid"] != calibration["episode_uuid"]:
                    raise ValueError("Calibration pose provenance differs from the episode")
        pose_report: dict[str, str | bool | int | float] = {}
        try:
            values = episode_values(
                points, pose, pose_source=adapter.pose_source, endpoints=adapter.endpoints,
                pose_validation=adapter.pose_validation or self.params["pose_validation"],
                validation_report=pose_report)
        except ValueError:
            logger.exception("Calibration export rejected dataset={} episode={} pose={}",
                             work["dataset_key"], episode["episode_index"],
                             pose.get("camera_T_head", pose.get("camera_T_world")))
            raise
        quality.update(pose_validation=pose_report)
        quality["passed"] = bool(quality["passed"] and pose_report["passed"])
        (diagnostics / "pose_validation.json").write_text(json.dumps(pose_report, indent=2) + "\n")
        logger.info("Calibration pose validation dataset={} episode={} policy={} passed={} failed_frames={}",
                    work["dataset_key"], episode["episode_index"], pose_report["policy"],
                    pose_report["passed"], pose_report["failed_frames"])
        features = annotation_features(adapter.feature_info, self.params.get("feature_info"))
        artifacts = []
        for kind, namespace in OUTPUT_DIRECTORIES.items():
            feature = camera_feature_key(work["camera"], kind)
            column = values[kind]
            parts = write_episode_part(work, output, column.to_pylist(), column.type, feature, namespace=namespace)
            for part in parts:
                part["metadata"].update(info={**work["info"], "features": {feature: features[kind]}},
                                         quality=quality, episode_index=episode["episode_index"])
            artifacts.extend(parts)
        # Keep the original run tree separate from the two derived datasets.
        if not self.params.get("publish_diagnostics", True):
            return artifacts
        run_prefix = f"robot_camera_calibration/runs/{work['dataset_key']}/episode_{episode['episode_index']:06d}"
        for path in sorted(diagnostics.rglob("*")):
            if (path.is_file() and path.name != "pose_validation.json"
                    and not any(part.startswith(".") for part in path.relative_to(diagnostics).parts)):
                artifacts.append({"path": path.relative_to(output.root).as_posix(),
                                  "logical_path": f"{run_prefix}/{path.relative_to(diagnostics).as_posix()}",
                                  "quality_status": "passed", "metadata": {"kind": "diagnostic", "quality": quality}})
        return artifacts

    def close(self) -> None:
        """Episode optimization owns no persistent CUDA model."""
