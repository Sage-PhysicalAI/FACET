"""Check 2: sampled URDF silhouettes versus observed SAM3 robot masks."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .base import (
    BaseFilter,
    FilterDefinition,
    StageResult,
    StageStatus,
    validate_not_applicable_policy,
)
from .events import review_event
from .fk_consistency import sample_indices
from ..diagnostics.camera import load_camera, quat_to_matrix
from ..utils.urdf_fk import transform
from ..storage import is_s3_uri
from ..storage.artifacts import read_artifact
from ..media.robot_projection import RobotProjector
from ..media.sam3 import SAM3Segmenter


@dataclass
class JointMapping:
    signal: str = ""
    dims: list[int] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    scales: list[float] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)


@dataclass
class ArmSchema:
    name: str = ""
    urdf_path: str = ""
    root_link: str = ""
    package_dirs: dict[str, str] = field(default_factory=dict)
    joints: list[JointMapping] = field(default_factory=list)
    gripper_joints: list[str] = field(default_factory=list)


@dataclass
class SAM3Schema:
    backend: str = "transformers"
    model_path: str = ""
    prompt: str = "robot arms and grippers"
    device: str = "auto"
    threshold: float = 0.5
    mask_threshold: float = 0.5


@dataclass
class VideoStateSchema:
    type: str = "VideoStateConsistencyFilter"
    not_applicable_policy: str = "filter"
    arms: list[ArmSchema] = field(default_factory=list)
    camera_paths: list[str] = field(default_factory=list)
    arm_bases_uri: str = ""
    arm_bases_sha256: str = ""
    sam3: SAM3Schema = field(default_factory=SAM3Schema)
    frame_stride: int = 5
    max_samples: int = 2
    min_valid_samples: int = 1
    min_valid_ratio: float = 0.8
    min_rendered_area: int = 100
    iou_threshold: float = 0.35
    median_iou_pass: float = 0.45
    bad_ratio_pass: float = 0.2
    dilation: int = 0
    cache_dir: str = "/tmp/dfp-media-cache"
    cache_max_bytes: int = 20 * 1024**3
    time_tolerance_frames: float = 0.5
    report_only: bool = True
    check_gripper: bool = False
    check_small_deviations: bool = False
    small_deviation_tolerance_px: int = 2
    gripper_ignore_margin_px: int = 2


def _resolve(cfg, source):
    def path(value):
        return (
            str((source.parent / Path(value).expanduser()).resolve())
            if value
            else value
        )

    cfg["camera_paths"] = [path(p) for p in cfg["camera_paths"]]
    if cfg["arm_bases_uri"]:
        if not is_s3_uri(cfg["arm_bases_uri"]):
            cfg["arm_bases_uri"] = path(cfg["arm_bases_uri"])
        if not cfg["arm_bases_sha256"]:
            raise ValueError("arm_bases_uri requires pinned arm_bases_sha256")
        read_artifact(cfg["arm_bases_uri"], cfg["arm_bases_sha256"])
    elif cfg["arm_bases_sha256"]:
        raise ValueError("arm_bases_sha256 requires arm_bases_uri")
    cfg["sam3"]["model_path"] = path(cfg["sam3"]["model_path"])
    cfg["cache_dir"] = path(cfg["cache_dir"])
    for arm in cfg["arms"]:
        arm["urdf_path"] = path(arm["urdf_path"])
        arm["package_dirs"] = {k: path(v) for k, v in arm["package_dirs"].items()}
    return cfg


def _validate(stage, cfg, signals):
    validate_not_applicable_policy(stage, cfg)
    for key in ("check_gripper", "check_small_deviations"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("small_deviation_tolerance_px", "gripper_ignore_margin_px"):
        if type(cfg[key]) is not int or not 0 <= cfg[key] <= 32:
            raise ValueError(f"{key} must be an integer in [0,32]")
    for key in (
        "frame_stride",
        "max_samples",
        "min_valid_samples",
        "min_rendered_area",
        "cache_max_bytes",
    ):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["min_valid_samples"] > cfg["max_samples"]:
        raise ValueError("min_valid_samples exceeds max_samples")
    for key in (
        "min_valid_ratio",
        "iou_threshold",
        "median_iou_pass",
        "bad_ratio_pass",
    ):
        if not np.isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be in [0,1]")
    if type(cfg["dilation"]) is not int or not 0 <= cfg["dilation"] <= 32:
        raise ValueError("dilation must be an integer in [0,32]")
    if (
        not np.isfinite(cfg["time_tolerance_frames"])
        or not 0 < cfg["time_tolerance_frames"] <= 0.5
    ):
        raise ValueError("time_tolerance_frames must be in (0,0.5]")
    if (
        not cfg["cache_dir"]
        or not cfg["sam3"]["model_path"]
        or not cfg["sam3"]["prompt"].strip()
    ):
        raise ValueError("cache_dir, sam3.model_path and prompt are required")
    if cfg["sam3"]["backend"] not in ("transformers", "official"):
        raise ValueError("sam3.backend must be transformers|official")
    for key in ("threshold", "mask_threshold"):
        if not np.isfinite(cfg["sam3"][key]) or not 0 <= cfg["sam3"][key] <= 1:
            raise ValueError(f"sam3.{key} must be in [0,1]")
    names = [a["name"] for a in cfg["arms"]]
    if not names or not all(names) or len(names) != len(set(names)):
        raise ValueError("arms must have unique nonempty names")
    for arm in cfg["arms"]:
        if not arm["urdf_path"] or not arm["root_link"] or not arm["joints"]:
            raise ValueError("each arm requires urdf_path, root_link and joints")
        mapped = []
        for joint in arm["joints"]:
            n = len(joint["names"])
            if joint["signal"] not in signals or not n or len(joint["dims"]) != n:
                raise ValueError("invalid joint signal/names/dims mapping")
            if any(type(d) is not int or d < 0 for d in joint["dims"]):
                raise ValueError("joint dims must be nonnegative integers")
            for key in ("scales", "offsets"):
                values = joint[key]
                if values and (len(values) != n or not np.isfinite(values).all()):
                    raise ValueError(f"joint {key} must be finite and match names")
            mapped.extend(joint["names"])
        if len(mapped) != len(set(mapped)) or not all(mapped):
            raise ValueError("mapped joint names must be unique and nonempty")
        gripper = arm.get("gripper_joints", [])
        if len(set(gripper)) != len(gripper) or not set(gripper) <= set(mapped):
            raise ValueError("gripper_joints must be unique mapped joint names")
    if not cfg["camera_paths"]:
        raise ValueError("camera_paths is required")
    cameras = [load_camera(p, names) for p in cfg["camera_paths"]]
    if len({c.video_key for c in cameras}) != len(cameras):
        raise ValueError("camera video keys must be unique")


def _runtime(stage, cfg, layouts):
    for arm in cfg["arms"]:
        ignored = (
            set(arm.get("gripper_joints", [])) if not cfg["check_gripper"] else set()
        )
        for joint in arm["joints"]:
            dims = [
                d for n, d in zip(joint["names"], joint["dims"]) if n not in ignored
            ]
            if dims and max(dims) >= len(layouts[joint["signal"]].final_names):
                raise ValueError(f"{stage}: joint dim out of range")


def overlap_metrics(rendered, observed, min_area):
    """Same IoU/recall/precision definitions as the source Check 2."""
    if rendered.shape != observed.shape or rendered.ndim != 2:
        raise ValueError("robot masks must have identical [H,W] shapes")
    rendered, observed = rendered.astype(bool), observed.astype(bool)
    r, s = int(rendered.sum()), int(observed.sum())
    intersection = int((rendered & observed).sum())
    union = int((rendered | observed).sum())
    return dict(
        rendered_area=r,
        sam_area=s,
        intersection_area=intersection,
        union_area=union,
        iou=intersection / union if union else 0.0,
        rendered_recall=intersection / r if r else 0.0,
        sam_precision=intersection / s if s else 0.0,
        valid_for_aggregation=r >= min_area,
    )


def comparison_metrics(rendered, observed, min_area, ignored, tolerance_px):
    """Keep exact IoU and score only mismatches outside the pixel tolerance.

    Symmetric: neither a shifted contour nor expanding only the rendered mask
    is privileged. At zero tolerance this is exactly ordinary IoU.
    """
    from PIL import Image, ImageFilter

    raw = overlap_metrics(rendered, observed, min_area)
    r = rendered.astype(bool) & ~ignored
    s = observed.astype(bool) & ~ignored
    result = overlap_metrics(r, s, min_area)
    score = result["iou"]
    if tolerance_px and result["union_area"]:

        def expand(mask):
            return np.asarray(
                Image.fromarray(mask).filter(
                    ImageFilter.MaxFilter(2 * tolerance_px + 1)
                ),
                dtype=bool,
            )

        unmatched = int((r & ~expand(s)).sum() + (s & ~expand(r)).sum())
        score = 1.0 - unmatched / result["union_area"]
    result.update(
        raw_iou=raw["iou"],
        tolerant_iou=score,
        ignored_gripper_area=int(ignored.sum()),
        tolerance_px=tolerance_px,
    )
    return result


class VideoStateConsistencyFilter(BaseFilter):
    unit = "episode"
    REQUIRES_MEDIA = True

    def _resources(self):
        if not hasattr(self, "_projectors"):
            self._cameras = [
                load_camera(p, [a["name"] for a in self.config["arms"]])
                for p in self.config["camera_paths"]
            ]
            self._projectors = {
                a["name"]: RobotProjector(
                    a["urdf_path"],
                    a["root_link"],
                    [n for j in a["joints"] for n in j["names"]],
                    a["package_dirs"],
                )
                for a in self.config["arms"]
            }
            if not self.config["check_gripper"]:
                for arm in self.config["arms"]:
                    if arm.get("gripper_joints"):
                        self._projectors[arm["name"]].validate_gripper_joints(
                            arm["gripper_joints"]
                        )
        if not hasattr(self, "_segmenter"):
            self._segmenter = SAM3Segmenter(self.config["sam3"])

    def _positions(self, episode, index):
        result = {}
        for arm in self.config["arms"]:
            positions = {}
            ignored = (
                set(arm.get("gripper_joints", []))
                if not self.config["check_gripper"]
                else set()
            )
            for joint in arm["joints"]:
                indices = [
                    i for i, name in enumerate(joint["names"]) if name not in ignored
                ]
                positions.update(
                    {name: 0.0 for name in joint["names"] if name in ignored}
                )
                if not indices:
                    continue
                signal = joint["signal"]
                dims = [joint["dims"][i] for i in indices]
                values = episode.signals[signal][index, dims]
                if (
                    not episode.valid_dims[signal][dims].all()
                    or not episode.finite_mask[signal][index, dims].all()
                    or not np.isfinite(values).all()
                ):
                    return None
                scales = [
                    joint["scales"][i] if joint["scales"] else 1.0 for i in indices
                ]
                offsets = [
                    joint["offsets"][i] if joint["offsets"] else 0.0 for i in indices
                ]
                values = values * np.asarray(scales) + np.asarray(offsets)
                positions.update(zip([joint["names"][i] for i in indices], values))
            result[arm["name"]] = positions
        return result

    def evaluate(self, episode):
        self._resources()
        cfg = self.config
        tolerance = (
            0 if cfg["check_small_deviations"] else cfg["small_deviation_tolerance_px"]
        )
        cameras = self._cameras
        if cfg["arm_bases_uri"]:
            if not hasattr(self, "_episode_arm_bases"):
                self._episode_arm_bases = read_artifact(
                    cfg["arm_bases_uri"], cfg["arm_bases_sha256"]
                )
            artifact = self._episode_arm_bases
            pose_key = artifact["episodes"][str(episode.index)]
            poses = artifact["poses"][pose_key]
            if set(poses) != {a["name"] for a in cfg["arms"]}:
                raise ValueError("episode arm bases must cover every configured arm")
            bases = {}
            for name, pose in poses.items():
                pos = np.asarray(pose["pos"], dtype=float)
                if pos.shape != (3,) or not np.isfinite(pos).all():
                    raise ValueError("episode arm base position must be finite XYZ")
                bases[name] = transform(quat_to_matrix(pose["quat"]), pos)
            cameras = [replace(camera, arm_bases=bases) for camera in cameras]
        indices = sample_indices(
            episode.length, cfg["frame_stride"], cfg["max_samples"]
        )
        positions = {int(i): self._positions(episode, i) for i in indices}
        videos, events = {}, []
        insufficient, rejected = False, False
        for camera in cameras:
            rows = []
            seen = []
            for index, rgb in self.media.rgb_frames(
                episode, camera.video_key, indices, cfg
            ):
                seen.append(index)
                row = {"frame_index": index, "valid_for_aggregation": False}
                reason = None
                if rgb is None:
                    reason = "missing_video_frame"
                elif positions[index] is None:
                    reason = "invalid_joint_state"
                else:
                    camera.require_frame_size(rgb.shape[1], rgb.shape[0])
                    mask = np.zeros(rgb.shape[:2], dtype=bool)
                    ignored = np.zeros_like(mask)
                    for name, projector in self._projectors.items():
                        mask |= projector.render(
                            positions[index][name], camera.arm_bases[name], camera
                        )
                    if not cfg["check_gripper"]:
                        for arm in cfg["arms"]:
                            if arm.get("gripper_joints"):
                                name = arm["name"]
                                ignored |= self._projectors[name].gripper_region(
                                    positions[index][name],
                                    camera.arm_bases[name],
                                    camera,
                                    arm["gripper_joints"],
                                    cfg["gripper_ignore_margin_px"],
                                )
                    if cfg["dilation"]:
                        from PIL import Image, ImageFilter

                        mask = np.asarray(
                            Image.fromarray(mask.astype(np.uint8)).filter(
                                ImageFilter.MaxFilter(2 * cfg["dilation"] + 1)
                            ),
                            dtype=bool,
                        )
                    area = int((mask & ~ignored).sum())
                    if area < cfg["min_rendered_area"]:
                        row["rendered_area"] = area
                        reason = "insufficient_rendered_area"
                    else:
                        observed = self._segmenter.segment(rgb)
                        row.update(
                            comparison_metrics(
                                mask,
                                observed,
                                cfg["min_rendered_area"],
                                ignored,
                                tolerance,
                            )
                        )
                        if not np.any(observed):
                            # No detection is a model limitation by policy, not
                            # measured agreement. Keep scores, but exclude them
                            # from aggregation so they cannot hide a real mismatch.
                            row["passed_by_policy"] = True
                            row["valid_for_aggregation"] = False
                            reason = "sam_empty_mask_passed"
                        elif row["tolerant_iou"] < cfg["iou_threshold"]:
                            reason = "low_video_state_overlap"
                if reason:
                    row["reason"] = reason
                sample_status = (
                    "passed"
                    if row.get("passed_by_policy")
                    else (
                        "unavailable"
                        if not row["valid_for_aggregation"]
                        else "anomaly" if reason else "passed"
                    )
                )
                row["sample_status"] = sample_status
                if sample_status != "passed":
                    event = review_event(
                        episode,
                        self.stage_name,
                        reason,
                        f"Video-state sampled frame: {reason}; "
                        f"IoU={row.get('iou')}; comparison={row.get('tolerant_iou')}; threshold={cfg['iou_threshold']}; "
                        "only this sampled frame was checked; unsampled frames are not assessed",
                        start=index,
                        length=1,
                        video_key=camera.video_key,
                    )
                    event["sample_status"] = sample_status
                    events.append(event)
                rows.append(row)
            if seen != indices.tolist():
                raise ValueError(
                    "media source did not return every sampled index in order"
                )
            values = [r["tolerant_iou"] for r in rows if r["valid_for_aggregation"]]
            policy_passed = sum(bool(r.get("passed_by_policy")) for r in rows)
            evaluated = len(values) + policy_passed
            enough = (
                evaluated >= cfg["min_valid_samples"]
                and evaluated / len(indices) >= cfg["min_valid_ratio"]
            )
            median = float(np.median(values)) if values else None
            bad_ratio = (
                sum(v < cfg["iou_threshold"] for v in values) / len(values)
                if values
                else None
            )
            passed = enough and (
                not values
                or (
                    median >= cfg["median_iou_pass"]
                    and bad_ratio <= cfg["bad_ratio_pass"]
                )
            )
            # Aggregate statistics belong in episode metrics, never in a frame interval.
            insufficient |= not enough
            rejected |= enough and not passed
            videos[camera.video_key] = dict(
                samples=rows,
                sampled_frames=len(rows),
                valid_frames=len(values),
                policy_passed_frames=policy_passed,
                evaluated_frames=evaluated,
                median_iou=median,
                bad_frame_ratio=bad_ratio,
                sufficient_evidence=enough,
                passed=bool(passed),
            )
        metrics = {
            "assessment_scope": "sampled_frames",
            "videos": videos,
            "report_only": cfg["report_only"],
            "would_filter": bool(rejected),
            "score_metric": "tolerant_iou",
            "sam_empty_mask_policy": "pass",
            "check_gripper": cfg["check_gripper"],
            "check_small_deviations": cfg["check_small_deviations"],
        }
        if insufficient:
            metrics["na_reason"] = "insufficient_video_state_evidence"
        # A known bad view is sufficient to reject; missing evidence in another
        # view cannot override that rejection. Report mode still reports NA.
        status = (
            StageStatus.FILTER
            if rejected and not cfg["report_only"]
            else (StageStatus.NOT_APPLICABLE if insufficient else StageStatus.PASS)
        )
        return StageResult(status, None, metrics, events=events)


FILTER_DEFINITION = FilterDefinition(
    VideoStateConsistencyFilter,
    VideoStateSchema,
    resolve_config=_resolve,
    validate_config=_validate,
    validate_runtime=_runtime,
)
