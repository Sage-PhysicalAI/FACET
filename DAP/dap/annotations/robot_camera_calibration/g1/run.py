"""Calibrate G1 head mounting with SAM3.1 and simple-easyhec.

Example:
    python -m g1.run --dataset SCHEMA --episode 0 \
      --source-parameters EPISODE/parameters/camera --urdf G1_120s.urdf \
      --mesh-archive arm_visuals.npz --pad-sites pad_sites.json --output NEW_RUN --stage prepare
    python -m g1.run --resume NEW_RUN
"""

from _thread import LockType
from contextlib import nullcontext
import threading
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
from dap.media.input import open_capture
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from scipy.spatial.transform import Rotation

from dap.annotations.robot_camera_calibration.dataset import (
    ALIGNMENT,
    metadata_row,
    sample_frames,
    select_episode,
)
from dap.annotations.robot_camera_calibration.projection import project_points

from dap.annotations.robot_camera_calibration.distortion import PixelDistortion
from .geometry import G1Model
from .dataset import read_source_calibration
from .parameters import read_initialization_substitution
from dap.annotations.robot_camera_calibration.environment import calibration_environment


def prepare(args: argparse.Namespace) -> None:
    """Validate source/FK alignment and cache fitting geometry in head coordinates."""
    info = json.loads((args.dataset / "meta/info.json").read_text())
    row = metadata_row(args.dataset / "meta/episodes", args.episode)
    path = args.dataset / info["data_path"].format(
        chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
    )
    columns = (
        ALIGNMENT
        + [args.source_episode_column]
        + [args.state_columns[name] for name in ("joint", "head", "waist", "end", "effector")]
    )
    table = select_episode(
        pq.ParquetFile(path).read(columns=columns), args.episode, row["length"]
    )
    source_ids = table[args.source_episode_column].unique().to_pylist()
    if (
        len(source_ids) != 1
        or args.source_parameters.parent.parent.name != f"episode_{source_ids[0]}"
    ):
        raise ValueError("Source calibration belongs to another episode")
    states = {}
    for name, count in (
        ("joint", 14),
        ("head", 2),
        ("waist", 2),
        ("end", 6),
        ("effector", 2),
    ):
        values = np.asarray(
            table[f"observation.states.{name}.position"].to_pylist(), dtype=float
        )
        if values.shape != (len(table), count) or (name != "effector" and not np.isfinite(values).all()):
            raise ValueError(f"Invalid G1 {name} states")
        states[name] = values
    states["left_joint"], states["right_joint"] = (
        states["joint"][:, :7],
        states["joint"][:, 7:],
    )
    camera = "videos/" + args.camera
    video = args.dataset / info["video_path"].format(
        video_key=args.camera,
        chunk_index=row[camera + "/chunk_index"],
        file_index=row[camera + "/file_index"],
    )
    capture = open_capture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    width, height = int(capture.get(3)), int(capture.get(4))
    fps, video_length = capture.get(5), capture.get(7)
    start = row[camera + "/from_timestamp"] * fps
    sync_mapping = getattr(args, "sync_mapping", None)
    if (
        abs(fps - info["fps"]) > 0.01
        or abs(start - round(start)) > 0.05
        or (sync_mapping is None and video_length < round(start) + len(table))
        or (sync_mapping is not None and max(sync_mapping["video_frame_indices"], default=-1) >= video_length)
    ):
        capture.release()
        raise ValueError("Video/episode alignment mismatch")
    intrinsic, distortion, source_poses = read_source_calibration(
        args.source_parameters, len(table), (width, height),
        archive_root=getattr(args, "parameters_archive_root", None),
        **({"source_frame_indices": sync_mapping["source_frame_indices"]} if sync_mapping is not None else {}),
    )
    substitution = read_initialization_substitution(args.source_parameters) if getattr(args, "parameters_archive_root", None) is None else None
    model = G1Model(args.urdf, args.mesh_archive, args.pad_sites)
    base_delta = model.calibrate_base(states)
    logger.info("URDF-root to source-frame translation: {}", base_delta.tolist())
    base_flange, base_head = [], []
    for index in range(len(table)):
        model.set_state(states, index)
        base_flange.append(
            [model.poses[f"arm_{side}_end_link"][:3, 3] for side in ("l", "r")]
        )
        base_head.append(model.poses["head_link2"].copy())
    base_head = np.asarray(base_head)
    offsets = np.asarray(base_flange) - states["end"].reshape(-1, 2, 3)
    reference_offset = np.median(offsets, axis=(0, 1))
    # Reject outliers on the per-frame mean flange offset of both arms;
    # arms are not rejected separately.
    fk_errors = np.linalg.norm(offsets.mean(axis=1) - reference_offset, axis=-1)
    is_inlier = fk_errors <= 0.005
    if is_inlier.mean() < 0.5:
        capture.release()
        raise ValueError(
            f"G1 FK lacks a dominant source-reference cluster: {is_inlier.mean():.0%} inliers"
        )
    if not is_inlier.all():
        logger.info("Ignoring {} source flange outliers when estimating reference translation", int((~is_inlier).sum()))
    reference_offset = np.median(offsets[is_inlier], axis=(0, 1))
    base_from_source = np.eye(4)
    base_from_source[:3, 3] = reference_offset
    # Only the first supplied extrinsic initializes the fixed mounting transform.
    head_from_camera = np.linalg.inv(base_head[0]) @ base_from_source @ source_poses[0]
    prior = np.linalg.inv(head_from_camera)
    if sync_mapping is None:
        frames = sample_frames(states, args.samples)
    else:
        eligible = np.asarray(sync_mapping["eligible_rows"], dtype=int)
        if len(eligible) < args.samples:
            frames = []
        else:
            sampled = sample_frames({name: values[eligible] for name, values in states.items()}, args.samples)
            frames = eligible[sampled].tolist()
    train_frames = frames[::2]
    held_out_frames = frames[1::2]
    episode = {
        "dataset": str(args.dataset),
        "source_data": str(path),
        "episode_index": args.episode,
        "source_episode_id": source_ids[0],
        "initialization_substitution": substitution,
        "episode_uuid": str(source_ids[0]),
        "video": str(video),
        "camera_stream": camera,
        "video_start_frame": round(start),
        "width": width,
        "height": height,
        "fps": fps,
        "length": len(table),
        "K": intrinsic.tolist(),
        "D": distortion.tolist(),
        "distortion_model": "plumb_bob",
        "sample_frames": frames,
        "train_frames": train_frames,
        "held_out_frames": held_out_frames,
        "fk_outlier_frames": np.flatnonzero(~is_inlier).tolist(),
        "fitting_reference": "moving head_link2",
        "output_reference": "source robot reference",
        "point_semantics": "Two grasp centers: midpoint of opposing contact-pad faces, one per gripper",
        "grasp_geometry": json.loads(args.pad_sites.read_text()),
        "fitting_pixel_space": "rectified_same_K",
        "output_pixel_space": "original_video",
    }
    if sync_mapping is not None:
        episode.update(sync_mapping)
        if not frames:
            episode["sampling_quality"] = {"passed": False, "eligible_frames": len(eligible),
                "requested_frames": args.samples, "failure_reason": "insufficient_usable_source_frames"}
    mapper = PixelDistortion(episode, intrinsic)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "images").mkdir()
    geometry, workspaces = [], []
    try:
        for frame in frames:
            physical_frame = round(start) + frame if sync_mapping is None else sync_mapping["video_frame_indices"][frame]
            capture.set(cv2.CAP_PROP_POS_FRAMES, physical_frame)
            is_ok, image = capture.read()
            if not is_ok:
                raise ValueError(f"Cannot decode frame {frame}")
            if not cv2.imwrite(
                str(args.output / "images" / f"{frame:06d}.jpg"), mapper.rectify(image)
            ):
                raise OSError("Cannot write fitting image")
            model.set_state(states, frame)
            geometry.append(model.vertices())
            workspaces.append(model.finger_workspace())
    finally:
        capture.release()
    np.savez_compressed(args.output / "states.npz", **states)
    np.savez_compressed(
        args.output / "geometry.npz",
        vertices=np.stack(geometry) if geometry else np.empty((0, 0, 3), dtype=np.float32),
        faces=model.faces,
        finger_workspace=np.stack(workspaces) if workspaces else np.empty((0, 2, 8, 3)),
        base_T_head=base_head,
        base_T_source=base_from_source,
        camera_T_head_prior=prior,
    )
    pq.write_table(
        table.select(ALIGNMENT + [args.source_episode_column]),
        args.output / "alignment.parquet",
    )
    (args.output / "episode.json").write_text(json.dumps(episode, indent=2))
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    report = {
        "parameters_archive_root": str(args.parameters_archive_root) if getattr(args, "parameters_archive_root", None) else None,
        "prior_source": str(
            args.source_parameters / "head_extrinsic_params_aligned.json"
        ),
        "prior_frame": 0,
        "initialization_substitution": substitution,
        "camera_T_head_prior": prior.tolist(),
        "base_T_source": base_from_source.tolist(),
        "urdf_base_translation_m": base_delta.tolist(),
        "fk_inlier_fraction": float(is_inlier.mean()),
        "fk_mean_error_m": float(fk_errors[is_inlier].mean()),
        "fk_max_error_m": float(fk_errors[is_inlier].max()),
        "excluded_geometry": "moving fingers; conservative workspace excluded from fit",
        "model_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.urdf, args.mesh_archive, args.pad_sites)
        },
    }
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2))
    (args.output / "status.json").write_text(
        json.dumps({"status": "prepared", "calibrated": False})
    )
    logger.info(
        "Prepared {} frames; max FK residual {:.6f}m", len(frames), fk_errors.max()
    )


def finger_validity(
    workspaces: np.ndarray,
    prior: np.ndarray,
    intrinsic: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Freeze exclusion regions at the prior, before any camera optimization."""
    validity = []
    for frame in workspaces:
        valid = np.ones(shape, dtype=np.uint8)
        for corners in frame:
            pixels, _ = project_points(corners, prior, intrinsic)
            if not np.isfinite(pixels).all():
                raise ValueError("Finger workspace crosses camera plane")
            hull = cv2.convexHull(pixels.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(valid, hull, 0)
        validity.append(valid.astype(bool))
    return np.stack(validity)


class _CalibrationFitError(ValueError):
    """Identify a recoverable fitting failure for publication and human review."""

    def __init__(self, reason: str, message: str) -> None:
        """Retain a stable reason alongside the original diagnostic message.

        Args:
            reason: Machine-readable failure category used by the QA report.
            message: Diagnostic explanation of the fitting failure.
        """
        super().__init__(message)
        self.reason = reason


def _fit_camera(
    output: Path,
    config: dict[str, Any],
    info: dict[str, Any],
    geometry: dict[str, np.ndarray],
    intrinsic: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segment and fit a prepared episode, leaving export to the caller."""
    from dap.annotations.robot_camera_calibration.fit import (
        automatic_initialization,
        evaluate,
        quality_gate,
        refine_stage,
    )

    logger.info("G1 SAM3 segmentation output={}", output)
    with (output / "segmentation.log").open("w") as segment_log:
        subprocess.run(
            [
                config["sam3_python"],
                "-m",
                "dap.annotations.robot_camera_calibration.segment",
                "--output",
                str(output),
                "--source",
                config["sam3_root"],
                "--checkpoint",
                config["sam3_checkpoint"],
                "--prompt",
                config["prompt"],
                "--threshold",
                str(config["threshold"]),
            ],
            cwd=Path(__file__).resolve().parents[4],
            env=calibration_environment(config["sam3_python"], str(Path(__file__).resolve().parents[4])),
            stdout=segment_log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    from dap.annotations.robot_camera_calibration.dataset import segmented_positions

    positions = segmented_positions(info, output)
    vertices = geometry["vertices"][positions]
    workspaces = geometry["finger_workspace"][positions]
    train_positions = [index for index, frame in enumerate(info["sample_frames"]) if frame in info["train_frames"]]
    (output / "episode.json").write_text(json.dumps(info, indent=2))
    masks = np.stack(
        [
            cv2.imread(str(output / "masks" / f"{frame:06d}.png"), 0) > 0
            for frame in info["sample_frames"]
        ]
    )
    try:
        valid = finger_validity(workspaces, prior, intrinsic, masks.shape[1:])
    except ValueError as error:
        raise _CalibrationFitError("finger_workspace_camera_plane", str(error)) from error
    (output / "validity").mkdir()
    for frame, mask in zip(info["sample_frames"], valid):
        cv2.imwrite(
            str(output / "validity" / f"{frame:06d}.png"), mask.astype(np.uint8) * 255
        )
    retained = (masks & valid).sum((1, 2)) / masks.sum((1, 2)).clip(1)
    if float(np.median(retained)) < 0.1:
        raise _CalibrationFitError(
            "insufficient_arm_foreground",
            "Insufficient observed arm foreground outside finger exclusion",
        )
    easyhec, nvdiffrast = Path(config["easyhec_root"]), Path(config["nvdiffrast_root"])
    faces = geometry["faces"]
    evaluate(
        output,
        info,
        vertices,
        faces,
        masks,
        valid,
        intrinsic,
        prior,
        easyhec,
        nvdiffrast,
        "prior",
    )
    pose, search = automatic_initialization(
        vertices[train_positions],
        faces,
        masks[train_positions],
        intrinsic,
        prior,
        easyhec,
        nvdiffrast,
        config["translation_bound"],
        config["rotation_bound"],
        config["search_generations"],
        config["seed"],
        validity=valid[train_positions],
        review_objective=config["auto_init_review_objective"],
        restarts=1,
        method="First source extrinsic prior; SAM3 silhouette search in head_link2 frame",
    )
    (output / "automatic_initialization.json").write_text(json.dumps(search, indent=2))
    for width, rate in ((min(640, info["width"]), 0.001), (info["width"], 0.0001)):
        pose = refine_stage(
            vertices[train_positions],
            faces,
            masks[train_positions],
            valid[train_positions],
            intrinsic,
            pose,
            width,
            config["iterations"],
            rate,
            easyhec,
            nvdiffrast,
        )
    rows = evaluate(
        output,
        info,
        vertices,
        faces,
        masks,
        valid,
        intrinsic,
        pose,
        easyhec,
        nvdiffrast,
        "candidate",
    )
    center_shift = float(
        np.linalg.norm(np.linalg.inv(pose)[:3, 3] - np.linalg.inv(prior)[:3, 3])
    )
    rotation_shift = float(
        np.rad2deg(Rotation.from_matrix(pose[:3, :3] @ prior[:3, :3].T).magnitude())
    )
    quality = {
        "passed": bool(
            quality_gate(rows, config["min_iou"], config["min_valid_iou"])
            and retained.min() > 0.25
            and center_shift <= config["translation_bound"] * np.sqrt(3)
            and rotation_shift <= config["rotation_bound"] * np.sqrt(3)
        ),
        "retained_foreground_fraction": retained.tolist(),
        "camera_center_shift_m": center_shift,
        "rotation_shift_deg": rotation_shift,
        "auto_init_status": search.get("status", "pass"),
        "auto_init_objective": search.get("objective"),
        "needs_review": search.get("status", "pass") != "pass",
        "note": "SAM3 silhouette consistency, not ground-truth accuracy",
    }
    return pose, quality


def fit_prepared(output: Path, *, device_lock: LockType | None = None) -> None:
    """Export a fitted camera or a source-prior fallback with failure provenance.

    Explicit quality enforcement disables fallback. Preparation, asset integrity,
    export, and storage failures propagate instead of producing completion markers.
    """
    import torch

    from .render import export

    if not torch.cuda.is_available():
        raise RuntimeError("Prepared inputs retained; SAM3.1 and EasyHeC require CUDA")
    status = json.loads((output / "status.json").read_text())
    if status["status"] != "prepared":
        raise ValueError(
            "Resume requires a prepared run; fitting outputs are never overwritten"
        )
    config = json.loads((output / "config.json").read_text())
    if not config.get("pad_sites"):
        raise ValueError(
            "Legacy flange run: prepare a new run with --pad-sites for grasp-center labels"
        )
    preparation = json.loads((output / "preparation.json").read_text())
    for path, expected in preparation["model_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Model changed after preparation: {path}")
    info = json.loads((output / "episode.json").read_text())
    with np.load(output / "geometry.npz") as saved:
        geometry = dict(saved)
    with np.load(output / "states.npz") as saved:
        states = dict(saved)
    model = G1Model(
        Path(config["urdf"]), Path(config["mesh_archive"]), Path(config["pad_sites"])
    )
    model.calibrate_base(states)
    intrinsic = np.asarray(info["K"])
    prior = geometry["camera_T_head_prior"]
    owner_thread = threading.get_ident()
    log_id = logger.add(output / "pipeline.log", diagnose=False,
                        filter=(lambda record: record['thread'].id == owner_thread) if device_lock else None)
    try:
        (output / "status.json").write_text(
            json.dumps({"status": "fitting", "calibrated": False})
        )
        try:
            sampling_quality = info.get("sampling_quality")
            if sampling_quality is not None and not sampling_quality["passed"]:
                raise _CalibrationFitError(sampling_quality["failure_reason"],
                    f"Only {sampling_quality['eligible_frames']}/{sampling_quality['requested_frames']} "
                    "usable distinct source frames; invalid rows are excluded from fitting")
            with device_lock if device_lock is not None else nullcontext():
                torch.set_num_threads(4)
                torch.manual_seed(config['seed'])
                pose, quality = _fit_camera(output, config, info, geometry, intrinsic, prior)
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            if config["enforce_quality"]:
                raise
            reason = "calibration_fit_failed"
            error_message = str(error)
            if isinstance(error, subprocess.CalledProcessError):
                reason = "sam_segmentation_failed"
                with (output / "segmentation.log").open("rb") as segment_log:
                    segment_log.seek(0, 2)
                    segment_log.seek(max(0, segment_log.tell() - 4096))
                    detail = segment_log.read().decode("utf-8", errors="replace")
                error_message += "\n" + detail
            elif isinstance(error, _CalibrationFitError):
                reason = error.reason
            logger.exception("G1 fitting failed; exporting source prior output={} reason={}", output, reason)
            pose = prior.copy()
            quality = {
                "passed": False,
                "needs_review": True,
                "failure_reason": reason,
                "error_type": type(error).__name__,
                "error": error_message,
                "fallback": "source_camera_prior",
                "note": "Source first-pose prior with target head FK; no successful camera calibration",
            }
        easyhec, nvdiffrast = Path(config["easyhec_root"]), Path(config["nvdiffrast_root"])
        (output / "quality.json").write_text(json.dumps(quality, indent=2))
        if config["enforce_quality"] and not quality["passed"]:
            raise ValueError("G1 calibration failed enforced quality checks")
        (output / "final_extrinsics.json").write_text(
            json.dumps(
                {
                    "camera_T_head": pose.tolist(),
                    "head_T_camera": np.linalg.inv(pose).tolist(),
                    "reference": "head_link2",
                    "quality": quality,
                    "quality_policy": "enforce" if config["enforce_quality"] else "report_only",
                    "initialization_substitution": info.get("initialization_substitution"),
                    "K": info["K"],
                    "D": info["D"],
                    "distortion_model": "plumb_bob",
                },
                indent=2,
            )
        )
        info["calibration_quality_passed"] = quality["passed"]
        info["calibration_fallback"] = quality.get("fallback")
        (output / "episode.json").write_text(json.dumps(info, indent=2))
        alignment = pq.ParquetFile(output / "alignment.parquet").read()
        export(
            output,
            info,
            alignment,
            states,
            model,
            intrinsic,
            pose,
            easyhec,
            nvdiffrast,
            config["video_frames"],
            **({'device_lock': device_lock} if device_lock is not None else {}),
        )
        points = pq.ParquetFile(output / "points.parquet").read()
        source_camera = (
            np.linalg.inv(geometry["base_T_source"])[None]
            @ geometry["base_T_head"]
            @ np.linalg.inv(pose)
        )
        points = points.append_column(
            "source_reference_T_camera",
            pa.array(
                source_camera.reshape(-1, 16).tolist(), type=pa.list_(pa.float64(), 16)
            ),
        )
        points = points.replace_schema_metadata({b"annotation": json.dumps(info).encode()})
        pq.write_table(points, output / "points.parquet")
        (output / "status.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "calibrated": "fallback" not in quality,
                    "failure_reason": quality.get("failure_reason"),
                    "fallback": quality.get("fallback"),
                    "quality_passed": quality["passed"],
                    "quality_policy": "enforce" if config["enforce_quality"] else "report_only",
                    "frames": info["length"],
                },
                indent=2,
            )
        )

    finally:
        logger.remove(log_id)
