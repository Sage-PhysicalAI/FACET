"""Single-episode calibration and diagnostics; dataset assembly belongs to dap.outputs."""
from __future__ import annotations

from _thread import LockType
from contextlib import nullcontext
import threading

from dataclasses import dataclass
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
from dap.media.input import open_capture
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from dap.annotations.robot_camera_calibration.adapters import episode_fields, resolve_path, shard_tables
from dap.annotations.robot_camera_calibration.dataset import load_calibration, read_episode, sample_frames, validate_calibration
from dap.annotations.robot_camera_calibration.distortion import PixelDistortion
from dap.annotations.robot_camera_calibration.yam_model import YamModel
from dap.annotations.robot_camera_calibration.environment import calibration_environment


@dataclass
class CalibrationSettings:
    """Explicit node parameters plus the assigned episode and scratch directory."""

    dataset: Path
    episode: int
    output: Path
    scene: Path
    mesh_dir: Path
    easyhec_root: Path
    nvdiffrast_root: Path
    sam3_root: Path
    sam3_checkpoint: Path
    sam3_python: Path
    calibration_json: Path | None
    samples: int
    prompt: str
    threshold: float
    translation_bound: float
    rotation_bound: float
    search_generations: int
    iterations: int
    seed: int
    min_iou: float
    min_valid_iou: float
    enforce_quality: bool
    video_frames: int
    camera: str
    scene_camera: str
    intrinsics: str
    episode_uuid: str
    state_columns: dict[str, str]
    calibration_topics: dict[str, str]
    auto_init_review_objective: float = 0.85


def prepare(
    args: CalibrationSettings,
) -> tuple[
    dict[str, Any], pa.Table, dict[str, np.ndarray], YamModel, np.ndarray, np.ndarray
]:
    """Extract current-episode calibration, aligned states, images and FK geometry."""
    info, alignment, states = read_episode(
        args.dataset, args.episode, camera=args.camera, state_columns=args.state_columns, episode_uuid=args.episode_uuid)
    info["calibration_topic"] = args.calibration_topics.get(args.camera, args.camera)
    model = YamModel(args.scene, args.mesh_dir)
    if args.intrinsics == "scene_camera":
        from dap.annotations.robot_camera_calibration.scene_intrinsics import fovy_intrinsics

        calibration = {
            "episode_uuid": info["episode_uuid"], "source": str(args.scene), "method": "mujoco_perspective_fovy",
            "calibration_topics": {info["calibration_topic"]: {
                "calibration": fovy_intrinsics(model.model, args.scene_camera, info["width"], info["height"]),
                "calibration_changed": False}}}
    else:
        calibration = load_calibration(info, args.calibration_json)
    camera_calibration = calibration["calibration_topics"][info["calibration_topic"]][
        "calibration"
    ]
    intrinsic = validate_calibration(camera_calibration, info)
    info["D"] = camera_calibration["D"]
    info["distortion_model"] = camera_calibration["distortion_model"]
    info["fitting_pixel_space"] = "rectified_same_K"
    info["output_pixel_space"] = "original_video"
    distortion = PixelDistortion(info, intrinsic)
    (args.output / "camera_calibration.json").write_text(
        json.dumps(calibration, indent=2)
    )
    info["K"] = intrinsic.tolist()
    info["sample_frames"] = sample_frames(states, args.samples)
    info["train_frames"] = info["sample_frames"][::2]
    info["held_out_frames"] = info["sample_frames"][1::2]
    (args.output / "episode.json").write_text(json.dumps(info, indent=2))
    pq.write_table(alignment, args.output / "alignment.parquet")
    np.savez_compressed(args.output / "states.npz", **states)
    (args.output / "xml_prior.json").write_text(
        json.dumps(
            dict(
                camera_T_world=model.prior.tolist(),
                scene=str(args.scene),
                scene_sha256=hashlib.sha256(args.scene.read_bytes()).hexdigest(),
                world_T_bases=[pose.tolist() for pose in model.world_bases],
            ),
            indent=2,
        )
    )
    (args.output / "images").mkdir()
    capture = open_capture(info["video"])
    geometry = []
    try:
        for frame in info["sample_frames"]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, info["video_start_frame"] + frame)
            is_ok, image = capture.read()
            if not is_ok:
                raise ValueError(f"Cannot decode sample frame {frame}")
            cv2.imwrite(
                str(args.output / "images" / f"{frame:06d}.jpg"),
                distortion.rectify(image),
            )
            model.set_state(states, frame)
            geometry.append(model.vertices())
    finally:
        capture.release()
    vertices = np.stack(geometry)
    np.savez_compressed(
        args.output / "geometry.npz",
        vertices=vertices,
        faces=model.faces,
        vertex_arm=model.vertex_arm,
        distal=model.distal,
    )
    logger.info(
        "Prepared {}: {} frames, K={}",
        info["episode_uuid"],
        info["length"],
        intrinsic.tolist(),
    )
    return info, alignment, states, model, intrinsic, vertices


def calibrate(
    args: CalibrationSettings,
    info: dict[str, Any],
    model: YamModel,
    intrinsic: np.ndarray,
    vertices: np.ndarray,
) -> np.ndarray:
    """Fit extrinsics and report QA; enforce thresholds only when explicitly requested."""
    import torch

    from dap.annotations.robot_camera_calibration.fit import (
        automatic_initialization,
        evaluate,
        quality_gate,
        refine_stage,
        validity_masks,
    )

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    from dap.annotations.robot_camera_calibration.dataset import segmented_positions

    vertices = vertices[segmented_positions(info, args.output)]
    train_positions = [index for index, frame in enumerate(info["sample_frames"]) if frame in info["train_frames"]]
    (args.output / "episode.json").write_text(json.dumps(info, indent=2))
    masks = np.stack(
        [
            cv2.imread(str(args.output / "masks" / f"{frame:06d}.png"), 0) > 0
            for frame in info["sample_frames"]
        ]
    )
    initial, search_report = automatic_initialization(
        vertices[train_positions],
        model.faces,
        masks[train_positions],
        intrinsic,
        model.prior,
        args.easyhec_root,
        args.nvdiffrast_root,
        args.translation_bound,
        args.rotation_bound,
        args.search_generations,
        args.seed,
        review_objective=args.auto_init_review_objective,
    )
    (args.output / "automatic_initialization.json").write_text(
        json.dumps(search_report, indent=2)
    )
    validity = validity_masks(
        masks, vertices, model.distal, model.vertex_arm, intrinsic, initial
    )
    (args.output / "validity").mkdir()
    retained = []
    for frame, mask, valid in zip(info["sample_frames"], masks, validity):
        cv2.imwrite(
            str(args.output / "validity" / f"{frame:06d}.png"),
            valid.astype(np.uint8) * 255,
        )
        retained.append(float((mask & valid).sum() / max(1, mask.sum())))
    evaluate(
        args.output,
        info,
        vertices,
        model.faces,
        masks,
        validity,
        intrinsic,
        model.prior,
        args.easyhec_root,
        args.nvdiffrast_root,
        "xml",
    )
    evaluate(
        args.output,
        info,
        vertices,
        model.faces,
        masks,
        validity,
        intrinsic,
        initial,
        args.easyhec_root,
        args.nvdiffrast_root,
        "initial",
    )
    pose = initial
    stages = [
        (min(640, info["width"]), args.iterations, 0.001),
        (min(960, info["width"]), args.iterations, 0.0002),
        (info["width"], max(50, args.iterations // 2), 0.00005),
    ]
    for width, iterations, rate in stages:
        pose = refine_stage(
            vertices[train_positions],
            model.faces,
            masks[train_positions],
            validity[train_positions],
            intrinsic,
            pose,
            width,
            iterations,
            rate,
            args.easyhec_root,
            args.nvdiffrast_root,
        )
    rows = evaluate(
        args.output,
        info,
        vertices,
        model.faces,
        masks,
        validity,
        intrinsic,
        pose,
        args.easyhec_root,
        args.nvdiffrast_root,
        "candidate",
    )
    from scipy.spatial.transform import Rotation

    center_shift = float(
        np.linalg.norm(np.linalg.inv(pose)[:3, 3] - np.linalg.inv(model.prior)[:3, 3])
    )
    rotation_shift = float(
        np.rad2deg(
            Rotation.from_matrix(pose[:3, :3] @ model.prior[:3, :3].T).magnitude()
        )
    )
    is_passed = quality_gate(rows, args.min_iou, args.min_valid_iou)
    is_passed = bool(
        is_passed
        and min(retained) > 0.25
        and center_shift <= args.translation_bound * np.sqrt(3)
        and rotation_shift <= args.rotation_bound * np.sqrt(3)
    )
    held_out = [row for row in rows if row["split"] == "held_out"]
    report = dict(
        passed=is_passed,
        held_out_mean_iou=float(np.mean([row["iou"] for row in held_out])),
        held_out_mean_valid_iou=float(np.mean([row["valid_iou"] for row in held_out])),
        held_out_mean_boundary_px=float(
            np.mean([row["boundary_distance_px"] for row in held_out])
        ),
        retained_foreground_fraction=retained,
        camera_center_shift_from_xml_m=center_shift,
        rotation_shift_from_xml_deg=rotation_shift,
        min_iou=args.min_iou,
        min_valid_iou=args.min_valid_iou,
        auto_init_status=search_report.get("status", "pass"),
        auto_init_objective=search_report.get("objective"),
        auto_init_needs_review=bool(search_report.get("needs_review", False)),
        note="Self-consistency QA, not ground-truth camera or fingertip accuracy",
    )
    (args.output / "quality.json").write_text(json.dumps(report, indent=2))
    result = dict(
        camera_T_world=pose.tolist(),
        world_T_camera=np.linalg.inv(pose).tolist(),
        camera_T_left_base=(pose @ model.world_bases[0]).tolist(),
        camera_T_right_base=(pose @ model.world_bases[1]).tolist(),
        episode_uuid=info["episode_uuid"],
        K=intrinsic.tolist(),
        D=info.get("D", [0.0] * 5),
        distortion_model=info.get("distortion_model", "none"),
        calibration_topic=info.get("calibration_topic", "/top-left-camera-info"),
        metric_pixel_space="rectified_same_K",
        output_pixel_space="original_video",
        units="meters",
        convention="column vectors, OpenCV optical X-right Y-down Z-forward",
        world="XML reference, not independently measured",
        quality=report,
        quality_policy="enforced" if args.enforce_quality else "report_only",
    )
    (args.output / "candidate_extrinsics.json").write_text(json.dumps(result, indent=2))
    if not is_passed and args.enforce_quality:
        raise ValueError(
            f"Calibration QA failed; candidate retained but not published: {report}"
        )
    (args.output / "final_extrinsics.json").write_text(json.dumps(result, indent=2))
    logger.info(
        "Calibration QA passed={}, enforcement={}: {}",
        is_passed,
        args.enforce_quality,
        report,
    )
    return pose


def _export_prior_pose(
    args: CalibrationSettings, info: dict[str, Any], model: YamModel,
    intrinsic: np.ndarray, error: subprocess.CalledProcessError,
) -> np.ndarray:
    """Retain the checked XML prior after a SAM child failure, with explicit failed QA."""
    with (args.output / 'segmentation.log').open('rb') as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 4096))
        detail = stream.read().decode('utf-8', errors='replace').strip()
    quality = {'passed': False, 'failure_reason': 'sam_segmentation_failed',
               'fallback': 'xml_camera_prior', 'needs_review': True,
               'error_type': type(error).__name__, 'error': f'{error}\n{detail}'.strip()}
    pose = np.asarray(model.prior, dtype=float)
    result = dict(
        camera_T_world=pose.tolist(), world_T_camera=np.linalg.inv(pose).tolist(),
        camera_T_left_base=(pose @ model.world_bases[0]).tolist(),
        camera_T_right_base=(pose @ model.world_bases[1]).tolist(),
        episode_uuid=info['episode_uuid'], K=intrinsic.tolist(),
        D=info.get('D', [0.] * 5), distortion_model=info.get('distortion_model', 'none'),
        calibration_topic=info.get('calibration_topic', '/top-left-camera-info'),
        metric_pixel_space='rectified_same_K', output_pixel_space='original_video',
        units='meters', convention='column vectors, OpenCV optical X-right Y-down Z-forward',
        world='XML reference, not independently measured', quality=quality, quality_policy='report_only',
    )
    (args.output / 'quality.json').write_text(json.dumps(quality, indent=2))
    for name in ('candidate_extrinsics.json', 'final_extrinsics.json'):
        (args.output / name).write_text(json.dumps(result, indent=2))
    logger.warning('SAM failed episode={}; exporting XML prior with quality.passed=false; see segmentation.log',
                   info['episode_uuid'])
    return pose


def settings(work: dict[str, Any], params: dict[str, Any], output: Path) -> "CalibrationSettings":
    """Resolve node parameters and episode metadata into explicit episode settings.

    Path templates are filled with scalar episode metadata; ``episode_uuid`` is
    the value of the configured ``episode_id`` column.
    """
    root = Path(work["local_source"])
    episode = work["episodes"][0]
    fields = episode_fields(episode, shard_tables(lambda key: (root / key).read_bytes(), tuple(work.get("table_shards", ()))), params["episode_id"])

    def path(name: str) -> Path | None:
        template = params.get(name)
        if not template:
            return None
        return resolve_path(template, fields) if "{" in template else Path(template)

    values = {name: params[name] for name in CalibrationSettings.__dataclass_fields__
              if name in params and name not in {"scene", "mesh_dir", "calibration_json"}}
    for name in ("easyhec_root", "nvdiffrast_root", "sam3_root", "sam3_checkpoint"):
        values[name] = Path(params[name])
    return CalibrationSettings(
        dataset=root, episode=episode["episode_index"], output=output, camera=work["camera"],
        episode_uuid=str(fields["episode_uuid"]), scene=path("scene"), mesh_dir=Path(params["mesh_dir"]),
        calibration_json=path("calibration_json"), **values)


def run_planned(work: dict[str, Any], params: dict[str, Any], output: Path, *,
                device_lock: LockType | None = None) -> None:
    """Calibrate one planned episode of a MuJoCo-scene robot."""
    run_episode(settings(work, params, output), **({"device_lock": device_lock} if device_lock is not None else {}))


def run_episode(args: CalibrationSettings, *, device_lock: LockType | None = None) -> None:
    """Run one episode and write checked local points, pose and diagnostic artifacts."""
    args.dataset = args.dataset.resolve()
    if (
        args.samples < 6
        or args.samples % 2
        or min(args.iterations, args.search_generations) < 1
    ):
        raise ValueError("Require even samples >= 6 and positive iteration counts")
    if min(args.translation_bound, args.rotation_bound) <= 0 or args.video_frames < -1:
        raise ValueError("Invalid search bounds or video frame limit")
    if not all(
        0 < value < 1 for value in (args.threshold, args.min_iou, args.min_valid_iou)
    ):
        raise ValueError("Thresholds must be strictly between 0 and 1")
    # Resolve CLI paths once before the SAM3 subprocess changes its working directory.
    for name in (
        "output",
        "scene",
        "mesh_dir",
        "easyhec_root",
        "nvdiffrast_root",
        "sam3_root",
        "sam3_checkpoint",
        "calibration_json",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    # Resolving the interpreter symlink bypasses pyvenv.cfg and loses venv packages.
    args.sam3_python = Path(args.sam3_python).absolute()
    args.output.mkdir(parents=True, exist_ok=False)
    binary_prefix = str(Path(sys.base_prefix) / 'bin') + os.pathsep
    if not os.environ.get('PATH', '').startswith(binary_prefix):
        os.environ['PATH'] = binary_prefix + os.environ.get('PATH', '')
    owner_thread = threading.get_ident()
    log_id = logger.add(args.output / "pipeline.log", diagnose=False,
                        filter=(lambda record: record['thread'].id == owner_thread) if device_lock else None)
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    (args.output / "status.json").write_text(json.dumps({"status": "running"}))
    if device_lock is None:
        cv2.setNumThreads(2)
    try:
        info, alignment, states, model, intrinsic, vertices = prepare(args)
        try:
            with (
                device_lock if device_lock is not None else nullcontext(),
                (args.output / 'segmentation.log').open('w') as segment_log,
            ):
                subprocess.run(
                    [
                        str(args.sam3_python),
                        "-m",
                        "dap.annotations.robot_camera_calibration.segment",
                        "--output",
                        str(args.output),
                        "--source",
                        str(args.sam3_root),
                        "--checkpoint",
                        str(args.sam3_checkpoint),
                        "--prompt",
                        args.prompt,
                        "--threshold",
                        str(args.threshold),
                    ],
                    env=calibration_environment(str(args.sam3_python), str(Path(__file__).resolve().parents[3])),
                    stdout=segment_log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except subprocess.CalledProcessError as error:
            if args.enforce_quality:
                raise
            pose = _export_prior_pose(args, info, model, intrinsic, error)
        else:
            with device_lock if device_lock is not None else nullcontext():
                pose = calibrate(args, info, model, intrinsic, vertices)
        quality = json.loads((args.output / "quality.json").read_text())
        info["calibration_quality_passed"] = quality["passed"]
        info["quality_policy"] = "enforced" if args.enforce_quality else "report_only"
        (args.output / "episode.json").write_text(json.dumps(info, indent=2))
        from dap.annotations.robot_camera_calibration.render import export

        frames = export(
            args.output,
            info,
            alignment,
            states,
            model,
            intrinsic,
            pose,
            args.easyhec_root,
            args.nvdiffrast_root,
            args.video_frames,
            **({'device_lock': device_lock} if device_lock is not None else {}),
        )
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        (args.output / "status.json").write_text(
            json.dumps({"status": "failed", "error_type": type(error).__name__})
        )
        logger.exception(
            "Pipeline failed; inspect stage outputs, no success marker written"
        )
        raise
    finally:
        logger.remove(log_id)
    (args.output / "status.json").write_text(
        json.dumps(
            dict(
                status="complete",
                point_rows=info["length"],
                video_frames=frames,
                full_video=frames == info["length"],
                quality_passed=quality["passed"],
                quality_policy=info["quality_policy"],
            ),
            indent=2,
        )
    )
    logger.info("Completed episode outputs: {}", args.output)
