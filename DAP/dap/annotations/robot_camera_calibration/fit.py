"""XML-prior automatic search followed by simple-easyhec differentiable fitting."""

import json
import sys
from pathlib import Path
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from loguru import logger
from scipy.optimize import OptimizeResult, differential_evolution

from dap.annotations.robot_camera_calibration.projection import pose_candidate, project_points

INIT_RESTARTS = 4
INIT_EARLY_STOP = 0.45
AUTO_INIT_PASS_OBJECTIVE = 0.65
DEFAULT_AUTO_INIT_REVIEW_OBJECTIVE = 0.85


def auto_init_status(objective: float, review_objective: float) -> str:
    """Classify a silhouette objective as pass, review band, or below bar.

    Failed initializations of rendered scenes tend to cluster just above the
    pass bar. Nothing is discarded: even below-bar initializations are
    calibrated, published with ``needs_review`` and the run path recorded, so
    reviewers can decide episode by episode.
    """
    if objective <= AUTO_INIT_PASS_OBJECTIVE:
        return "pass"
    if objective <= review_objective:
        return "review"
    return "below_threshold"


def multi_restart_search(
    objective: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    seed: int,
    generations: int,
    restarts: int = INIT_RESTARTS,
    early_stop: float = INIT_EARLY_STOP,
) -> tuple[OptimizeResult, int]:
    """Run differential evolution with several seeds, keeping the best result.

    Single-seed evolution regularly lands in a poor local basin when the XML
    prior is far from the true camera; retrying with shifted seeds is cheap
    insurance, and clearly good results stop the loop after one restart.
    """
    best = None
    for attempt in range(max(1, restarts)):
        result = differential_evolution(
            objective,
            bounds,
            seed=seed + attempt,
            popsize=8,
            maxiter=generations,
            x0=np.zeros(6),
            polish=False,
            tol=0.001,
            updating="immediate",
        )
        if best is None or result.fun < best.fun:
            best = result
        if best.fun <= early_stop:
            break
    return best, attempt + 1


def mask_iou(
    predicted: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None
) -> float:
    """Compute foreground IoU; empty observations are not perfect matches."""
    if valid is None:
        valid = np.ones_like(target, dtype=bool)
    return float(
        (predicted & target & valid).sum()
        / max(1, ((predicted | target) & valid).sum())
    )


def quality_gate(
    rows: list[dict[str, Any]], threshold: float, valid_threshold: float
) -> bool:
    """Require both full-mask and fixed-validity held-out agreement."""
    held_out = [row for row in rows if row["split"] == "held_out"]
    return bool(
        held_out
        and np.mean([row["iou"] for row in held_out]) >= threshold
        and min(row["iou"] for row in held_out) >= threshold - 0.2
        and np.mean([row["valid_iou"] for row in held_out]) >= valid_threshold
    )


def validity_masks(
    masks: np.ndarray,
    vertices: np.ndarray,
    distal: np.ndarray,
    arms: np.ndarray,
    intrinsic: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    """Ignore thin cables and distal model mismatch, fixed before fine fitting."""
    # Match the angular scale of the original 1920x1200 calibration kernels.
    scale = float(np.sqrt(intrinsic[0, 0] * intrinsic[1, 1]) / 736.104248)
    kernels = [max(3, 2 * round((size - 1) * scale / 2) + 1) for size in (19, 17, 81)]
    validity = []
    for mask, frame_vertices in zip(masks, vertices):
        binary = mask.astype(np.uint8)
        opened = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernels[0], kernels[0])),
        )
        ignore = cv2.dilate(
            binary - opened,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernels[1], kernels[1])),
        )
        for side in (0, 1):
            pixels, _ = project_points(
                frame_vertices[distal & (arms == side)], initial, intrinsic
            )
            pixels = pixels[np.isfinite(pixels).all(axis=1)]
            if len(pixels) < 3:
                raise ValueError(
                    "Distal mesh is behind the automatically initialized camera"
                )
            region = np.zeros_like(binary)
            hull = cv2.convexHull(pixels.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(region, hull, 1)
            ignore |= cv2.dilate(
                region,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernels[2], kernels[2])),
            )
        validity.append(ignore == 0)
    return np.stack(validity)


class MeshRenderer:
    """Use simple-easyhec's OpenCV-aware nvdiffrast renderer on cached FK meshes."""

    def __init__(
        self,
        intrinsic: np.ndarray,
        width: int,
        height: int,
        easyhec: Path,
        nvdiffrast: Path,
    ) -> None:
        """Load explicitly selected dependency trees and create a CUDA renderer."""
        import torch

        sys.path[:0] = [str(easyhec.resolve()), str(nvdiffrast.resolve())]
        import easyhec as easyhec_module
        import nvdiffrast as nvdiffrast_module
        from easyhec.optim.nvdiffrast_renderer import NVDiffrastRenderer

        for module, root in (
            (easyhec_module, easyhec),
            (nvdiffrast_module, nvdiffrast),
        ):
            if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Dependency imported outside requested root: {root}")
        self.renderer = NVDiffrastRenderer(height, width)
        self.intrinsic = torch.as_tensor(intrinsic, dtype=torch.float32, device="cuda")

    def render(self, vertices: Any, faces: Any, extrinsic: Any) -> Any:
        """Render an antialiased silhouette; tensors remain differentiable."""
        return self.renderer.render_mask(vertices, faces, self.intrinsic, extrinsic)


def automatic_initialization(
    vertices: np.ndarray,
    faces: np.ndarray,
    masks: np.ndarray,
    intrinsic: np.ndarray,
    prior: np.ndarray,
    easyhec: Path,
    nvdiffrast: Path,
    translation_bound: float,
    rotation_bound: float,
    generations: int,
    seed: int,
    *,
    validity: np.ndarray | None = None,
    review_objective: float = DEFAULT_AUTO_INIT_REVIEW_OBJECTIVE,
    restarts: int = INIT_RESTARTS,
    method: str = "Prior pose + differential evolution on SAM3 training silhouettes",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Search six camera offsets against training masks only, without image clicks.

    Args:
        validity: Optional per-frame masks excluding pixels the fit must ignore.
        restarts: Independent evolution seeds; the best result is kept and good
            results stop the loop early.
        method: Provenance text recorded in the search report.

    Returns:
        The camera-from-world pose and its search report.
    """
    import torch

    height, width = masks.shape[1:]
    small_width, small_height = 320, round(height * 320 / width)
    small_intrinsic = intrinsic.copy()
    small_intrinsic[0] *= small_width / width
    small_intrinsic[1] *= small_height / height
    renderer = MeshRenderer(
        small_intrinsic, small_width, small_height, easyhec, nvdiffrast
    )
    indices = np.unique(np.linspace(0, len(masks) - 1, min(3, len(masks)), dtype=int))

    def reduced(images: np.ndarray) -> np.ndarray:
        """Nearest-neighbour downscaling keeps mask and validity labels exact."""
        return np.stack(
            [
                cv2.resize(
                    image.astype(np.uint8),
                    (small_width, small_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                for image in images[indices]
            ]
        )

    target_np = reduced(masks)
    target = torch.as_tensor(target_np, device="cuda", dtype=torch.float32)
    weights = torch.ones_like(target)
    if validity is not None:
        # Freeze exclusion regions at the prior, before any camera optimization.
        weights = torch.as_tensor(reduced(validity), device="cuda", dtype=torch.float32)
    distances = torch.as_tensor(
        np.stack(
            [
                cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) / small_width
                for mask in target_np
            ]
        ),
        device="cuda",
    )
    vertex_tensor = torch.as_tensor(vertices[indices], device="cuda")
    face_tensor = torch.as_tensor(faces, device="cuda", dtype=torch.int32)
    calls = 0

    def objective(delta: np.ndarray) -> float:
        """Score overlap and target distance to provide a broad capture basin."""
        nonlocal calls
        candidate = torch.as_tensor(
            pose_candidate(prior, delta), dtype=torch.float32, device="cuda"
        )
        with torch.no_grad():
            predicted = torch.stack(
                [
                    renderer.render(frame, face_tensor, candidate)
                    for frame in vertex_tensor
                ]
            )
            intersection = (predicted * target * weights).sum((1, 2))
            union = (
                ((predicted + target - predicted * target) * weights)
                .sum((1, 2))
                .clamp_min(1)
            )
            outside = (predicted * distances * weights).sum((1, 2)) / (
                predicted * weights
            ).sum((1, 2)).clamp_min(1)
            value = float((1 - intersection / union + 2 * outside).mean())
        calls += 1
        if calls % 500 == 0:
            logger.info("Automatic pose search: {} candidates evaluated", calls)
        return value

    radians = np.deg2rad(rotation_bound)
    bounds = [(-translation_bound, translation_bound)] * 3 + [(-radians, radians)] * 3
    baseline = objective(np.zeros(6))
    result, restarts_used = multi_restart_search(objective, bounds, seed, generations, restarts=restarts)
    extrinsic = pose_candidate(prior, result.x)
    status = auto_init_status(float(result.fun), review_objective)
    report = dict(
        method=method,
        delta_world_m_local_rotvec_rad=result.x.tolist(),
        objective=float(result.fun),
        status=status,
        needs_review=status != "pass",
        prior_objective=baseline,
        evaluations=calls,
        generations=int(result.nit),
        seed=seed,
        init_restarts=restarts_used,
        translation_bound_m=translation_bound,
        rotation_bound_deg=rotation_bound,
        review_objective=review_objective,
        optimizer_converged=bool(result.success),
        camera_T_prior=extrinsic.tolist(),
    )
    logger.info(
        "Automatic initialization objective {:.4f} -> {:.4f} ({} restart{})",
        baseline,
        result.fun,
        restarts_used,
        "s" if restarts_used > 1 else "",
    )
    if status != "pass":
        logger.warning(
            "Automatic initialization objective {:.3f} exceeds {:.2f} ({}); "
            "calibrating anyway with needs_review for human QA",
            result.fun,
            AUTO_INIT_PASS_OBJECTIVE,
            status,
        )
    return extrinsic, report


def refine_stage(
    vertices: np.ndarray,
    faces: np.ndarray,
    masks: np.ndarray,
    validity: np.ndarray,
    intrinsic: np.ndarray,
    initial: np.ndarray,
    width: int,
    iterations: int,
    learning_rate: float,
    easyhec: Path,
    nvdiffrast: Path,
) -> np.ndarray:
    """Optimize RBSolver SE(3) with cached per-frame meshes and fixed weights."""
    import torch
    import trimesh

    original_height, original_width = masks.shape[1:]
    height = round(original_height * width / original_width)
    scaled_intrinsic = intrinsic.copy()
    scaled_intrinsic[0] *= width / original_width
    scaled_intrinsic[1] *= height / original_height
    renderer = MeshRenderer(scaled_intrinsic, width, height, easyhec, nvdiffrast)
    from easyhec.optim.rb_solver import RBSolver, RBSolverConfig
    from easyhec.utils import utils_3d

    target = torch.as_tensor(
        np.stack(
            [
                cv2.resize(
                    mask.astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
                for mask in masks
            ]
        ),
        device="cuda",
    )
    weights = torch.as_tensor(
        np.stack(
            [
                cv2.resize(
                    mask.astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
                for mask in validity
            ]
        ),
        device="cuda",
    )
    frame_vertices = torch.as_tensor(vertices, device="cuda")
    face_tensor = torch.as_tensor(faces, dtype=torch.int32, device="cuda")
    solver = RBSolver(
        RBSolverConfig(
            camera_height=height,
            camera_width=width,
            robot_masks=target,
            link_poses_dataset=torch.eye(4, device="cuda").repeat(
                len(vertices), 1, 1, 1
            ),
            meshes=[trimesh.Trimesh(vertices=vertices[0], faces=faces, process=False)],
            initial_extrinsic_guess=torch.as_tensor(
                initial, dtype=torch.float32, device="cuda"
            ),
        )
    ).cuda()
    optimizer = torch.optim.Adam([solver.dof], lr=learning_rate)
    best_loss, best_pose, last_improvement = float("inf"), initial.copy(), 0
    for step in range(iterations):
        extrinsic = utils_3d.se3_exp_map(solver.dof[None]).permute(0, 2, 1)[0]
        predicted = torch.stack(
            [renderer.render(frame, face_tensor, extrinsic) for frame in frame_vertices]
        )
        loss = (((predicted - target) ** 2) * weights).sum((1, 2)).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite EasyHeC loss")
        value = float(loss.detach())
        # Save the same pose whose loss was measured, BEFORE the optimizer step.
        if value < best_loss:
            best_loss, best_pose, last_improvement = (
                value,
                extrinsic.detach().cpu().numpy().copy(),
                step,
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            logger.info("EasyHeC width {} step {} loss {:.2f}", width, step, value)
        if step - last_improvement >= 150:
            break
    return best_pose


def evaluate(
    output: Path,
    info: dict[str, Any],
    vertices: np.ndarray,
    faces: np.ndarray,
    masks: np.ndarray,
    validity: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    easyhec: Path,
    nvdiffrast: Path,
    tag: str,
) -> list[dict[str, Any]]:
    """Measure full-resolution train/held-out IoU and save contour comparisons."""
    import torch

    renderer = MeshRenderer(
        intrinsic, info["width"], info["height"], easyhec, nvdiffrast
    )
    face_tensor = torch.as_tensor(faces, dtype=torch.int32, device="cuda")
    pose = torch.as_tensor(extrinsic, dtype=torch.float32, device="cuda")
    folder = output / f"{tag}_previews"
    folder.mkdir(exist_ok=True)
    rows = []
    with torch.no_grad():
        for index, frame in enumerate(info["sample_frames"]):
            prediction = (
                renderer.render(
                    torch.as_tensor(vertices[index], device="cuda"), face_tensor, pose
                )
                .cpu()
                .numpy()
                > 0.5
            )
            truth = masks[index]
            edge_pred = (
                cv2.morphologyEx(
                    prediction.astype(np.uint8),
                    cv2.MORPH_GRADIENT,
                    np.ones((3, 3), np.uint8),
                )
                > 0
            )
            edge_true = (
                cv2.morphologyEx(
                    truth.astype(np.uint8),
                    cv2.MORPH_GRADIENT,
                    np.ones((3, 3), np.uint8),
                )
                > 0
            )
            distance_true = cv2.distanceTransform(
                (~edge_true).astype(np.uint8), cv2.DIST_L2, 5
            )
            distance_pred = cv2.distanceTransform(
                (~edge_pred).astype(np.uint8), cv2.DIST_L2, 5
            )
            boundary = (
                float(
                    (distance_true[edge_pred].mean() + distance_pred[edge_true].mean())
                    / 2
                )
                if edge_pred.any() and edge_true.any()
                else float(max(truth.shape))
            )
            rows.append(
                dict(
                    frame=frame,
                    split="train" if frame in info.get("train_frames", info["sample_frames"][::2]) else "held_out",
                    iou=mask_iou(prediction, truth),
                    valid_iou=mask_iou(prediction, truth, validity[index]),
                    boundary_distance_px=boundary,
                )
            )
            image = cv2.imread(str(output / "images" / f"{frame:06d}.jpg"))
            image[edge_true], image[edge_pred] = (0, 255, 0), (255, 0, 255)
            cv2.imwrite(str(folder / f"{frame:06d}.jpg"), image)
    (output / f"{tag}_metrics.json").write_text(json.dumps(rows, indent=2))
    return rows
