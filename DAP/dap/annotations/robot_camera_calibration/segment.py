"""Text-only SAM3.1 masks. Entry: ``python -m robot_camera_calibration.segment --help``."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger


MIN_SEGMENTED_FRACTION = 0.6


def union_instances(
    masks: np.ndarray, min_fraction: float = 0.005, max_fraction: float = 0.65
) -> np.ndarray:
    """Union native detections without assigning arm identities or merging tracks."""
    if masks.ndim != 3 or len(masks) == 0:
        raise ValueError("SAM3 found no robot instances")
    union = masks.astype(bool).any(axis=0)
    if not min_fraction <= union.mean() <= max_fraction:
        raise ValueError(f"Implausible SAM3 robot coverage: {union.mean():.4f}")
    return union


def require_segmented_frames(
    segmented: list[int], sample_frames: list[int], rejected: list[dict[str, Any]]
) -> None:
    """Fail only when too few frames survived, or one split lost every frame.

    Calibration fits on ``sample_frames[::2]`` and validates on ``[1::2]``, so
    both halves must keep at least two frames; an all-or-nothing per-frame rule
    would instead throw away an episode over a single missed detection.
    """
    kept = set(segmented)
    train = [f for f in sample_frames[::2] if f in kept]
    held_out = [f for f in sample_frames[1::2] if f in kept]
    detail = (
        f"{len(segmented)}/{len(sample_frames)} frames segmented "
        f"(train={len(train)}, held_out={len(held_out)}); "
        f"rejected={[r['frame'] for r in rejected]}"
    )
    if len(segmented) < MIN_SEGMENTED_FRACTION * len(sample_frames):
        raise ValueError(f"SAM3 segmented too few frames: {detail}")
    if len(train) < 2 or len(held_out) < 2:
        raise ValueError(f"SAM3 left a split without enough frames: {detail}")
    if rejected:
        logger.warning("Continuing with {}", detail)


def build_detector(source: Path, checkpoint: Path) -> Any:
    """Build the official SAM3.1 detector only, strictly loading all its weights.

    SAM3.1 has a tri-head neck; loading this checkpoint into the SAM3.0 image
    builder would leave unmatched parameters. No tracker or SAM2 is instantiated.
    """
    import torch

    sys.path.insert(0, str(source.resolve()))
    import sam3
    from sam3 import model_builder as builder
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri

    if not Path(sam3.__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError("SAM3 import did not come from the specified source tree")
    backbone = SAM3VLBackboneTri(
        scalp=0,
        visual=builder._create_multiplex_tri_backbone(
            use_fa3=False, use_rope_real=False
        ),
        text=builder._create_text_encoder(
            str(source / "sam3/assets/bpe_simple_vocab_16e6.txt.gz")
        ),
    )
    model = Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=backbone,
        transformer=builder._create_sam3_transformer(use_fa3=False),
        segmentation_head=builder._create_segmentation_head(use_fa3=False),
        semantic_segmentation_head=None,
        input_geometry_encoder=builder._create_geometry_encoder(),
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=builder._create_dot_product_scoring(),
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("model", weights)
    detector_weights = {
        key.removeprefix("detector."): value
        for key, value in weights.items()
        if key.startswith("detector.")
    }
    model.load_state_dict(detector_weights, strict=True)
    logger.info(
        "Strictly loaded {} SAM3.1 detector tensors; no tracker", len(detector_weights)
    )
    return model.cuda().eval()


def segment(
    output: Path, source: Path, checkpoint: Path, prompt: str, threshold: float
) -> None:
    """Segment sampled images independently, saving native masks and QA overlays."""
    import torch
    from PIL import Image

    torch.set_num_threads(4)
    started = time.monotonic()
    logger.info("SAM3 phase=loading checkpoint={}", checkpoint)
    model = build_detector(source, checkpoint)
    logger.info("SAM3 phase=loaded seconds={:.3f}", time.monotonic() - started)
    from sam3.model.sam3_image_processor import Sam3Processor

    processor = Sam3Processor(model, device="cuda", confidence_threshold=threshold)
    info = json.loads((output / "episode.json").read_text())
    (output / "masks").mkdir(exist_ok=True)
    (output / "sam3_previews").mkdir(exist_ok=True)
    segmented: list[int] = []
    rejected: list[dict[str, Any]] = []
    started = time.monotonic()
    for frame in info["sample_frames"]:
        with Image.open(output / "images" / f"{frame:06d}.jpg") as image:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(image.convert("RGB"))
                state = processor.set_text_prompt(prompt=prompt, state=state)
        masks = state["masks"][:, 0].cpu().numpy()
        scores = state["scores"].float().cpu().numpy()
        boxes = state["boxes"].float().cpu().numpy() / np.array(
            [info["width"], info["height"]] * 2
        )
        np.savez_compressed(
            output / "masks" / f"{frame:06d}_instances.npz",
            masks=masks,
            scores=scores,
            boxes_xyxy_normalized=np.clip(boxes, 0, 1),
        )
        # Sampled frames are deliberately redundant, and a text prompt misses an
        # occasional pose (a folded arm reads nothing like "robot arm").  Drop
        # that frame instead of discarding the whole episode; the retained count
        # is enforced once, below.
        try:
            union = union_instances(masks)
        except ValueError as exc:
            rejected.append({"frame": frame, "instances": len(masks), "reason": str(exc)})
            logger.warning("SAM3 frame {} rejected: {}", frame, exc)
            continue
        cv2.imwrite(
            str(output / "masks" / f"{frame:06d}.png"), union.astype(np.uint8) * 255
        )
        preview = cv2.imread(str(output / "images" / f"{frame:06d}.jpg"))
        preview[union] = (preview[union] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(
            np.uint8
        )
        cv2.imwrite(str(output / "sam3_previews" / f"{frame:06d}.jpg"), preview)
        segmented.append(frame)
        logger.info(
            "SAM3 frame {}: {} native instances, coverage {:.3f}",
            frame,
            len(masks),
            union.mean(),
        )
    require_segmented_frames(segmented, info["sample_frames"], rejected)
    logger.info("SAM3 phase=segmented frames={} seconds={:.3f}", len(segmented), time.monotonic() - started)
    (output / "segmentation.json").write_text(
        json.dumps(
            dict(
                model="SAM3.1 text detector, no tracking",
                source=str(source),
                checkpoint=str(checkpoint),
                prompt=prompt,
                confidence_threshold=threshold,
                geometric_prompts=False,
                segmented_frames=segmented,
                rejected_frames=rejected,
                min_segmented_fraction=MIN_SEGMENTED_FRACTION,
            ),
            indent=2,
        )
    )


def main() -> None:
    """Run the segmentation stage in its isolated SAM3 environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="robot arm")
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or not args.prompt.strip():
        parser.error("Need a nonempty prompt and threshold strictly between 0 and 1")
    segment(args.output, args.source, args.checkpoint, args.prompt, args.threshold)


if __name__ == "__main__":
    main()
