#!/usr/bin/env python3
"""Run SAM 3.1 native multiplex video tracking for one episode.

Each canonical category gets one text prompt.  SAM 3.1 then tracks all
instances of that category through the complete JPEG sequence using shared
video memory.  The output intentionally uses the manifest shape consumed by
the existing Parquet adapter, while replacing the old frame-proposal/IoU MOT
as the default producer.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from dap.annotations.instance_segmentation.mask_io import detection_mask, mask_record


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def bbox_iou(a: list[float], b: list[float]) -> float:
    """Cheap rejection test before decoding full-resolution masks."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def detection_center(det: dict[str, Any]) -> np.ndarray:
    box = np.asarray(det.get("box", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    return np.asarray([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float64)


def make_windows(frame_count: int, chunk_length: int, chunk_overlap: int) -> list[tuple[int, int]]:
    if chunk_length <= 0 or frame_count <= chunk_length:
        return [(0, frame_count)]
    if chunk_overlap < 0:
        raise ValueError("--chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_length:
        raise ValueError("--chunk_overlap must be smaller than --chunk_length")
    step = chunk_length - chunk_overlap
    starts = list(range(0, frame_count, step))
    windows: list[tuple[int, int]] = []
    for start in starts:
        end = min(frame_count, start + chunk_length)
        if windows and end <= windows[-1][1]:
            continue
        windows.append((start, end))
        if end >= frame_count:
            break
    return windows


def prepare_window_frames(frames: list[Path], start: int, end: int, chunk_dir: Path) -> Path:
    frames_dir = chunk_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for frame in frames[start:end]:
        link = frames_dir / frame.name
        link.symlink_to(frame.resolve())
    return frames_dir


def load_objects(path: Path, max_objects: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    raw = payload.get("objects", []) if isinstance(payload, dict) else payload
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            name, raw_prompts = item, [item]
        else:
            name = str(item.get("name") or item.get("label") or item.get("slug") or "object")
            raw_prompts = (
                item.get("prompts")
                or item.get("raw_prompts")
                or item.get("raw_prompt")
                or [name]
            )
            if isinstance(raw_prompts, str):
                raw_prompts = [raw_prompts]
        slug = str(item.get("slug") if isinstance(item, dict) and item.get("slug") else name.lower().replace(" ", "_"))
        if slug in seen:
            continue
        seen.add(slug)
        output.append({"name": name, "slug": slug, "raw_prompts": [str(x) for x in raw_prompts]})
        if max_objects and len(output) >= max_objects:
            break
    return output


def stitch_tracks(local_tracks: list[dict[str, Any]], max_gap: int) -> list[dict[str, Any]]:
    """Link per-window tracks of one category into episode tracks on overlapping frames."""
    global_tracks: list[dict[str, Any]] = []
    by_window: dict[int, list[dict[str, Any]]] = {}
    for track in local_tracks:
        by_window.setdefault(int(track["window_start"]), []).append(track)
    for window_start in sorted(by_window):
        previous_tracks = list(global_tracks)
        for track in sorted(by_window[window_start], key=lambda t: (str(t["class_slug"]), int(t["native_obj_id"]))):
            detections = track.get("detections", {})
            if not detections:
                continue
            best_index: int | None = None
            best_score = 0.0
            for index, existing in enumerate(previous_tracks):
                if existing["class_slug"] != track["class_slug"]:
                    continue
                common = sorted(set(existing["detections"]).intersection(detections))
                ious: list[float] = []
                # Spatially distinct candidates cannot have overlapping
                # masks.  Reject them from boxes first to avoid tens of
                # thousands of unnecessary 1920x1200 PNG decodes.
                box_ious = [
                    bbox_iou(
                        existing["detections"][frame_index]["box"],
                        detections[frame_index]["box"],
                    )
                    for frame_index in common
                ]
                if box_ious and float(np.median(box_ious)) <= 0.01:
                    continue
                for frame_index in common:
                    mask_a = detection_mask(existing["detections"][frame_index])
                    mask_b = detection_mask(detections[frame_index])
                    ious.append(mask_iou(mask_a, mask_b))
                if ious:
                    score = float(np.median(ious))
                    if score > best_score:
                        best_score = score
                        best_index = index
                    continue
                prev_indices = sorted(existing["detections"])
                curr_indices = sorted(detections)
                if not prev_indices or not curr_indices:
                    continue
                gap = curr_indices[0] - prev_indices[-1]
                if 0 <= gap <= max(1, max_gap):
                    dist = float(
                        np.linalg.norm(
                            detection_center(existing["detections"][prev_indices[-1]])
                            - detection_center(detections[curr_indices[0]])
                        )
                    )
                    if dist <= 75.0:
                        score = 0.25 + max(0.0, 75.0 - dist) / 300.0
                        if score > best_score:
                            best_score = score
                            best_index = index
            if best_index is not None and best_score >= 0.25:
                target = global_tracks[best_index]
            else:
                target = {
                    "class_slug": track["class_slug"],
                    "category": track["category"],
                    "raw_prompt": track["raw_prompt"],
                    "native_obj_id": len(global_tracks),
                    "detections": {},
                }
                global_tracks.append(target)
            for frame_index, detection in detections.items():
                old = target["detections"].get(frame_index)
                if old is None or float(detection.get("score", 0.0)) >= float(old.get("score", 0.0)):
                    target["detections"][frame_index] = detection
    return global_tracks


def select_kept_tracks(tracks: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Drop short low-quality tracks and keep the strongest bounded set of episode tracks."""
    # Assign compact canonical IDs only after quality filtering, so IDs are
    # stable for this episode and independent of prompt order/model internals.
    kept: list[dict[str, Any]] = []
    for track in tracks:
        detections = [track["detections"][i] for i in sorted(track["detections"])]
        if not detections:
            continue
        indices = sorted(track["detections"])
        duration_sec = len(detections) / args.fps
        span_sec = (indices[-1] - indices[0] + 1) / args.fps
        visible_ratio = len(detections) / max(1, indices[-1] - indices[0] + 1)
        scores = [float(d["score"]) for d in detections]
        areas = [int(d["area"]) for d in detections]
        mean_score = float(np.mean(scores))
        median_area = int(np.median(areas))
        high_quality_short = mean_score >= args.short_score and median_area >= args.short_median_area
        if duration_sec < args.min_duration_sec and not high_quality_short:
            continue
        track["detections"] = detections
        track["track_quality"] = {
            "visible_frames": len(detections),
            "duration_sec": duration_sec,
            "span_sec": span_sec,
            "visible_ratio": visible_ratio,
            "mean_score": mean_score,
            "median_area": median_area,
            "kept_reason": "duration" if duration_sec >= args.min_duration_sec else "short_high_quality",
        }
        kept.append(track)

    # A worker owns exactly one prompt.  Generic instance annotation keeps a
    # bounded set of strongest global tracks.  Long EE traces retain temporal
    # fragments because dropping a late fragment would create a false missing
    # tail; the downstream per-frame geometric selector resolves duplicates.
    kept.sort(
        key=lambda t: (
            int(t["track_quality"]["visible_frames"]),
            float(t["track_quality"]["mean_score"]),
            int(t["track_quality"]["median_area"]),
            -int(t["native_obj_id"]),
        ),
        reverse=True,
    )
    if not args.retain_track_fragments:
        kept = kept[: args.max_instances_per_prompt]
    kept.sort(key=lambda t: (t["class_slug"], int(t["native_obj_id"])))
    return kept


def build_manifest(kept: list[dict[str, Any]], args: argparse.Namespace, frames: list[Path],
                  windows: list[tuple[int, int]]) -> dict[str, Any]:
    """Describe the kept tracks in the manifest shape consumed by the Parquet adapter."""
    objects_out: dict[str, dict[str, Any]] = {}
    for track_id, track in enumerate(kept):
        track["track_id"] = track_id
        entry = {
            "instance_id": f"sam31_obj_{track['native_obj_id']:05d}",
            "track_id": track_id,
            "raw_prompt": track["raw_prompt"],
            "num_frames": len(track["detections"]),
            "first_frame": track["detections"][0]["frame"],
            "last_frame": track["detections"][-1]["frame"],
            "mask_dir": (str(Path(track["detections"][0]["mask"]).parent)
                         if args.mask_storage == "png" else ""),
            "track_quality": track["track_quality"],
            "detections": track["detections"],
        }
        obj = objects_out.setdefault(
            track["class_slug"],
            {
                "class_slug": track["class_slug"],
                "name": track["category"],
                "raw_prompt": track["raw_prompt"],
                "instances": [],
            },
        )
        obj["instances"].append(entry)
    manifest = {
        "backend": "sam31_native_multiplex_video_tracking",
        "schema": "sam31_multiplex_instance_tracks",
        "fps": args.fps,
        "source_frames": str(args.frames_dir),
        "params": {
            "frames_dir": str(args.frames_dir),
            "object_list": str(args.object_list),
            "out_dir": str(args.out_dir),
            "sam3_ckpt": str(args.sam3_ckpt),
            "bpe_path": str(args.bpe_path),
            "max_objects": args.max_objects,
            "max_num_objects": args.max_num_objects,
            "max_instances_per_prompt": args.max_instances_per_prompt,
            "multiplex_count": args.multiplex_count,
            "grounding_batch_size": args.grounding_batch_size,
            "fps": args.fps,
            "min_area": args.min_area,
            "new_det_thresh": args.new_det_thresh,
            "min_duration_sec": args.min_duration_sec,
            "short_score": args.short_score,
            "short_median_area": args.short_median_area,
            "output_prob_thresh": args.output_prob_thresh,
            "seed_search_frames": args.seed_search_frames,
            "seed_search_stride": args.seed_search_stride,
            "chunk_length": args.chunk_length,
            "chunk_overlap": args.chunk_overlap,
            "num_windows": len(windows),
            "use_fa3": args.use_fa3,
            "resume": args.resume,
            "window_shard_count": args.window_shard_count,
            "assemble_only": args.assemble_only,
            "retain_track_fragments": args.retain_track_fragments,
            "mask_storage": args.mask_storage,
        },
        "objects": [
            obj | {"num_instances": len(obj["instances"])}
            for obj in objects_out.values()
        ],
    }
    return manifest


def main(argv: list[str] | None = None, predictor_factory: Any = None) -> None:
    """Track prompts, optionally reusing a predictor owned by a resident worker."""
    # PT may inject torch-distributed variables as empty strings. SAM3 imports
    # them with int(), so an empty value crashes before model construction.
    for key, value in {
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
        "GROUP_RANK": "0", "LOCAL_WORLD_SIZE": "1",
    }.items():
        if not os.environ.get(key):
            os.environ[key] = value
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_dir", required=True, type=Path)
    parser.add_argument("--object_list", required=True, type=Path) 
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--sam3_ckpt", required=True)
    parser.add_argument("--bpe_path", required=True)
    parser.add_argument("--max_objects", type=int, default=9)
    parser.add_argument("--max_num_objects", type=int, default=6)
    parser.add_argument(
        "--max_instances_per_prompt", type=int, default=6,
        help="hard cap on accepted instances for this prompt",
    )
    parser.add_argument("--multiplex_count", type=int, default=16)
    parser.add_argument(
        "--grounding_batch_size",
        type=int,
        default=int(os.environ.get("SAM31_GROUNDING_BATCH_SIZE", "2")),
        help="frames processed together by the SAM segmentation head; lower values reduce VRAM",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--new_det_thresh", type=float, default=0.65,
                        help="minimum detection score for initializing a new instance")
    parser.add_argument("--min_area", type=int, default=350)
    parser.add_argument("--min_duration_sec", type=float, default=0.25)
    parser.add_argument("--short_score", type=float, default=0.75)
    parser.add_argument("--short_median_area", type=int, default=350)
    parser.add_argument("--output_prob_thresh", type=float, default=0.5)
    parser.add_argument(
        "--seed_search_frames", type=int, default=12,
        help="scan the first N frames for a reliable text-prompt seed (0 disables)",
    )
    parser.add_argument(
        "--seed_search_stride", type=int, default=2,
        help="stride used by the initial seed search",
    )
    parser.add_argument(
        "--chunk_length",
        type=int,
        default=int(os.environ.get("SAM31_CHUNK_LENGTH", "512")),
        help="frames per SAM session; <=0 keeps the historical full-episode session",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=int(os.environ.get("SAM31_CHUNK_OVERLAP", "64")),
        help="overlap frames used to stitch adjacent chunk tracks",
    )
    parser.add_argument("--use_fa3", action="store_true", help="enable FlashAttention 3 when available")
    parser.add_argument("--mask_storage", choices=("png", "rle"), default="png")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed per-window checkpoints from the output directory",
    )
    parser.add_argument("--window_shard_count", type=int, default=1)
    parser.add_argument("--window_shard_index", type=int, default=0)
    parser.add_argument(
        "--assemble_only",
        action="store_true",
        help="assemble a final manifest from completed window checkpoints without CUDA",
    )
    parser.add_argument(
        "--retain_track_fragments",
        action="store_true",
        help=(
            "retain all quality-filtered temporal fragments; useful for long EE traces "
            "where per-frame geometry resolves duplicate fragments"
        ),
    )
    args = parser.parse_args(argv)
    if not 1 <= args.max_instances_per_prompt <= 6:
        parser.error("--max_instances_per_prompt must be between 1 and 6")
    if not 0 <= args.new_det_thresh <= 1:
        parser.error("--new_det_thresh must be between 0 and 1")
    if args.grounding_batch_size < 1:
        parser.error("--grounding_batch_size must be positive")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.chunk_length > 0 and args.chunk_overlap >= args.chunk_length:
        parser.error("--chunk_overlap must be smaller than --chunk_length")
    if args.window_shard_count < 1:
        parser.error("--window_shard_count must be positive")
    if not 0 <= args.window_shard_index < args.window_shard_count:
        parser.error("--window_shard_index must be in [0, --window_shard_count)")
    if args.assemble_only and not args.resume:
        parser.error("--assemble_only requires --resume")

    frames = sorted(
        p for p in args.frames_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not frames:
        raise RuntimeError(f"no frames found: {args.frames_dir}")
    objects = load_objects(args.object_list, args.max_objects)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    predictor = None
    if not args.assemble_only:
        factory = predictor_factory
        if factory is None:
            from sam3.model_builder import build_sam3_multiplex_video_predictor

            factory = build_sam3_multiplex_video_predictor
        predictor = factory(
            checkpoint_path=args.sam3_ckpt,
            bpe_path=args.bpe_path,
            max_num_objects=args.max_num_objects,
            multiplex_count=args.multiplex_count,
            batched_grounding_batch_size=args.grounding_batch_size,
            use_fa3=args.use_fa3,
            use_rope_real=True,
            compile=False,
            warm_up=False,
            async_loading_frames=False,
            default_output_prob_thresh=args.output_prob_thresh,
        )
        if args.new_det_thresh != 0.65:
            predictor.model.new_det_thresh = args.new_det_thresh
    windows = make_windows(len(frames), args.chunk_length, args.chunk_overlap)
    logger.info("[sam31-multiplex] frames={} windows={} chunk_length={} chunk_overlap={}",
                len(frames), len(windows), args.chunk_length, args.chunk_overlap)

    def output_quality(outputs: dict[str, Any]) -> float:
        """Score a prompt result without writing masks to disk."""
        seed_ids = as_numpy(outputs.get("out_obj_ids", [])).reshape(-1)
        seed_masks = as_numpy(outputs.get("out_binary_masks", []))
        seed_probs = as_numpy(
            outputs.get("out_probs", np.zeros(len(seed_ids)))
        ).reshape(-1)
        quality = 0.0
        if seed_masks.ndim == 3 and seed_masks.shape[0] == len(seed_ids):
            for pos in range(len(seed_ids)):
                area = int(seed_masks[pos].astype(bool).sum())
                if area >= args.min_area:
                    probability = float(seed_probs[pos]) if pos < len(seed_probs) else 0.0
                    quality += max(0.0, probability) * float(np.log1p(area))
        return quality

    def close_session(session_id: str | None) -> None:
        if session_id is None:
            return
        if predictor_factory is not None:
            predictor.handle_request({"type": "close_session", "session_id": session_id})
            return
        try:
            predictor.handle_request({"type": "close_session", "session_id": session_id})
        finally:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def write_outputs_to_tracks(
        *,
        outputs: dict[str, Any],
        local_frame_index: int,
        window_start: int,
        slug: str,
        category: str,
        raw_prompt: str,
        tracks: dict[tuple[int, int], dict[str, Any]],
    ) -> None:
        global_frame_index = window_start + local_frame_index
        if not 0 <= global_frame_index < len(frames):
            return
        obj_ids = as_numpy(outputs.get("out_obj_ids", [])).reshape(-1)
        masks = as_numpy(outputs.get("out_binary_masks", []))
        probs = as_numpy(outputs.get("out_probs", np.zeros(len(obj_ids)))).reshape(-1)
        if masks.ndim != 3 or masks.shape[0] != len(obj_ids):
            return
        for position, native_id in enumerate(obj_ids.tolist()):
            mask = masks[position].astype(bool)
            area = int(mask.sum())
            if area < args.min_area:
                continue
            native_id = int(native_id)
            key = (window_start, slug, native_id)
            track = tracks.setdefault(
                key,
                {
                    "class_slug": slug,
                    "category": category,
                    "raw_prompt": raw_prompt,
                    "native_obj_id": native_id,
                    "detections": {},
                    "window_start": window_start,
                },
            )
            local_instance_id = f"w{window_start:06d}_n{native_id:05d}"
            track_dir = args.out_dir / slug / f"sam31_obj_{local_instance_id}"
            mask_path = track_dir / f"{frames[global_frame_index].stem}.png"
            stored_mask = mask_record(mask, mask_path, args.mask_storage)
            mask_ys, mask_xs = np.nonzero(mask)
            box = ([float(mask_xs.min()), float(mask_ys.min()), float(mask_xs.max() + 1), float(mask_ys.max() + 1)]
                   if mask_xs.size else [0.0, 0.0, 0.0, 0.0])
            track["detections"][global_frame_index] = {
                "frame": frames[global_frame_index].name,
                **stored_mask,
                "score": float(probs[position]) if position < len(probs) else 0.0,
                "area": area,
                "box": box,
                "centroid": [
                    float(mask_xs.mean()),
                    float(mask_ys.mean()),
                ],
                "visible": True,
            }

    def process_window(
        obj: dict[str, Any],
        window_index: int,
        window_start: int,
        window_end: int,
        chunk_frames_dir: Path,
    ) -> list[dict[str, Any]]:
        if predictor is None:
            raise RuntimeError("SAM predictor is unavailable in --assemble_only mode")
        category = str(obj["name"])
        slug = str(obj["slug"])
        raw_prompts = [str(p) for p in obj.get("raw_prompts", []) if str(p).strip()]
        raw_prompt = " | ".join(raw_prompts or [category])
        prompt_text = category
        chunk_len = window_end - window_start
        session_id = None
        tracks: dict[tuple[int, int], dict[str, Any]] = {}
        writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam-mask-writer")
        pending_masks: deque[Future[None]] = deque()
        try:
            session_id = predictor.handle_request(
                {
                    "type": "start_session",
                    "resource_path": str(chunk_frames_dir),
                    "offload_video_to_cpu": True,
                    "offload_state_to_cpu": True,
                }
            )["session_id"]
            seed_candidates = [0]
            if args.seed_search_frames > 0:
                limit = min(chunk_len, args.seed_search_frames)
                stride = max(1, args.seed_search_stride)
                seed_candidates = list(range(0, limit, stride))
                if limit > 1 and (limit - 1) not in seed_candidates:
                    seed_candidates.append(limit - 1)
            best_seed = 0
            best_seed_quality = -1.0
            logger.info("[sam31-multiplex] prompt={!r} window={} frames={}:{} seed_candidates={}",
                        category, window_index, window_start, window_end, seed_candidates)
            for seed_frame in seed_candidates:
                seed_response = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": seed_frame,
                        "text": prompt_text,
                        "output_prob_thresh": args.output_prob_thresh,
                    }
                )
                quality = output_quality(seed_response["outputs"])
                logger.info("[sam31-multiplex] window={} seed frame={} quality={:.3f}",
                            window_index, seed_frame, quality)
                if quality > best_seed_quality:
                    best_seed_quality = quality
                    best_seed = seed_frame

            if best_seed_quality <= 0.0:
                probe_response = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": prompt_text,
                        "output_prob_thresh": args.output_prob_thresh,
                    }
                )
                probe_quality = output_quality(probe_response["outputs"])
                probe_seed = 0 if probe_quality > 0.0 else None
                probe_stream = predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": "forward",
                        "start_frame_index": 0,
                        "max_frame_num_to_track": max(0, chunk_len - 1),
                        "output_prob_thresh": args.output_prob_thresh,
                    }
                )
                try:
                    try:
                        for probe_item in probe_stream:
                            frame_quality = output_quality(probe_item["outputs"])
                            if probe_seed is None and frame_quality > 0.0:
                                probe_seed = int(probe_item["frame_index"])
                                logger.info("[sam31-multiplex] window={} probe first_valid_frame={} quality={:.3f}",
                                            window_index, probe_seed, frame_quality)
                                break
                    except (RuntimeError, AssertionError, IndexError) as exc:
                        logger.warning("[sam31-multiplex] window={} probe propagation stopped: {}",
                                       window_index, exc)
                finally:
                    probe_stream.close()
                if probe_seed is not None:
                    best_seed = probe_seed
                    best_seed_quality = max(best_seed_quality, probe_quality)
                else:
                    logger.warning("[sam31-multiplex] probe found no valid mask for {!r} in window={}; skip this window",
                                   category, window_index)
                    return []

            response = predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": best_seed,
                    "text": prompt_text,
                    "output_prob_thresh": args.output_prob_thresh,
                }
            )
            written = 0

            def emit(local_frame_index: int, outputs: dict[str, Any]) -> None:
                """Write one frame's masks straight to disk.

                Buffering a whole chunk of ``out_binary_masks`` would put the
                full-resolution mask stack for every propagated frame in host
                RAM, which reintroduces the OOM that chunking removes.
                """
                nonlocal written
                if not 0 <= local_frame_index < chunk_len:
                    return
                # Snapshot CPU arrays before advancing the predictor: its output
                # buffers may be reused. One ordered writer overlaps RLE/geometry
                # with GPU propagation without retaining an entire video.
                if len(pending_masks) >= 4:
                    pending_masks.popleft().result()
                snapshot = {name: as_numpy(outputs[name]).copy()
                            for name in ("out_obj_ids", "out_binary_masks", "out_probs") if name in outputs}
                pending_masks.append(writer.submit(write_outputs_to_tracks,
                    outputs=snapshot,
                    local_frame_index=local_frame_index,
                    window_start=window_start,
                    slug=slug,
                    category=category,
                    raw_prompt=raw_prompt,
                    tracks=tracks,
                ))
                written += 1

            emit(int(response["frame_index"]), response["outputs"])

            def collect_propagation(direction: str, max_track: int) -> None:
                if max_track <= 0:
                    return
                received_frames = 0
                try:
                    for item in predictor.handle_stream_request(
                        {
                            "type": "propagate_in_video",
                            "session_id": session_id,
                            "propagation_direction": direction,
                            "start_frame_index": best_seed,
                            "max_frame_num_to_track": max_track,
                            "output_prob_thresh": args.output_prob_thresh,
                        }
                    ):
                        received_frames += 1
                        emit(int(item["frame_index"]), item["outputs"])
                except (RuntimeError, AssertionError, IndexError) as exc:
                    message = str(exc)
                    failure_context = (
                        f"SAM propagation failed: prompt={category!r} window={window_index} "
                        f"frames={window_start}:{window_end} direction={direction} "
                        f"seed={best_seed} received_frames={received_frames}: {exc}"
                    )
                    if isinstance(exc, AssertionError):
                        message = "native tracker assertion (likely empty mask tensor)"
                    elif isinstance(exc, IndexError):
                        message = "native tracker IndexError (empty terminal chunk)"
                    elif message == "No points are provided; please add points first":
                        # Keep the seed and already emitted masks for this known
                        # condition-loss case, even when the stream emitted none.
                        # The opposite direction starts from a reset session.
                        message = "native tracker lost conditioning frames"
                    elif not any(token in message for token in ("existing size", "max_num_objects", "out of bounds", "size of tensor", "batch2")):
                        raise RuntimeError(failure_context) from exc
                    logger.warning("[sam31-multiplex] window={} {} propagation stopped after {} written frames: {}",
                                   window_index, direction, written, exc)

            collect_propagation("backward", best_seed)
            predictor.handle_request({"type": "reset_session", "session_id": session_id})
            response = predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": best_seed,
                    "text": prompt_text,
                    "output_prob_thresh": args.output_prob_thresh,
                }
            )
            emit(int(response["frame_index"]), response["outputs"])
            collect_propagation("forward", max(0, chunk_len - best_seed - 1))
        finally:
            try:
                for pending_mask in pending_masks:
                    pending_mask.result()
            finally:
                writer.shutdown(wait=True)
                close_session(session_id)
        return list(tracks.values())

    local_tracks: list[dict[str, Any]] = []
    checkpoint_root = args.out_dir / ".window_checkpoints"
    if args.resume:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
    for obj in objects:
        for window_index, (window_start, window_end) in enumerate(windows):
            if (
                not args.assemble_only
                and window_index % args.window_shard_count != args.window_shard_index
            ):
                continue
            checkpoint_path = checkpoint_root / (
                f"{obj['slug']}_w{window_start:06d}_{window_end:06d}.json"
            )
            checkpoint_signature = {
                "version": 1,
                "mask_storage": args.mask_storage,
                "source_frames": str(args.frames_dir.resolve()),
                "sam3_ckpt": args.sam3_ckpt,
                "bpe_path": args.bpe_path,
                "grounding_batch_size": args.grounding_batch_size,
                "use_fa3": args.use_fa3,
                "prompt": str(obj["name"]),
                "window_start": window_start,
                "window_end": window_end,
                "min_area": args.min_area,
                "new_det_thresh": args.new_det_thresh,
                "output_prob_thresh": args.output_prob_thresh,
                "seed_search_frames": args.seed_search_frames,
                "seed_search_stride": args.seed_search_stride,
                "max_instances_per_prompt": args.max_instances_per_prompt,
                "multiplex_count": args.multiplex_count,
            }
            if args.resume and checkpoint_path.is_file():
                cached = json.loads(checkpoint_path.read_text())
                if cached.get("signature") == checkpoint_signature:
                    cached_tracks = cached.get("tracks", [])
                    for track in cached_tracks:
                        track["detections"] = {
                            int(key): value
                            for key, value in track.get("detections", {}).items()
                        }
                    local_tracks.extend(cached_tracks)
                    logger.info("[sam31-multiplex] resume window={} frames={}:{} tracks={}",
                                window_index, window_start, window_end, len(cached_tracks))
                    continue
            if args.assemble_only:
                raise RuntimeError(
                    f"missing or incompatible window checkpoint: {checkpoint_path}"
                )
            with tempfile.TemporaryDirectory(prefix="sam31-window-") as tmp:
                started = time.monotonic()
                chunk_frames_dir = prepare_window_frames(
                    frames, window_start, window_end, Path(tmp)
                )
                window_tracks = process_window(
                    obj, window_index, window_start, window_end, chunk_frames_dir
                )
                local_tracks.extend(window_tracks)
                logger.info("SAM prompt={} window={} frames={} seconds={:.3f}",
                            obj["name"], window_index, window_end - window_start,
                            time.monotonic() - started)
            if args.resume:
                checkpoint_payload = {
                    "signature": checkpoint_signature,
                    "tracks": window_tracks,
                }
                temporary_path = checkpoint_path.with_suffix(".json.tmp")
                temporary_path.write_text(
                    json.dumps(checkpoint_payload, ensure_ascii=False) + "\n"
                )
                temporary_path.replace(checkpoint_path)
                logger.info("[sam31-multiplex] checkpoint window={} frames={}:{} tracks={}",
                            window_index, window_start, window_end, len(window_tracks))

    if args.window_shard_count > 1 and not args.assemble_only:
        logger.info("[sam31-multiplex] window shard complete index={} count={} processed_tracks={}",
                    args.window_shard_index, args.window_shard_count, len(local_tracks))
        return

    tracks = stitch_tracks(local_tracks, args.chunk_overlap)
    kept = select_kept_tracks(tracks, args)
    manifest = build_manifest(kept, args, frames, windows)
    (args.out_dir / "instance_mask_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    logger.info("[sam31-multiplex] done backend={} frames={} categories={} tracks={}",
                manifest["backend"], len(frames), len(manifest["objects"]), len(kept))

if __name__ == "__main__":
    main()
