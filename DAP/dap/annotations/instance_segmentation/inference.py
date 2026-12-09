"""Episode tracking using node-owned VLM and SAM model processes."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any
from collections.abc import Callable

from loguru import logger

from dap.annotations.instance_segmentation.records import (
    EpisodeFrames, EpisodeAnnotation, normalized_xyxy, read_sam_prompts,
)
from dap.annotations.instance_segmentation.resident import ResidentClient
from dap.annotations.instance_segmentation.tracking.sam import make_windows
from dap.annotations.instance_segmentation.tracking.prompts import (
    load_prompt_tasks, merge_manifests, write_json,
)


def tracking_options(frames: Path, inventory: Path, fps: float) -> argparse.Namespace:
    """Mirror the existing shell tracker's parameters without changing model semantics."""
    return argparse.Namespace(
        frames_dir=frames, object_list=inventory, fps=fps,
        max_instances_per_prompt=int(os.environ.get("SAM31_MAX_INSTANCES_PER_PROMPT", "6")),
        multiplex_count=int(os.environ.get("SAM31_MULTIPLEX_COUNT", "16")),
        grounding_batch_size=int(os.environ.get("SAM31_GROUNDING_BATCH_SIZE", "2")),
        new_det_thresh=float(os.environ.get("SAM31_NEW_DET_THRESH", "0.65")),
        min_area=int(os.environ.get("SAM3_MIN_AREA", "350")),
        min_duration_sec=float(os.environ.get("TRACK_MIN_DURATION_SEC", "0.25")),
        short_score=float(os.environ.get("SHORT_TRACK_SCORE", "0.75")),
        short_median_area=int(os.environ.get("SHORT_TRACK_MEDIAN_AREA", "350")),
        output_prob_thresh=float(os.environ.get("SAM31_OUTPUT_PROB_THRESH", "0.5")),
        seed_search_frames=int(os.environ.get("SAM31_SEED_SEARCH_FRAMES", "12")),
        seed_search_stride=int(os.environ.get("SAM31_SEED_SEARCH_STRIDE", "2")),
        chunk_length=int(os.environ.get("SAM31_CHUNK_LENGTH", "512")),
        chunk_overlap=int(os.environ.get("SAM31_CHUNK_OVERLAP", "64")),
    )


def manifest_rows(manifest: dict[str, Any], frames: list[Path]) -> list[list[dict[str, Any]]]:
    """Transfer inline compressed RLE to the original Arrow schema without decoding it."""
    positions = {path.name: index for index, path in enumerate(frames)}
    rows: list[list[dict[str, Any]]] = [[] for _ in frames]
    for obj in manifest["objects"]:
        for instance in obj["instances"]:
            for detection in instance["detections"]:
                height, width = detection["mask_height"], detection["mask_width"]
                rows[positions[detection["frame"]]].append({
                    "track_id": int(instance["track_id"]),
                    "category_id": None,
                    "category": obj["name"],
                    "raw_prompt": instance.get("raw_prompt") or obj["name"],
                    "bbox_xyxy_norm": normalized_xyxy(detection["box"], width, height),
                    "area": int(detection["area"]),
                    "score": float(detection["score"]),
                    "mask_height": height,
                    "mask_width": width,
                    "mask_rle": detection["mask_rle"].encode("ascii"),
                    "visible": True,
                })
    return rows


def annotate_episode(ep: EpisodeFrames, work: Path, fps: float = 30.0, *,
                     client_factory: Callable[[str], ResidentClient],
                     inventory_path: Path | None = None, inventory_prompt: str | None = None) -> EpisodeAnnotation:
    """Run VLM then window-major SAM with persistent, per-GPU model processes."""
    import json

    started = time.monotonic()
    out = work / "instance_segmentation"
    out.mkdir(parents=True, exist_ok=True)
    resources = Path(os.environ.get("ANNO_RESOURCE_ROOT", str(Path(__file__).resolve().parents[3])))
    inventory = inventory_path or (Path(os.environ["OBJECT_LIST"]) if os.environ.get("OBJECT_LIST") else out / "vlm_inventory.json")
    if os.environ.get("OBJECT_LIST") and not inventory.is_file():
        raise FileNotFoundError(f"object list does not exist: {inventory}")
    if not inventory.is_file():
        from dap.annotations.instance_segmentation.inventory import prompt_arguments

        vlm_args = ["--frames_dir", str(ep.frames_dir), "--out_json", str(inventory),
                    "--model_path", os.environ.get("VLM_MODEL_PATH", str(resources / "ckpt/Qwen3-VL-8B-Instruct")),
                    "--num_frames", os.environ.get("VLM_NUM_FRAMES", "12"),
                    "--image_max_side", os.environ.get("VLM_IMAGE_MAX_SIDE", "1024"),
                    "--max_new_tokens", os.environ.get("VLM_MAX_NEW_TOKENS", "256"),
                    "--max_objects", os.environ.get("VLM_MAX_OBJECTS", "10")]
        vlm_args += prompt_arguments(inventory_prompt, out / "inventory_prompt.txt")
        client_factory("vlm").request({"argv": vlm_args})
    vlm_seconds = time.monotonic() - started
    tasks = load_prompt_tasks(inventory)
    frames = sorted(path for path in ep.frames_dir.iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(frames) != ep.frame_count:
        raise ValueError(f"episode frame count mismatch: {len(frames)} != {ep.frame_count}")
    args = tracking_options(ep.frames_dir, inventory, fps)
    raw_out = out / "masks_instances_multiplex_raw"
    manifests: list[Path] = []
    jobs: list[list[str]] = []
    for index, task in enumerate(tasks):
        prompt_list = raw_out / "object_lists_by_prompt" / f"{index:04d}_{task['slug']}.json"
        prompt_out = raw_out / "prompt_workers" / task["slug"]
        write_json(prompt_list, [task])
        argv = ["--frames_dir", str(ep.frames_dir), "--object_list", str(prompt_list),
                "--out_dir", str(prompt_out), "--max_objects", "1",
                "--max_num_objects", str(args.max_instances_per_prompt),
                "--sam3_ckpt", os.environ.get("SAM3_CKPT", str(resources / "ckpt/facebook_sam3.1/sam3.1_multiplex.pt")),
                "--bpe_path", os.environ.get("SAM3_BPE", str(resources / "third_party/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")),
                "--mask_storage", "rle", "--resume"]
        for name, value in vars(args).items():
            if name not in {"frames_dir", "object_list", "gpus"}:
                argv.extend([f"--{name}", str(value)])
        if os.environ.get("SAM31_USE_FA3"):
            argv.append("--use_fa3")
        jobs.append(argv)
        manifests.append(prompt_out / "instance_mask_manifest.json")
    sam_start = time.monotonic()
    if jobs:
        windows = make_windows(len(frames), args.chunk_length, args.chunk_overlap)
        client_factory("sam").request({"jobs": jobs, "windows": len(windows)})
    merged_path = raw_out / "instance_mask_manifest.json"
    merge_manifests(manifests, output_path=merged_path, args=args,
                    gpu_assignments={task["slug"]: os.environ.get("CUDA_VISIBLE_DEVICES", "") for task in tasks})
    # Keep the native manifest available for audits with an explicit encoding.
    manifest = json.loads(merged_path.read_text())
    manifest["mask_storage"] = "rle"
    write_json(out / "masks_instances_iterative/instance_mask_manifest.json", manifest)
    rows = manifest_rows(manifest, frames)
    logger.info("Episode={} frames={} prompts={} VLM={:.2f}s SAM+merge={:.2f}s total={:.2f}s",
                ep.episode_index, len(frames), len(tasks), vlm_seconds,
                time.monotonic() - sam_start, time.monotonic() - started)
    return EpisodeAnnotation(rows=rows, vlm_task=read_sam_prompts(inventory))
