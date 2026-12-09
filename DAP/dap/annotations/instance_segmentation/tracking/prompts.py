"""Expand VLM prompts and merge independently tracked object manifests."""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any




def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "object"


def load_prompt_tasks(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    raw_objects = payload.get("objects", []) if isinstance(payload, dict) else payload
    tasks: list[dict[str, Any]] = []
    used_slugs: set[str] = set()

    for object_index, raw in enumerate(raw_objects, start=1):
        if isinstance(raw, str):
            item: dict[str, Any] = {"id": object_index, "name": raw}
        else:
            item = dict(raw)
        name = str(item.get("name") or item.get("label") or item.get("slug") or f"object_{object_index}")
        prompts = item.get("prompts") or item.get("raw_prompts") or item.get("raw_prompt") or [name]
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = [str(prompt).strip() for prompt in prompts if str(prompt).strip()]
        if not prompts:
            prompts = [name]

        base_slug = slugify(str(item.get("slug") or name))
        for prompt_index, prompt in enumerate(prompts):
            task_slug = base_slug if len(prompts) == 1 else f"{base_slug}__prompt_{prompt_index:02d}"
            if task_slug in used_slugs:
                task_slug = f"{task_slug}__object_{object_index:03d}"
            used_slugs.add(task_slug)
            task = copy.deepcopy(item)
            task.update(
                {
                    "id": int(item.get("id", object_index)),
                    # The worker's actual text prompt is the task name.  This
                    # also makes the prompt visible in the output manifest.
                    "name": prompt,
                    "slug": task_slug,
                    "prompts": [prompt],
                    "raw_prompts": [prompt],
                    "source_object_name": name,
                    "source_object_index": object_index,
                    "prompt_index": prompt_index,
                }
            )
            tasks.append(task)
    return tasks


def merge_manifests(
    manifests: list[Path],
    *,
    output_path: Path,
    args: argparse.Namespace,
    gpu_assignments: dict[str, str],
) -> None:
    objects: list[dict[str, Any]] = []
    global_track_id = 0
    for manifest_path in manifests:
        payload = json.loads(manifest_path.read_text())
        for raw_object in payload.get("objects", []):
            obj = copy.deepcopy(raw_object)
            instances = []
            for raw_instance in obj.get("instances", []):
                instance = copy.deepcopy(raw_instance)
                instance["source_track_id"] = instance.get("track_id")
                instance["track_id"] = global_track_id
                global_track_id += 1
                instances.append(instance)
            obj["instances"] = instances
            obj["num_instances"] = len(instances)
            obj["gpu"] = gpu_assignments.get(str(obj.get("class_slug", "")))
            objects.append(obj)

    merged = {
        "backend": "sam31_prompt_parallel",
        "schema": "sam31_prompt_parallel_instance_tracks",
        "fps": args.fps,
        "source_frames": str(args.frames_dir),
        "params": {
            "object_list": str(args.object_list),
            "gpus": sorted(set(gpu_assignments.values())),
            "prompt_count": len(manifests),
            "max_instances_per_prompt": args.max_instances_per_prompt,
            "multiplex_count": args.multiplex_count,
            "min_area": args.min_area,
            "min_duration_sec": args.min_duration_sec,
            "output_prob_thresh": args.output_prob_thresh,
            "seed_search_frames": args.seed_search_frames,
            "seed_search_stride": args.seed_search_stride,
            "grounding_batch_size": args.grounding_batch_size,
            "chunk_length": args.chunk_length,
            "chunk_overlap": args.chunk_overlap,
        },
        "objects": objects,
        "num_prompts": len(manifests),
        "num_instances": global_track_id,
    }
    write_json(output_path, merged)
