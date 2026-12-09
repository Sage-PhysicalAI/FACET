#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from loguru import logger


DEFAULT_MODEL = str(
    Path(__file__).resolve().parents[3] / "ckpt" / "Qwen3-VL-8B-Instruct"
)


# ============================================================
# General robot-manipulation inventory prompt
# ============================================================

DEFAULT_PROMPT = r"""
You are annotating a general-purpose robot manipulation episode. Produce a
PRECISION-FIRST inventory of physical object CATEGORIES that are directly
visible in at least one input image and could be a manipulation target, a
manipulated item, or a clearly task-relevant prop. The result will be used as
text prompts for an instance-segmentation model.

Evidence rules (strict):
1. Use only visual evidence in the supplied images.
2. Add an object only when its shape is recognizably visible. If it is tiny,
   blurred, heavily occluded, a reflection/shadow, or you are unsure whether it
   exists, OMIT it. An empty list is better than a hallucinated category.
3. Check all images before answering and take the union of the confident
   categories. A category seen clearly once is sufficient; do not require the
   object to be present in every frame.

What to include: distinct movable or task-relevant objects such as tools,
containers, parts being assembled, food, packages, toys, plants, or other
objects that a robot could grasp, place, open, close, pour, insert, or use.
An object inside another object is separate only when its own body is visibly
separable. Keep genuinely different object types separate.

What to exclude: robots and robot hardware, including robot/robotic arms,
mechanical arms, manipulators, grippers, end effectors, robot hands, fingers,
wrists, joints, and robot bases. Never list these even when they dominate the
image or hold a target object; list the manipulated object itself instead.
Also exclude people, hands, arms, worn clothing, shadows, reflections,
liquids, printed text, object parts (handles, caps, labels), and background or
fixed scene structure (floor, wall, table, shelf, cabinet, counter). Do not use
placeholder categories such as "object", "thing", "item", "tool",
 "equipment", "miscellaneous", or "unknown". Do not list a
generic object merely because it is plausible or normally present.

Output naming: use one short, common English singular noun phrase per category,
with no instance numbers, counts, colors, materials, or speculative attributes
unless that attribute is essential to distinguish two clearly visible object
types. Do not output synonyms or duplicate categories. Prefer "bottle" over
"glass bottle" when both refer to the same visible category. Never invent a
more specific subtype than the images support.

Return ONLY minified valid JSON, with no markdown or explanation:
{"objects":["category"]}
"""


# ============================================================
# Utility
# ============================================================


def sample_frames(frames: list[Path], count: int) -> list[Path]:
    """Select evenly spaced frames from an ordered list."""
    indices = np.linspace(0, len(frames) - 1, min(count, len(frames)), dtype=int)
    return [frames[index] for index in indices]


def prompt_arguments(prompt: str | None, path: Path) -> list[str]:
    """Write a configured inventory prompt and return the CLI arguments selecting it.

    Args:
        prompt: Domain-specific prompt text, or None for the built-in default.
        path: Scratch file that receives the text for the VLM child process.

    Returns:
        ``["--prompt_file", path]`` when a prompt is given, else an empty list.
    """
    if prompt is None:
        return []
    path.write_text(prompt, encoding="utf-8")
    return ["--prompt_file", str(path)]


def sample_frame_directory(frames_dir: str | Path, count: int) -> list[Path]:
    """Sample evenly spaced source frames from a directory of episode images."""
    frames = sorted(
        path
        for path in Path(frames_dir).iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    return sample_frames(frames, max(1, count))


MAX_INVENTORY_OBJECTS = 14
DEFAULT_INVENTORY_OBJECTS = 10


def normalize_object(name: str) -> str:
    """Fold trivial spelling variants so one object is not prompted twice."""
    text = re.sub(r"[_\-]+", " ", name.strip().lower())
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^(?:a|an|the|some)\s+", "", text)
    text = re.sub(r"\b(\w+?)(?:es|s)\b", r"\1", text)
    return text.strip()


def parse_inventory_text(text: str, max_objects: int = DEFAULT_INVENTORY_OBJECTS) -> dict[str, Any]:
    """Validate VLM JSON and exclude robot hardware before publishing SAM prompts."""
    if type(max_objects) is not int or not 1 <= max_objects <= MAX_INVENTORY_OBJECTS:
        raise ValueError("max_objects must be an integer between 1 and 14")
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(
            "VLM response is not valid JSON; no repair was applied"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("VLM response must be a JSON object")
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise ValueError("VLM inventory must contain an objects list")
    if not all(isinstance(item, str) and item.strip() for item in objects):
        raise ValueError("VLM inventory objects must be non-empty strings")
    kept = [
        item
        for item in objects
        if not re.search(
            r"\b(?:robots?|robotic|arms?|grippers?|manipulators?|"
            r"end[\s_-]*effectors?)\b|机械臂|机械手|夹爪|末端执行器|机器人",
            item.replace("_", " "),
            re.IGNORECASE,
        )
    ]
    # SAM time is linear in prompt count, so a bloated inventory is expensive:
    # one 417-frame episode produced 113 prompts and took 88 GPU-minutes. The
    # inventory is pooled over sampled frames, so the same object reappears
    # under different wording ("red cup" / "red mug"); fold those, then cap.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in kept:
        key = normalize_object(item)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item.strip())
    if len(deduped) > max_objects:
        dropped = deduped[max_objects:]
        preview = ", ".join(dropped[:8]) + (" ..." if len(dropped) > 8 else "")
        logger.info("Capping {} inventory objects to {}; dropped {}: {}",
                    len(deduped), max_objects, len(dropped), preview)
        deduped = deduped[:max_objects]
    return {"objects": deduped}


def generate_vlm_text(
    processor: Any,
    model: Any,
    images: list[Image.Image],
    image_names: list[str],
    instruction: str,
    max_new_tokens: int,
) -> str:
    """Run one deterministic generation pass over independently encoded images."""
    import torch

    content = []
    for idx, (image, name) in enumerate(zip(images, image_names), start=1):
        content.append({"type": "text", "text": f"Input image {idx}: {name}"})
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": instruction})
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[prompt],
        images=images,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.06,
            no_repeat_ngram_size=0,
        )
    generated = output[:, inputs["input_ids"].shape[1] :]
    text = processor.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0]
    raw_text = processor.batch_decode(generated, skip_special_tokens=False)[0]
    logger.info(
        "VLM generation images={} input_tokens={} generated_tokens={} "
        "max_new_tokens={} last_token_id={} eos_token_id={} raw_suffix={!r}",
        image_names, inputs["input_ids"].shape[1], generated.shape[1],
        max_new_tokens,
        generated[0, -1].item() if generated.shape[1] else None,
        model.generation_config.eos_token_id, raw_text[-256:],
    )
    return text


def repair_inventory_text(text: str) -> dict[str, Any]:
    """Salvage the completed prefix of a truncated inventory response.

    Greedy decoding can hit the token budget mid-string on cluttered scenes
    (json.JSONDecodeError: Unterminated string). The objects array is a list
    of independent name strings, so every complete element before the cut is
    still a usable SAM text prompt.
    """
    if "[" not in text:
        raise ValueError("VLM response has no objects array to repair")
    body = text[text.index("[") + 1 :]
    objects: list[str] = []
    for item in re.findall(r'"((?:[^"\\]|\\.)*)"', body):
        try:
            value = json.loads(f'"{item}"')
        except json.JSONDecodeError:
            continue
        value = str(value).strip()
        if value and value not in objects:
            objects.append(value)
    if not objects:
        raise ValueError("VLM response salvage found no complete objects")
    return {"objects": objects}



# ============================================================
# Main
# ============================================================


def main(argv: list[str] | None = None, model_factory: Any = None) -> None:
    """Generate inventory with an optional resident processor/model pair."""

    # This is an independent single-GPU inference process, not a torchrun
    # rank. Normalize empty PT variables before Transformers is imported.
    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "GROUP_RANK": "0",
        "LOCAL_WORLD_SIZE": "1",
    }.items():
        if not os.environ.get(key):
            os.environ[key] = value

    parser = argparse.ArgumentParser()

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--frames_dir",
        help="Directory of source video frames to sample as independent VLM images.",
    )
    input_group.add_argument("--views_json", type=Path, help="Camera-labelled samples for joint inventory.")

    parser.add_argument("--out_json", required=True)

    parser.add_argument("--model_path", default=DEFAULT_MODEL)

    parser.add_argument("--num_frames", type=int, default=12)

    parser.add_argument(
        "--image_max_side",
        type=int,
        default=1024,
        help="Maximum side of each independently encoded VLM frame.",
    )

    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--max_objects", type=int, choices=range(1, MAX_INVENTORY_OBJECTS + 1),
        default=DEFAULT_INVENTORY_OBJECTS, help="Maximum inventory categories after filtering and deduplication (default: 10).",
    )

    parser.add_argument(
        "--prompt_file",
        default="",
        help="Optional UTF-8 inventory prompt file for a domain-specific override.",
    )

    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0:
        parser.error("--max_new_tokens must be positive")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cameras: list[str] = []
    if args.views_json:
        from dap.annotations.instance_segmentation.multiview import read_views

        input_paths, input_names, cameras = read_views(args.views_json)
    else:
        input_paths = sample_frame_directory(args.frames_dir, args.num_frames)
        if not input_paths:
            raise RuntimeError(f"no frames found in {args.frames_dir}")

    input_images = []
    for frame_path in input_paths:
        img = Image.open(frame_path).convert("RGB")
        if args.image_max_side > 0 and max(img.size) > args.image_max_side:
            img.thumbnail(
                (args.image_max_side, args.image_max_side), Image.Resampling.LANCZOS
            )
        input_images.append(img.copy())
    if not cameras:
        input_names = [p.name for p in input_paths]

    if model_factory is None:
        from transformers import AutoProcessor, AutoModelForImageTextToText

        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path, trust_remote_code=True, device_map="auto", torch_dtype="auto"
        )
    else:
        processor, model = model_factory(args.model_path)

    if args.prompt_file:
        inventory_prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    else:
        inventory_prompt = DEFAULT_PROMPT
    # Diagnostics identify the base prompt without storing its text in every response file.
    prompt_sha256 = hashlib.sha256(inventory_prompt.encode("utf-8")).hexdigest()
    if args.max_objects != MAX_INVENTORY_OBJECTS:
        inventory_prompt += (
            f"\nReturn at most {args.max_objects} object categories. If more are visible, prioritize "
            "the manipulated objects, then other clearly task-relevant props."
        )
    if cameras:
        from dap.annotations.instance_segmentation.multiview import JOINT_INSTRUCTION

        inventory_prompt += JOINT_INSTRUCTION
        inventory_prompt += "\nExact visibility keys and required JSON structure: " + json.dumps({
            "objects": [{"name": "category", "visibility": {camera: "uncertain" for camera in cameras}}]
        })
        inventory_prompt += "\nReplace category and visibility states only; preserve every dictionary key exactly."
    responses_path = out_path.with_suffix(".responses.json")
    responses: list[dict[str, Any]] = []

    def parse(text: str) -> dict[str, Any]:
        """Validate one generation with the parser of the selected input mode."""
        if cameras:
            from dap.annotations.instance_segmentation.multiview import parse_inventory

            return parse_inventory(text, cameras, args.max_objects)
        return parse_inventory_text(text, max_objects=args.max_objects)

    def record() -> None:
        """Write the prompt identity and every generation for later diagnosis."""
        responses_path.write_text(json.dumps(
            {"inventory_prompt_sha256": prompt_sha256, "max_objects": args.max_objects,
             "images": input_names, "responses": responses}, indent=2, ensure_ascii=False,
        ))

    for attempt, token_budget in enumerate((args.max_new_tokens, args.max_new_tokens * 8)):
        text = generate_vlm_text(
            processor, model, input_images, input_names, inventory_prompt, token_budget,
        )
        response: dict[str, Any] = {
            "attempt": attempt + 1, "max_new_tokens": token_budget, "text": text,
        }
        responses.append(response)
        try:
            output = parse(text)
        except ValueError as exc:
            response["error"] = str(exc)
            if attempt == 0:
                record()
                continue
            # A truncated object list can be salvaged; missing visibility keys cannot.
            if cameras:
                record()
                raise ValueError("Joint inventory invalid after 2 generations; visibility cannot be salvaged") from exc
            try:
                payload = repair_inventory_text(text)
                output = parse_inventory_text(json.dumps(payload, ensure_ascii=False), max_objects=args.max_objects)
            except ValueError as salvage_error:
                response["salvage_error"] = str(salvage_error)
                record()
                raise ValueError(
                    f"VLM inventory invalid after 2 generations; diagnostics={responses_path}; "
                    f"responses={json.dumps(responses, ensure_ascii=False)}"
                ) from salvage_error
            response["salvaged"] = True
            logger.info("Salvaged {} inventory objects after a {}-token retry",
                        len(output["objects"]), token_budget)
        record()
        if "error" not in response or response.get("salvaged"):
            break

    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    logger.info("Inventory objects={} output={}", len(output["objects"]), args.out_json)


if __name__ == "__main__":
    main()
