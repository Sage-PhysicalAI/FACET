"""Native Flora Captioner loading, native adaptive sampling and target-only prompts."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
from loguru import logger
from PIL import Image

from dap.annotations.keyframe.episode import EpisodeInput


def caption_plans(adapter: Any, segments: list[dict[str, Any]], fps: float) -> list[dict[str, Any]]:
    """Use native nearest-event context while retaining exact source frame boundaries.

    Context selection is performed in frame coordinates to avoid float-second
    rounding at interval endpoints. Processor metadata uses the actual source FPS.
    TARGET is capped at 40 frames (pairs), each context at 12 (groups of four).
    """
    from flora_runtime.subtask_captioning.u2_contract import duration_adaptive_sample

    events = tuple(adapter.TemporalSegment(
        adapter.TimeSpan(float(segment['start_frame']), float(segment['end_frame'] + 1)), {})
        for segment in segments)
    events = adapter.HierarchicalSubtaskSegmenter._with_refreshed_u2_context(events)
    rate = Fraction(str(fps))
    plans = []
    for index, event in enumerate(events):
        context = event.metadata['u2_context']
        blocks = []
        for role, key in (('BEFORE', 'before'), ('TARGET', 'target'), ('AFTER', 'after')):
            span = context.get(key)
            if span is None:
                continue
            start, end = int(span['start_s']), int(span['end_s'])
            is_target = role == 'TARGET'
            factor = 2 if is_target else 4
            if end - start < factor:
                if is_target:
                    raise ValueError(f'Flora Captioner target {index} has too few frames for a temporal pair')
                continue
            indices, receipt = duration_adaptive_sample(start, end,
                source_fps_num=rate.numerator, source_fps_den=rate.denominator,
                sample_fps=8, min_frames=8 if is_target else 4,
                max_frames=40 if is_target else 12, frame_factor=factor)
            blocks.append({'role': role, 'start_frame': start, 'end_frame_exclusive': end,
                           'frame_indices': list(indices), 'sampling_receipt': dict(receipt)})
        plans.append({'event_index': index, 'event_id': f'event_{index:06d}', 'blocks': blocks,
                      'source_fps_num': rate.numerator, 'source_fps_den': rate.denominator})
    return plans


class FloraCaptioner:
    """Keep pinned Captioner weights resident on the child process's visible GPUs."""

    def __init__(self, params: dict[str, Any]) -> None:
        """Load local verified weights with official BF16/FP32 GDN precision."""
        import torch
        from transformers import AutoModelForImageTextToText
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel

        runtime = Path(os.environ['FLORA_RUNTIME_ROOT']).resolve()
        cache = Path(os.environ['FLORA_MODEL_CACHE']).resolve() / 'captioner'
        metadata = cache / '.cache/huggingface/download/config.json.metadata'
        revision_lines = metadata.read_text().splitlines() if metadata.is_file() else []
        if not revision_lines or revision_lines[0] != params['flora_captioner_revision']:
            raise ValueError(f'Local Flora Captioner assets are missing or have a different revision: {cache}')
        sys.path.insert(0, str(runtime))
        self.native = importlib.import_module('batch_utils.models')
        self.adapter = importlib.import_module('batch_utils.bootstrap').production
        self.unified = importlib.import_module('flora_unified.unified_input')
        if self.native.MODELS['captioner']['revision'] != params['flora_captioner_revision']:
            raise ValueError('Captioner revision differs from the pinned Flora runtime manifest')
        self.native.validate_manifest(cache)
        from production_gdn_fix import _keep_native_gdn_fp32
        from verify_gdn import verify

        _keep_native_gdn_fp32(Qwen3_5PreTrainedModel)
        if not torch.cuda.is_available():
            raise RuntimeError('Flora Captioner requires assigned CUDA GPUs')
        memory = {index: f'{max(1, int(torch.cuda.get_device_properties(index).total_memory / 1024 ** 3) - 12)}GiB'
                  for index in range(torch.cuda.device_count())}
        weights = json.loads((cache / 'model.safetensors.index.json').read_text())['weight_map']
        expected_extra = {key for key in weights if '_extra_state' in key}
        self.model, info = AutoModelForImageTextToText.from_pretrained(
            cache, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation={'text_config': 'sdpa', 'vision_config': 'sdpa'},
            device_map='balanced', max_memory=memory, output_loading_info=True)
        if any(info.get(key) for key in ('missing_keys', 'mismatched_keys', 'error_msgs')) or not set(
                info.get('unexpected_keys', [])) <= expected_extra:
            raise RuntimeError('The released Flora Captioner did not load completely')
        devices = self.native.verify_cuda_residency(self.model)
        self.model.eval()
        self.model.generation_config.no_repeat_ngram_size = 4
        self.records = {'revision': params['flora_captioner_revision'], 'gdn': verify(self.model, cache),
            'parameter_devices': devices, 'parameter_dtypes': dict(Counter(str(p.dtype) for p in self.model.parameters())),
            'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'gpu_names': [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]}
        self.processor = self.native.processor('captioner', cache)
        logger.info('Flora Captioner loaded: revision={} gpus={}', params['flora_captioner_revision'], len(memory))

    def caption(self, source: EpisodeInput, segments: list[dict[str, Any]], audit_dir: Path) -> list[str]:
        """Generate sequentially while one CPU producer prepares the next request."""
        plans = caption_plans(self.adapter, segments, source.fps)
        if len(source.instruction.strip()) > 2000:
            raise ValueError('Keep the optional Flora task instruction below 2000 characters')
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / 'caption-model-load.json').write_text(json.dumps(self.records, indent=2))
        captions = []
        audits = []
        with source.frame_source(None) as frames:
            cache: dict[int, tuple[Image.Image, dict[str, Any]]] = {}
            # One producer owns decoding, the bounded image cache and processor.
            # Only the main thread calls the model; no CUDA work is prefetched.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='flora-caption-cpu') as producer:
                pending = producer.submit(self._prepare_request, frames, plans[0], cache, source) if plans else None
                for index, plan in enumerate(plans):
                    started = time.monotonic()
                    assert pending is not None
                    inputs, audit = pending.result()
                    wait_seconds = time.monotonic() - started
                    pending = (producer.submit(self._prepare_request, frames, plans[index + 1], cache, source)
                               if index + 1 < len(plans) else None)
                    generation_started = time.monotonic()
                    caption = self.native.generate(self.model, self.processor, inputs, 512).strip()
                    generation_seconds = time.monotonic() - generation_started
                    if not caption or len(caption.splitlines()) != 1:
                        raise ValueError(f'Flora Captioner event {plan["event_index"]} did not return one instruction line')
                    captions.append(caption)
                    audit.update(caption=caption, seconds=time.monotonic() - started,
                                 request_wait_seconds=wait_seconds, generation_seconds=generation_seconds)
                    audits.append(audit)
                    (audit_dir / 'caption-audit.json').write_text(json.dumps(audits, ensure_ascii=False, indent=2))
                    logger.info('Flora caption event={} frames={} seconds={:.2f} cpu_prepare={:.2f} wait={:.2f} generate={:.2f}',
                                plan['event_index'], sum(len(block['frame_indices']) for block in plan['blocks']),
                                audit['seconds'], audit['request_prepare_seconds'], wait_seconds, generation_seconds)
        return captions

    def _prepare_request(
        self, frames: Any, plan: dict[str, Any], cache: dict[int, tuple[Image.Image, dict[str, Any]]],
        source: EpisodeInput,
    ) -> tuple[Any, dict[str, Any]]:
        """Build a complete CPU request without encoding or writing image files.

        The bounded cache retains only this request's sampled frames, already
        resized with the upstream loader's exact PIL rule. Receipts hash original
        row-major RGB bytes, not PNG files. Native prompts and clocks are unchanged.
        """
        from transformers.video_utils import VideoMetadata

        started = time.monotonic()
        wanted = sorted({index for block in plan['blocks'] for index in block['frame_indices']})
        for index in set(cache).difference(wanted):
            del cache[index]
        camera_roles = (['main', 'left_wrist', 'right_wrist']
                        if len(getattr(source, 'camera_keys', [])) == 3 else ['main'])
        max_pixels = 524288 if len(camera_roles) == 3 else 262144
        for index in wanted:
            if index in cache:
                continue
            image = Image.fromarray(cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB))
            receipt = {'path': f'memory/frame-{index:012d}.rgb', 'storage': 'memory_rgb',
                       'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(), 'size': list(image.size)}
            area = image.width * image.height
            if area > max_pixels:
                scale = math.sqrt(max_pixels / area)
                image = image.resize((int(image.width * scale), int(image.height * scale)))
            cache[index] = image, receipt
        receipts = {index: cache[index][1] for index in wanted}
        sample = self.adapter.caption_sample(plan, receipts, camera_roles)
        videos = [[cache[index][0] for index in block['frame_indices']] for block in plan['blocks']]
        sizes = [[{'original': cache[index][1]['size'], 'regularized': list(cache[index][0].size)}
                  for index in block['frame_indices']] for block in plan['blocks']]
        frame_seconds = time.monotonic() - started
        processing_started = time.monotonic()
        prompt = self.unified.prompt(sample, self.processor.video_token)
        if getattr(frames, 'has_missing_views', False):
            prompt += ('\nPanels marked VIEW UNAVAILABLE contain no observation. '
                       'Use the available views; do not infer actions from missing panels.')
        instruction = source.instruction.strip()
        if instruction:
            prompt += '\n' + json.dumps({'episode_instruction': instruction}, ensure_ascii=False,
                                        sort_keys=True, separators=(',', ':'))
        text = self.processor.apply_chat_template([{'role': 'user', 'content': prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        metadata = [VideoMetadata(total_num_frames=len(images),
            fps=float(Fraction(block['clock_fps_num'], block['clock_fps_den'])),
            frames_indices=list(block['block_local_timestamp_indices']))
            for images, block in zip(videos, sample['blocks'], strict=True)]
        inputs = self.processor(text=[text], videos=videos, video_metadata=metadata,
            do_sample_frames=False, return_metadata=True, return_tensors='pt')
        processor_seconds = time.monotonic() - processing_started
        audit = {'event_index': plan['event_index'], 'blocks': plan['blocks'],
            'source_fps': source.fps, 'sampling_policy': 'native_duration_adaptive_8hz',
            'frame_storage': 'memory_rgb', 'frame_receipts': receipts,
            'processor_blocks': sample['blocks'], 'image_sizes': sizes, 'prompt': text,
            'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'frame_prepare_seconds': frame_seconds, 'processor_seconds': processor_seconds,
            'request_prepare_seconds': time.monotonic() - started}
        return inputs, audit
