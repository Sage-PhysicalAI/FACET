"""Native Flora temporal windows followed by one external caption per event."""
from __future__ import annotations


import asyncio
from contextlib import redirect_stdout
from fractions import Fraction
import importlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import cv2
from loguru import logger

if TYPE_CHECKING:
    from PIL import Image

from dap.annotations.keyframe.video import FrameSource


def segment_frame_range(start_s: float, end_s: float, clock_fps: float, length: int) -> tuple[int, int]:
    """Map half-open Flora model-clock seconds to inclusive source frame bounds.

    Source frame ``i`` has model time ``i / clock_fps``. Ceiling both half-open
    endpoints preserves adjacency without adding artificial overlaps.
    """
    if not all(math.isfinite(value) for value in (start_s, end_s)) or not 0 <= start_s < end_s:
        raise ValueError('Flora returned an invalid temporal interval')
    start = max(0, math.ceil(start_s * clock_fps - 1e-7))
    end = min(length, math.ceil(end_s * clock_fps - 1e-7))
    if start >= end:
        raise ValueError('Flora interval lies outside the source episode')
    return start, end - 1


def _source_frame_plan(adapter: Any, window: Any, length: int, clock_fps: float) -> dict[str, Any]:
    """Select nearest source frames on the configured stride-scaled clock.

    Exact rational timestamps avoid cumulative rounding drift. Ties are handled
    by the native planner, which chooses the earlier source frame. All source
    frames remain eligible for adaptive windows and tail sampling.
    """
    rate = Fraction(str(clock_fps))
    points = [Fraction(index * 1000000, 1) / rate for index in range(length)]
    return adapter.temporal_frame_plan(window, points)


def _temporal_inputs(
    images: list[Image.Image], window: Any, processor: Any, prompt: str, instruction: str, *, camera_count: int = 1,
) -> tuple[dict[str, Any], str]:
    """Preserve native single-view preprocessing while supplying our versioned prompt.

    The native 64-slot/4 Hz profile, resize limits, metadata, and no-resampling
    processor call are retained. Model imports occur only in this runtime path.
    """
    from PIL import Image
    from transformers.video_utils import VideoMetadata
    from flora_runtime.exact_frame_serving import regularized_resize_dims

    profile = window.window_profile
    if len(images) != profile.slot_count:
        raise ValueError('Incorrect native temporal slot count')
    regularized = []
    for image in images:
        image = image.convert('RGB')
        height, width = regularized_resize_dims(
            height=image.height, width=image.width, min_pixels=256, max_pixels=160000 if camera_count == 3 else 40000)
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        regularized.append(image)
    instruction = instruction.strip()
    if len(instruction) > 2000:
        raise ValueError('Keep the optional task instruction below 2000 characters')
    if instruction:
        prompt += '\n' + json.dumps({'episode_instruction': instruction}, ensure_ascii=False,
                                    sort_keys=True, separators=(',', ':'), allow_nan=False)
    text = processor.apply_chat_template(
        [{'role': 'user', 'content': prompt.replace('<video>', processor.video_token)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], videos=[regularized], video_metadata=[VideoMetadata(
        total_num_frames=profile.slot_count, fps=profile.slot_fps,
        frames_indices=list(range(profile.slot_count)))], do_sample_frames=False,
        return_metadata=True, return_tensors='pt')
    inputs.pop('video_metadata', None)
    return inputs, text


class FloraSegmenter:
    """Keep the official model resident and reuse its temporal stitching engine."""

    def __init__(self, params: dict[str, Any]) -> None:
        """Load pinned native assets inside the model process only."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('Flora segmentation requires a visible CUDA GPU')
        runtime = Path(os.environ['FLORA_RUNTIME_ROOT']).resolve()
        cache = Path(os.environ['FLORA_MODEL_CACHE']).resolve()
        for directory, filename, revision in (
            ('tempseg', 'adapter_config.json', params['flora_revision']),
            ('tempseg_base', 'config.json', params['flora_base_revision']),
        ):
            metadata = cache / directory / '.cache/huggingface/download' / (filename + '.metadata')
            if not metadata.is_file() or metadata.read_text().splitlines()[0] != revision:
                raise ValueError(f'Flora asset revision does not match configuration: {directory}')
        sys.path.insert(0, str(runtime))
        native = importlib.import_module('batch_utils.models')
        bootstrap = importlib.import_module('batch_utils.bootstrap')
        self.adapter = bootstrap.production
        self.generate = native.generate
        self.profile = params['flora_profile']
        self.sample_stride = params['flora_sample_stride']
        self.camera_count = len(params.get('camera_keys') or [params.get('primary_camera')])
        self.records: dict[str, Any] = {}
        self.records['PROMPT_POLICY.json'] = {'version': 'native_nonoverlap'}
        self.records['ASSET_REVISIONS.json'] = {
            'adapter': params['flora_revision'], 'base': params['flora_base_revision']}
        self.records['RUNTIME.json'] = {'python': sys.version, 'torch': torch.__version__,
            'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(torch.cuda.current_device())}
        loader = importlib.import_module('tempseg_fp32_loader')
        with redirect_stdout(sys.stderr):
            native.validate_manifest(cache / 'tempseg')
            self.model = loader.load({'base': str(cache / 'tempseg_base'), 'export': str(cache / 'tempseg'),
                                      'adapter_sha256': params['flora_adapter_sha256']}, self._record_model_load)
            self.processor = native.processor('tempseg', cache / 'tempseg')
        self.revision = params['flora_revision']
        self.base_revision = params['flora_base_revision']
        logger.info('Flora resident model loaded: revision={}, GPU={}', self.revision,
                    torch.cuda.get_device_name(torch.cuda.current_device()))

    def _record_model_load(self, name: str, value: dict[str, Any]) -> None:
        """Serialize Transformers diagnostic sets while retaining native evidence."""
        if name == 'MODEL_LOADED.json':
            value = {**value, 'base_loading_info': {
                key: sorted(items) if isinstance(items, set) else items
                for key, items in value['base_loading_info'].items()}}
        self.records[name] = value

    def segment(self, frames: FrameSource, fps: float, instruction: str,
                audit_dir: Path) -> list[dict[str, Any]]:
        """Sample the unchanged official 4 Hz windows on the physical source clock."""
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Flora source FPS must be finite and positive")
        adapter = self.adapter
        clock_fps = fps
        # The native scheduler accepts only integer-microsecond source envelopes.
        # Round outward so a fractional final frame interval is never truncated.
        duration_us = math.ceil(Fraction(len(frames) * 1000000) / Fraction(str(clock_fps)))
        source = adapter.AnnotationSource(source_id='episode', location='resident-frame-source',
            duration_s=duration_us / 1000000, fps=clock_fps)
        binding = {'candidate_id': 'flora_final', 'checkpoint_sha256':
            self.records['ADAPTER_VALUE_VERIFICATION.json']['adapter_sha256'],
            'model_io_contract': adapter.fine_window_profile(adapter.PROFILES[self.profile]).model_io_contract}
        calls: list[dict[str, Any]] = []
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / 'model-load.json').write_text(json.dumps(self.records, ensure_ascii=False, indent=2))
        owner = self

        class Predictor:
            """Bridge native model-clock windows to the source episode decoder."""

            async def apredict(self, request: dict[str, Any]) -> dict[str, Any]:
                """Keep serial GPU inference and its decoder on the owning thread."""
                return self.predict(request)

            def predict(self, request: dict[str, Any]) -> dict[str, Any]:
                """Run the unchanged native processor and greedy model decoding."""
                from PIL import Image
                from flora_runtime.video_segmentation.fine_subtask import FINE_RESPONSE_SCHEMA

                predictions = []
                for payload in request['windows']:
                    window = adapter.window_from_payload(payload, source)
                    plan = _source_frame_plan(adapter, window, len(frames), clock_fps)
                    source_indices = plan['source_frame_indices']
                    decoded = {index: Image.fromarray(cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB))
                               for index in sorted(set(source_indices))}
                    images = [decoded[index] for index in source_indices]
                    prompt = adapter.temporal_prompt(window, owner.profile)
                    prompt += ('\nOutput intervals in chronological order. Intervals are half-open: '
                               'for consecutive events require previous.e <= next.s. Never output '
                               'overlapping, nested or duplicate intervals. Describe simultaneous '
                               'hand activity as one event. Keep the required s/e/lo/ro JSON schema.')
                    if owner.camera_count == 3:
                        prompt += ('\nEach frame shows synchronized cameras: main above, left wrist '
                                   'below left, right wrist below right. Treat views as one physical event.')
                    if getattr(frames, 'has_missing_views', False):
                        prompt += ('\nPanels marked VIEW UNAVAILABLE contain no observation. '
                                   'Use the available views; do not infer actions from missing panels.')
                    inputs, prompt = _temporal_inputs(images, window, owner.processor, prompt, instruction,
                                                     camera_count=owner.camera_count)
                    with redirect_stdout(sys.stderr):
                        text = owner.generate(owner.model, owner.processor, inputs, 1024)
                    predictions.append({'scope_id': window.scope_id, 'prediction_json': text})
                    calls.append({'window': window.worker_payload(), 'frame_plan': plan,
                                  'source_frame_indices': source_indices, 'prompt': prompt,
                                  'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                                  'flora_profile': owner.profile,
                                  'source_fps': fps, 'model_source_fps': clock_fps,
                                  'flora_sample_stride': owner.sample_stride, 'source_duration_us': duration_us,
                                  'sampling_policy': 'native_source_time_4hz', 'output': text})
                    (audit_dir / 'windows.json').write_text(json.dumps(calls, ensure_ascii=False, indent=2))
                    logger.info('Flora window {} completed; source frames {}..{}',
                                len(calls), min(source_indices), max(source_indices))
                return {'schema_version': FINE_RESPONSE_SCHEMA, 'source_id': source.source_id,
                        'model_io_contract': binding['model_io_contract'], 'model_binding': binding,
                        'predictions': predictions}

        engine = adapter.production_segmenter(Predictor(), binding, self.profile)
        events = asyncio.run(engine.segment_async(source))
        segments = []
        for event in events:
            start, end = segment_frame_range(event.span.start_s, event.span.end_s, clock_fps, len(frames))
            segments.append({'start_frame': start, 'end_frame': end,
                             'model_start_seconds': event.span.start_s, 'model_end_seconds': event.span.end_s,
                             'flora_metadata': dict(event.metadata)})
        segments.sort(key=lambda item: (item['start_frame'], item['end_frame']))
        (audit_dir / 'segments.json').write_text(json.dumps(segments, ensure_ascii=False, indent=2))
        return segments


def _maximal_contiguous_chains(segments: list[dict[str, Any]]) -> list[list[int]]:
    """Find all maximal exact-adjacency paths, including isolated single events."""
    starts: dict[int, list[int]] = {}
    ends = {event['end_frame'] for event in segments}
    for index, event in enumerate(segments):
        starts.setdefault(event['start_frame'], []).append(index)
    pending = [[index] for index, event in enumerate(segments) if event['start_frame'] - 1 not in ends]
    chains = []
    while pending:
        path = pending.pop()
        successors = starts.get(segments[path[-1]]['end_frame'] + 1, [])
        if successors:
            pending.extend(path + [index] for index in successors)
        else:
            chains.append(path)
    return sorted(chains, key=lambda path: (
        -(segments[path[-1]]['end_frame'] - segments[path[0]]['start_frame'] + 1),
        -len(path), segments[path[0]]['start_frame'], tuple(path)))


def _clip_to_uncovered(pieces: list[tuple[int, int]], occupied: tuple[int, int]) -> list[tuple[int, int]]:
    """Remove one already selected closed interval from the candidate pieces."""
    uncovered = []
    for start, end in pieces:
        if end < occupied[0] or start > occupied[1]:
            uncovered.append((start, end))
            continue
        if start < occupied[0]:
            uncovered.append((start, occupied[0] - 1))
        if end > occupied[1]:
            uncovered.append((occupied[1] + 1, end))
    return uncovered


def select_contiguous_segments(
    segments: list[dict[str, Any]], length: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select longest continuous chains, then extend events to fill all gaps.

    Enumerate all maximal chains, including single events, before choosing
    disjoint chains. Rank all candidates by duration, then event count, earlier
    start and source order. Clip conflicting events only after all disjoint
    candidates are fixed, then extend events to cover the remaining empty frames.

    Returns:
        Full nonoverlapping coverage and per-chain source/selection evidence.
    """
    if length <= 0 or not segments:
        raise ValueError('Flora coverage requires positive episode length and at least one event')
    remaining = set(range(len(segments)))
    for event in segments:
        start, end = event['start_frame'], event['end_frame']
        if not 0 <= start <= end < length:
            raise ValueError(f'Flora interval {start}..{end} is outside episode length {length}')
    candidates = _maximal_contiguous_chains(segments)
    planned: list[tuple[str, list[int]]] = []
    occupied: list[tuple[int, int]] = []
    for chain in candidates:
        start, end = segments[chain[0]]['start_frame'], segments[chain[-1]]['end_frame']
        if any(start <= right and left <= end for left, right in occupied):
            continue
        planned.append(('continuous_chain', chain))
        occupied.append((start, end))
        remaining.difference_update(chain)
    ordered_remaining = sorted(remaining, key=lambda i: (
        -(segments[i]['end_frame'] - segments[i]['start_frame'] + 1), segments[i]['start_frame'], i))
    planned.extend(('overlap_remainder', [index]) for index in ordered_remaining if index in remaining)
    selected: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for phase, chain in planned:
        additions = []
        for index in chain:
            event = segments[index]
            pieces = [(event['start_frame'], event['end_frame'])]
            for chosen in selected:
                pieces = _clip_to_uncovered(pieces, (chosen['start_frame'], chosen['end_frame']))
            for start, end in pieces:
                item = {**event, 'start_frame': start, 'end_frame': end,
                        'coverage_source': {'raw_segment_index': index,
                                            'start_frame': event['start_frame'], 'end_frame': event['end_frame'],
                                            'selected_start_frame': start, 'selected_end_frame': end}}
                additions.append(item)
        selected.extend(additions)
        audit.append({'phase': phase, 'raw_segment_indices': chain, 'added_intervals': [
            {'raw_segment_index': item['coverage_source']['raw_segment_index'],
             'start_frame': item['start_frame'], 'end_frame': item['end_frame']} for item in additions]})
        if sum(item['end_frame'] - item['start_frame'] + 1 for item in selected) == length:
            break
    audit[0]['candidate_maximal_chains'] = candidates
    selected.sort(key=lambda item: item['start_frame'])
    selected[0]['start_frame'] = 0
    for left, right in zip(selected, selected[1:]):
        left['end_frame'] = right['start_frame'] - 1
    selected[-1]['end_frame'] = length - 1
    return selected, audit
