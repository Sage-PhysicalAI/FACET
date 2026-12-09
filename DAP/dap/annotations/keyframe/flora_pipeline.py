"""Keyframe-owned resident Flora stages isolated within a Ray GPU allocation."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import time
import threading
from typing import Any

from loguru import logger

from dap.contracts import ArtifactWriter
from dap.execution.resident import ResidentClient
from dap.annotations.keyframe.episode import finish_episode
from dap.annotations.keyframe.native_input import NativeEpisodeInput
from dap.annotations.keyframe.flora import select_contiguous_segments
from dap.annotations.keyframe.subtasks import SCHEMA_ID


def merge_short_segments(segments: list[dict[str, Any]], fps: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge sub-0.5-second intervals backward, or forward for the first event.

    Called after overlap removal and before captioning. A whole episode shorter
    than 0.5 seconds remains one event because it has no adjacent event.
    """
    result = [dict(segment) for segment in segments]
    audit = []
    index = 0
    while len(result) > 1 and index < len(result):
        segment = result[index]
        if (segment['end_frame'] - segment['start_frame'] + 1) / fps >= .5:
            index += 1
            continue
        target = index - 1 if index else 1
        neighbor = result[target]
        audit.append({'start_frame': segment['start_frame'], 'end_frame': segment['end_frame'],
                      'direction': 'previous' if index else 'next'})
        neighbor['start_frame'] = min(segment['start_frame'], neighbor['start_frame'])
        neighbor['end_frame'] = max(segment['end_frame'], neighbor['end_frame'])
        result.pop(index)
        index = max(0, index - 1)
    return result, audit


def assigned_devices() -> list[str]:
    """Read the scheduler's visible GPU identities without inventing assignments."""
    mask = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    devices = [item.strip() for item in mask.split(',') if item.strip()]
    if not devices or '-1' in devices or len(set(devices)) != len(devices):
        raise ValueError('Flora requires an explicit, unique scheduler CUDA_VISIBLE_DEVICES allocation')
    return devices


def restrict_stage_devices(indices: list[int]) -> None:
    """Narrow a child to its allocated role before importing any CUDA backend."""
    devices = assigned_devices()
    if not indices or len(set(indices)) != len(indices) or any(
            type(index) is not int or not 0 <= index < len(devices) for index in indices):
        raise ValueError('Flora stage GPU indices must be a nonempty subset of the scheduler allocation')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(devices[index] for index in indices)


def bind_parent_lifetime() -> None:
    """Ask Linux to kill a model child immediately when its coordinator exits.

    Separate process groups still allow independent graceful cleanup. The
    kernel death signal prevents an orphan from retaining CUDA memory while a
    replacement worker acquires the outer resident's released GPU lease.
    """
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Native Flora stage isolation requires Linux parent-death signals')
    parent = int(os.environ['DAP_PARENT_PID'])
    if os.getppid() != parent:
        raise RuntimeError('Flora coordinator exited before model setup')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != parent:
        raise RuntimeError('Flora coordinator exited during model setup')


class FloraSegmentStage:
    """Retain one official TempSeg model on its worker's first assigned GPU."""

    def setup(self, params: dict[str, Any]) -> None:
        """Isolate the assigned device before the runtime imports Torch."""
        bind_parent_lifetime()
        restrict_stage_devices(params['_flora_gpu_indices'])
        from dap.annotations.keyframe.flora import FloraSegmenter

        self.segmenter = FloraSegmenter(params)

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> dict[str, Any]:
        """Return source-aligned native intervals without clipping overlaps or filling gaps."""
        source = NativeEpisodeInput.from_work(work)
        started = time.monotonic()
        with source.frame_source(None) as frames:
            frames.write_alignment_audit(output.root / 'flora' / 'camera-alignment.json')
            segments = self.segmenter.segment(frames, source.fps, source.instruction, output.root / 'flora')
        if not segments:
            raise ValueError('Flora returned no events for this episode')
        return {'segments': segments, 'seconds': time.monotonic() - started}

    def close(self) -> None:
        """Drop references before the owning resident process exits."""
        self.segmenter = None


class FloraCaptionStage:
    """Retain one Captioner across the remainder of the worker's assigned GPUs."""

    def setup(self, params: dict[str, Any]) -> None:
        """Isolate the captioner devices before loading its native model."""
        bind_parent_lifetime()
        restrict_stage_devices(params['_flora_gpu_indices'])
        from dap.annotations.keyframe.flora_caption import FloraCaptioner

        self.captioner = FloraCaptioner(params)

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> dict[str, Any]:
        """Caption the exact segment intervals with nearest before/after context."""
        source = NativeEpisodeInput.from_work(work)
        started = time.monotonic()
        captions = self.captioner.caption(source, work['flora_segments'], output.root / 'flora')
        return {'captions': captions, 'seconds': time.monotonic() - started}

    def close(self) -> None:
        """Drop references before resident process termination releases GPU memory."""
        self.captioner = None


class FloraPipeline:
    """Coordinate two persistent stages using only the worker's reserved GPUs.

    The first assigned GPU runs TempSeg; all remaining assigned GPUs belong to
    Captioner. A worker reserves its full allocation for its whole lifetime.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        """Start isolated stages once and clean up both if either setup fails."""
        devices = assigned_devices()
        if len(devices) < 2:
            raise ValueError('Native Flora requires at least two assigned GPUs per worker')
        self.params = params
        self.segmentation_lock = threading.Lock()
        self.caption_lock = threading.Lock()
        self.segmenter: ResidentClient | None = None
        self.captioner: ResidentClient | None = None
        runtime = {'python': sys.executable, 'working_dir': str(Path.cwd()), 'env': {
            'PYTHONPATH': os.environ.get('PYTHONPATH', ''),
            # The outer resident owns the GPU lease; nested stages share it.
            'DAP_GPU_LEASE_DIRECTORY': '',
        }}
        started = time.monotonic()
        try:
            self.segmenter = ResidentClient(runtime,
                'dap.annotations.keyframe.flora_pipeline:FloraSegmentStage',
                {**params, '_flora_gpu_indices': [0]}, params['agent_timeout'])
            self.captioner = ResidentClient(runtime,
                'dap.annotations.keyframe.flora_pipeline:FloraCaptionStage',
                {**params, '_flora_gpu_indices': list(range(1, len(devices)))}, params['agent_timeout'])
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.monotonic() - started
        logger.info('Flora worker ready: total_gpus={} segmenter_gpus=1 captioner_gpus={} setup_seconds={:.2f}',
                    len(devices), len(devices) - 1, self.setup_seconds)

    def annotate(self, work: dict[str, Any], output: Path) -> dict[str, Any]:
        """Caption mutually exclusive final video intervals with explicit provenance."""
        assert self.segmenter is not None and self.captioner is not None
        queued = time.monotonic()
        with self.segmentation_lock:
            segmentation_wait = time.monotonic() - queued
            segmented = self.segmenter.request('annotate', work=work, output=str(output))
        source = NativeEpisodeInput.from_work(work)
        segments, selection = select_contiguous_segments(segmented['segments'], source.video_length)
        segments, merges = merge_short_segments(segments, source.fps)
        (output / 'flora').mkdir(parents=True, exist_ok=True)
        (output / 'flora' / 'segment-selection.json').write_text(json.dumps(
            {'policy': 'nonoverlap_min_0.5s', 'selection': selection, 'short_merges': merges,
             'segments': segments}, indent=2))
        queued = time.monotonic()
        with self.caption_lock:
            caption_wait = time.monotonic() - queued
            captioned = self.captioner.request('annotate', work={**work, 'flora_segments': segments}, output=str(output))
        captions = captioned['captions']
        if len(captions) != len(segments):
            raise ValueError('Flora Captioner did not return one caption per native event')
        labelled = []
        for index, (segment, caption) in enumerate(zip(segments, captions, strict=True)):
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f'Flora Captioner returned an empty instruction for event {index}')
            start, end = segment['start_frame'], segment['end_frame']
            labelled.append({**segment, 'subtask_id': index, 'name': caption.strip(),
                'object': '', 'target': '', 'boundary_frame': None if start == 0 else start,
                'representative_frame': (start + end) // 2})
        sampling = {'input_format': 'native_video_blocks', 'model_clock_fps': 4,
            'caption_sampling_policy': 'native_duration_adaptive_8hz',
            'flora_sampling_policy': 'native_source_time_4hz',
            'source_frames_per_model_second': source.fps,
            'source_fps': source.fps, 'coverage_policy': 'nonoverlap_min_0.5s',
            'caption_context': 'BEFORE_TARGET_AFTER',
            'timings': {'worker_setup_seconds': self.setup_seconds,
                        'segmentation_queue_seconds': segmentation_wait, 'caption_queue_seconds': caption_wait,
                        'segmentation_seconds': segmented['seconds'], 'caption_seconds': captioned['seconds']}}
        result = finish_episode(source, labelled, sampling)
        covered = {frame for item in labelled for frame in range(item['start_frame'], item['end_frame'] + 1)}
        result.update(
            subtask_coordinate='primary episode video frame, inclusive ends; see numeric-mapping.json for published intervals',
            video_frame_count=source.video_length,
            output_schema=SCHEMA_ID, flora_revision=self.params['flora_revision'],
            flora_base_revision=self.params['flora_base_revision'],
            flora_captioner_revision=self.params['flora_captioner_revision'],
            covered_frames=len(covered), uncovered_frames=source.video_length - len(covered))
        (output / 'flora' / 'pipeline.json').write_text(json.dumps(sampling, indent=2))
        return result

    def close(self) -> None:
        """End both process groups, including when one stage failed during setup."""
        try:
            if self.captioner is not None:
                self.captioner.close()
        finally:
            self.captioner = None
            try:
                if self.segmenter is not None:
                    self.segmenter.close()
            finally:
                self.segmenter = None
