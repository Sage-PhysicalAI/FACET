"""Verify fixed-stride Flora sampling and exact model-clock time envelopes."""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
import sys

import numpy as np
import pytest

from dap.annotations.keyframe import flora
from dap.registry import NODES


def nearest_plan(points: list[Fraction], requested: list[int]) -> dict[str, Any]:
    """Select nearest source timestamps, breaking exact ties toward earlier frames."""
    indices = [min(range(len(points)), key=lambda index: (abs(points[index] - time), index))
               for time in requested]
    return {'source_frame_indices': indices, 'actual_pts_us': [float(points[index]) for index in indices]}


@pytest.mark.parametrize('stride', [8, 16])
def test_regular_slots_use_exact_source_frame_stride(stride: int) -> None:
    """Each model-clock quarter second advances the configured number of source frames."""
    requested = [index * 250000 for index in range(9)]
    planner = SimpleNamespace(temporal_frame_plan=lambda window, points: nearest_plan(points, requested))
    result = flora._source_frame_plan(planner, object(), 180, stride * 4)
    assert result['source_frame_indices'] == [index * stride for index in range(9)]
    assert result['actual_pts_us'] == requested


def test_late_slots_do_not_accumulate_sampling_drift() -> None:
    """Source timestamps are exact fractions even far into an episode."""
    requested = [index * 250000 for index in range(0, 1601, 100)]
    planner = SimpleNamespace(temporal_frame_plan=lambda window, points: nearest_plan(points, requested))
    result = flora._source_frame_plan(planner, object(), 13000, 32.)
    assert result['source_frame_indices'] == [index * 8 for index in range(0, 1601, 100)]
    assert result['actual_pts_us'] == requested


def test_adaptive_slots_can_use_frames_between_stride_samples() -> None:
    """Adaptive windows retain all source evidence instead of failing on a sparse grid."""
    requested = [100000, 350000, 600000]
    planner = SimpleNamespace(temporal_frame_plan=lambda window, points: nearest_plan(points, requested))
    result = flora._source_frame_plan(planner, object(), 2042, 32.)
    assert result['source_frame_indices'] == [3, 11, 19]
    assert all(abs(actual - target) <= 15625
               for actual, target in zip(result['actual_pts_us'], requested, strict=True))


@pytest.mark.parametrize('fps', [0., -1., float('nan'), float('inf')])
def test_invalid_source_fps_fails_before_native_runtime(fps: float, tmp_path: Path) -> None:
    """Invalid external source metadata cannot produce a seemingly valid audit."""
    segmenter = object.__new__(flora.FloraSegmenter)
    with pytest.raises(ValueError, match='source FPS'):
        segmenter.segment([], fps, '', tmp_path)


@pytest.mark.parametrize('value', [0, -1, True, 1.5, '8'])
def test_invalid_flora_stride_fails_before_runtime(value: Any) -> None:
    """The independently configured Flora stride must be a positive integer."""
    with pytest.raises(ValueError, match='flora_sample_stride'):
        NODES['keyframe'].validate({'primary_camera': 'observation.images.top',
                                    'model_revision': 'fixture', 'flora_sample_stride': value})


@pytest.mark.parametrize('is_native', [True])
@pytest.mark.parametrize('length', [30, 31, 863])
@pytest.mark.parametrize('source_fps', [30., 29.97])
def test_stride_clock_has_exact_microseconds_and_round_trips_source_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: int, source_fps: float, is_native: bool,
) -> None:
    """The real predictor bridge retains stride eight independently of source FPS."""
    monkeypatch.setitem(sys.modules, 'flora_runtime.video_segmentation.fine_subtask',
                        SimpleNamespace(FINE_RESPONSE_SCHEMA='fixture'))
    frames = [np.full((4, 4, 3), index % 256, np.uint8) for index in range(length)]
    window = SimpleNamespace(scope_id='episode:window:0', worker_payload=lambda: {'window_index': 0})
    source_factory = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    observed: list[int] = []
    clock_fps = source_fps if is_native else 32
    import math
    duration_us = math.ceil(Fraction(length * 1000000) / Fraction(str(clock_fps)))

    def plan(window: Any, points: list[Fraction]) -> dict[str, Any]:
        """Use real slots within the model envelope, then repeat its last valid slot."""
        requested = [index * 250000 for index in range(64) if index * 250000 < duration_us]
        result = nearest_plan(points, requested)
        result['source_frame_indices'] += [result['source_frame_indices'][-1]] * (64 - len(requested))
        return result

    def engine(predictor: Any, binding: Any, pool: str) -> Any:
        """Run the predictor with a synthetic model response covering the episode."""
        async def segment_async(source: Any) -> list[Any]:
            """Verify the exact native clock contract before requesting inference."""
            assert source.duration_s == duration_us / 1000000
            assert source.fps == clock_fps
            microseconds = Decimal(str(source.duration_s)) * 1000000
            assert microseconds == microseconds.to_integral_value()
            await predictor.apredict({'windows': [{}]})
            return [SimpleNamespace(span=SimpleNamespace(start_s=0., end_s=source.duration_s), metadata={})]
        return SimpleNamespace(segment_async=segment_async)

    def preprocess(images: list[Any], *args: Any, **kwargs: Any) -> tuple[dict[str, Any], str]:
        """Observe decoded pixels while leaving sampling and time mapping real."""
        if is_native:
            assert 'previous.e <= next.s' in args[2]
        observed.extend(image.getpixel((0, 0))[0] for image in images)
        return {}, 'fixture rendered prompt'

    monkeypatch.setattr(flora, '_temporal_inputs', preprocess)
    segmenter = object.__new__(flora.FloraSegmenter)
    segmenter.records = {'ADAPTER_VALUE_VERIFICATION.json': {'adapter_sha256': 'fixture'}}
    segmenter.profile = 'yam'
    segmenter.sample_stride = 8
    segmenter.is_native = is_native
    segmenter.camera_count = 1
    segmenter.model = object()
    segmenter.processor = object()
    segmenter.generate = Mock(return_value='{}')
    segmenter.adapter = SimpleNamespace(AnnotationSource=source_factory, PROFILES={'yam': 'fixture'},
        fine_window_profile=lambda profile: SimpleNamespace(model_io_contract='fixture'),
        window_from_payload=lambda payload, source: window, temporal_frame_plan=plan,
        temporal_prompt=lambda window, pool: 'native prompt', production_segmenter=engine)

    result = segmenter.segment(frames, source_fps, 'move cup', tmp_path)

    assert [(item['start_frame'], item['end_frame']) for item in result] == [(0, length - 1)]
    assert observed[:4] == ([0, 7, 15, 22] if is_native else [0, 8, 16, 24])
    assert len(observed) == 64
    audit = json.loads((tmp_path / 'windows.json').read_text())[0]
    assert audit['source_fps'] == source_fps
    assert audit['model_source_fps'] == clock_fps
    assert audit['flora_sample_stride'] == 8
    assert audit['source_duration_us'] == duration_us
    assert audit['sampling_policy'] == ('native_source_time_4hz' if is_native else 'stride_scaled_4hz')
    assert audit['source_frame_indices'][:4] == observed[:4]
    segmenter.generate.assert_called_once()
