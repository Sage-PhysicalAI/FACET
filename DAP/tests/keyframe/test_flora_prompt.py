"""Check operation-level Flora prompts without assets, inference or a GPU."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from PIL import Image
import pytest

from dap.annotations.keyframe.flora import _temporal_inputs
from dap.registry import NODES

NATIVE_PROMPT = ('<video>\nThe video contains 64 ordered temporal slots sampled at 4 Hz.\n'
    'Segment meaningful local operations. Acquisition and delivery are distinct when observable. '
    'Represent genuine pure rest as an interval, not a gap.\n'
    'Edge padding repeats the nearest real sampled frame.\n'
    'Times use 20 Hz local ticks in the half-open range [0,320).\n'
    'Canonical window envelope:\n'
    '{"core_end_tick":280,"core_start_tick":40,"valid_end_tick":320,"valid_start_tick":0}\n'
    'lo/ro indicate continuation beyond the visible limit.\n'
    'Return exactly one JSON object with segments; each row has s,e,lo,ro.')








@pytest.mark.parametrize('value', ['', ' ', None, 1])
def test_profile_must_be_a_nonempty_name(value: Any) -> None:
    """The profile is checked again when the runtime loads; configuration rejects only unusable names."""
    with pytest.raises(ValueError, match='flora_profile'):
        NODES['keyframe'].validate({'primary_camera': 'observation.images.top',
                                    'model_revision': 'fixture', 'flora_profile': value})


@pytest.mark.parametrize('camera_count', [1, 3])
def test_native_processor_geometry_and_metadata_are_preserved(
    monkeypatch: pytest.MonkeyPatch, camera_count: int,
) -> None:
    """Prompt changes retain RGB resize, 64 slots, 4 Hz and disabled resampling."""
    resize = Mock(return_value=(16, 32))
    monkeypatch.setitem(sys.modules, 'flora_runtime.exact_frame_serving',
                        SimpleNamespace(regularized_resize_dims=resize))
    monkeypatch.setitem(sys.modules, 'transformers.video_utils', SimpleNamespace(VideoMetadata=SimpleNamespace))
    processor = Mock(return_value={'pixels': 'fixture', 'video_metadata': 'remove'})
    processor.video_token = '<native-video>'
    processor.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]['content']
    profile = SimpleNamespace(slot_count=64, slot_fps=4)
    images = [Image.new('RGB', (80, 40), (index, 10, 20)) for index in range(64)]
    prompt = NATIVE_PROMPT

    inputs, rendered = _temporal_inputs(images, SimpleNamespace(window_profile=profile),
                                        processor, prompt, '  hang cup  ', camera_count=camera_count)

    assert inputs == {'pixels': 'fixture'}
    assert rendered.startswith('<native-video>')
    assert json.loads(rendered.splitlines()[-1]) == {'episode_instruction': 'hang cup'}
    processor.apply_chat_template.assert_called_once_with(
        [{'role': 'user', 'content': rendered}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    kwargs = processor.call_args.kwargs
    assert kwargs['do_sample_frames'] is False and kwargs['return_tensors'] == 'pt'
    assert len(kwargs['videos'][0]) == 64
    assert all(image.size == (32, 16) for image in kwargs['videos'][0])
    assert [image.getpixel((0, 0))[0] for image in kwargs['videos'][0]] == list(range(64))
    metadata = kwargs['video_metadata'][0]
    assert metadata.fps == 4 and metadata.total_num_frames == 64
    assert metadata.frames_indices == list(range(64))
    assert resize.call_count == 64
    resize.assert_called_with(height=40, width=80, min_pixels=256, max_pixels=160000 if camera_count == 3 else 40000)


def test_wrong_slot_count_fails_before_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing granularity does not permit arbitrary-length video inputs."""
    monkeypatch.setitem(sys.modules, 'flora_runtime.exact_frame_serving', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'transformers.video_utils', SimpleNamespace(VideoMetadata=SimpleNamespace))
    monkeypatch.setitem(sys.modules, 'flora_runtime.exact_frame_serving',
                        SimpleNamespace(regularized_resize_dims=Mock()))
    processor = Mock()
    with pytest.raises(ValueError, match='slot count'):
        _temporal_inputs([], SimpleNamespace(window_profile=SimpleNamespace(slot_count=64)),
                         processor, NATIVE_PROMPT, '')
    processor.assert_not_called()
