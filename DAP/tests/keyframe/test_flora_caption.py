"""Bounded native caption planning and real frame IO with inference substituted."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from threading import Event, get_ident
from typing import Any, Iterator
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from dap.annotations.keyframe.flora_caption import FloraCaptioner, caption_plans


@pytest.fixture(autouse=True)
def native_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the external sampler; verify its exact native contract arguments."""
    import sys

    def sample(start: int, end: int, **kwargs: Any) -> tuple[list[int], dict[str, Any]]:
        """Return distinct chronological pixels while asserting native budgets."""
        assert kwargs['sample_fps'] == 8
        assert (kwargs['min_frames'], kwargs['max_frames'], kwargs['frame_factor']) in {(8, 40, 2), (4, 12, 4)}
        count = min(end - start, kwargs['max_frames']) // kwargs['frame_factor'] * kwargs['frame_factor']
        return [start + i * (end - start - 1) // (count - 1) for i in range(count)], kwargs

    monkeypatch.setitem(sys.modules, 'flora_runtime.subtask_captioning.u2_contract',
                        SimpleNamespace(duration_adaptive_sample=sample))


def native_adapter() -> Any:
    """Expose native context and sample interfaces while isolating upstream imports."""
    def refresh(events: tuple[Any, ...]) -> tuple[Any, ...]:
        """Supply adjacent contexts to test coordinate conversion and frame sampling."""
        for index, event in enumerate(events):
            def span(item: Any) -> dict[str, float]:
                """Serialize one source-coordinate interval."""
                return {'start_s': item.span.start_s, 'end_s': item.span.end_s}
            event.metadata['u2_context'] = {'target': span(event),
                'before': span(events[index - 1]) if index else None,
                'after': span(events[index + 1]) if index + 1 < len(events) else None}
        return events

    def sample(plan: dict[str, Any], receipts: dict[int, Any], cameras: list[str]) -> dict[str, Any]:
        """Retain frame receipts, roles and exact local timing metadata."""
        return {'blocks': [{'role': block['role'], 'paths': [receipts[index]['path'] for index in block['frame_indices']],
            'frames': [receipts[index] for index in block['frame_indices']],
            'clock_fps_num': plan['source_fps_num'], 'clock_fps_den': plan['source_fps_den'],
            'block_local_timestamp_indices': [index - block['start_frame'] for index in block['frame_indices']]}
            for block in plan['blocks']]}
    return SimpleNamespace(TimeSpan=lambda start, end: SimpleNamespace(start_s=start, end_s=end),
        TemporalSegment=lambda span, metadata: SimpleNamespace(span=span, metadata=metadata),
        HierarchicalSubtaskSegmenter=SimpleNamespace(_with_refreshed_u2_context=refresh), caption_sample=sample)


def test_context_plans_preserve_exact_source_frames() -> None:
    """Frame coordinates cannot gain a frame due to fractional-FPS float conversion."""
    events = [{'start_frame': 0, 'end_frame': 159}, {'start_frame': 160, 'end_frame': 559},
              {'start_frame': 560, 'end_frame': 999}]
    plans = caption_plans(native_adapter(), events, 29.97)
    middle = plans[1]
    assert [block['role'] for block in middle['blocks']] == ['BEFORE', 'TARGET', 'AFTER']
    assert [(b['start_frame'], b['end_frame_exclusive']) for b in middle['blocks']] == [(0, 160), (160, 560), (560, 1000)]
    assert sum(len(b['frame_indices']) for b in middle['blocks']) <= 64
    assert (middle['source_fps_num'], middle['source_fps_den']) == (2997, 100)
    assert [b['role'] for b in plans[0]['blocks']] == ['TARGET', 'AFTER']
    assert [b['role'] for b in plans[-1]['blocks']] == ['BEFORE', 'TARGET']


def test_unsupported_target_fails_instead_of_disappearing() -> None:
    """A one-frame event must not be omitted while claiming all events were captioned."""
    with pytest.raises(ValueError, match='temporal pair'):
        caption_plans(native_adapter(), [{'start_frame': 1, 'end_frame': 1}], 30.)


@pytest.mark.parametrize(('is_prefetched', 'failure_stage'), [
    (False, None), (True, None), (True, 'prepare'), (True, 'generate'),
])
def test_real_frame_io_and_caption_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_prefetched: bool, failure_stage: str | None,
) -> None:
    """Prepare full CPU requests during generation without writing image files."""
    import sys

    monkeypatch.setitem(sys.modules, 'transformers.video_utils', SimpleNamespace(VideoMetadata=SimpleNamespace))
    pixels = [np.full((8, 10, 3), index, np.uint8) for index in range(160)]
    decoded = []

    class Frames:
        """Track decoder accesses to reject repeated work for context frames."""

        def __getitem__(self, index: int) -> np.ndarray:
            """Return deterministic source pixels and record each read."""
            decoded.append(index)
            return pixels[index]

    frames = Frames()
    next_prepared = Event()
    decoder_closed = Event()
    loaded = []

    @contextmanager
    def frame_source(width: int | None) -> Iterator[Frames]:
        """Provide source pixels with known identities."""
        try:
            yield frames
        finally:
            decoder_closed.set()

    source = SimpleNamespace(frame_source=frame_source, fps=30., instruction='move cup')
    obj = object.__new__(FloraCaptioner)
    obj.adapter = native_adapter()
    obj.records = {'revision': 'fixture'}
    obj.model = object()
    main_thread = get_ident()
    preparation_threads = []
    obj.processor = Mock()
    obj.processor.video_token = '<video>'
    obj.processor.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]['content']
    observed = []

    def prepare(**kwargs: Any) -> dict[str, str]:
        """Inspect real in-memory images and signal completion of preprocessing."""
        preparation_threads.append(get_ident())
        assert get_ident() != main_thread
        for images in kwargs['videos']:
            observed.extend(image.getpixel((0, 0))[0] for image in images)
        loaded.append(kwargs)
        if len(loaded) == 2:
            next_prepared.set()
            if failure_stage == 'prepare':
                raise ValueError('prepare failed')
        return {'pixels': 'fixture'}

    obj.processor.side_effect = prepare
    obj.unified = SimpleNamespace(prompt=Mock(return_value='OFFICIAL BEFORE TARGET AFTER'))
    monkeypatch.setattr(Image.Image, 'save', Mock(side_effect=AssertionError('PNG encoding is forbidden')))
    def generate(*args: Any) -> str:
        """Require the next CPU request to finish while GPU inference is pending."""
        assert get_ident() == main_thread
        if is_prefetched:
            assert next_prepared.wait(timeout=5), 'next segment was not prepared during inference'
        if failure_stage == 'generate':
            raise ValueError('generate failed')
        return ' Lift cup with your right hand. '

    obj.native = SimpleNamespace(generate=Mock(side_effect=generate))
    segments = ([{'start_frame': 0, 'end_frame': 79}, {'start_frame': 80, 'end_frame': 159}]
                if is_prefetched else [{'start_frame': 0, 'end_frame': 159}])
    if failure_stage is not None:
        with pytest.raises(ValueError, match=f'{failure_stage} failed'):
            obj.caption(source, segments, tmp_path)
        assert decoder_closed.is_set()
        assert not list(tmp_path.glob('caption-*/'))
        return
    captions = obj.caption(source, segments, tmp_path)
    assert decoder_closed.is_set()

    assert captions == ['Lift cup with your right hand.'] * len(segments)
    assert len(set(preparation_threads)) == 1
    assert len(decoded) == len(set(decoded)), 'context frames must be decoded only once'
    assert len(decoded) == len(set(observed))
    assert observed[0] == 0 and observed[-1] == 159
    assert len(observed) <= 64 * len(segments)
    assert obj.native.generate.call_count == len(segments)
    obj.native.generate.assert_called_with(obj.model, obj.processor, {'pixels': 'fixture'}, 512)
    kwargs = obj.processor.call_args_list[0].kwargs
    assert kwargs['do_sample_frames'] is False
    metadata = kwargs['video_metadata'][0]
    assert metadata.fps == 30.
    assert metadata.frames_indices[0] == 0 and metadata.frames_indices[-1] == segments[0]['end_frame']
    audit = json.loads((tmp_path / 'caption-audit.json').read_text())[0]
    assert audit['caption'] == captions[0] and audit['sampling_policy'] == 'native_duration_adaptive_8hz'
    assert 'OFFICIAL BEFORE TARGET AFTER' in audit['prompt']
    assert json.loads(audit['prompt'].splitlines()[-1]) == {'episode_instruction': 'move cup'}
    assert all(audit[key] >= 0 for key in ('frame_prepare_seconds', 'request_wait_seconds', 'request_prepare_seconds',
                                          'processor_seconds', 'generation_seconds'))
    assert not list(tmp_path.rglob('*.png'))
    assert audit['frame_storage'] == 'memory_rgb'
    first = audit['frame_receipts']['0']
    assert first['rgb_sha256'] == hashlib.sha256(pixels[0].tobytes()).hexdigest()
    assert 'png_sha256' not in first


@pytest.mark.parametrize('gpu_count', [1, 3])
@pytest.mark.parametrize('is_empty_revision', [False, True])
def test_captioner_loader_uses_only_visible_gpus_and_verifies_native_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu_count: int, is_empty_revision: bool,
) -> None:
    """Native loading is local, GPU-only, BF16 with verified FP32 GDN parameters."""
    import sys

    revision = 'fixture-revision'
    cache = tmp_path / 'models/captioner'
    metadata = cache / '.cache/huggingface/download/config.json.metadata'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('' if is_empty_revision else revision + '\netag\n')
    (cache / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'part.safetensors'}}))
    monkeypatch.setenv('FLORA_RUNTIME_ROOT', str(tmp_path / 'runtime'))
    monkeypatch.setenv('FLORA_MODEL_CACHE', str(tmp_path / 'models'))
    model = Mock()
    model.generation_config = SimpleNamespace(no_repeat_ngram_size=0, eos_token_id=99, max_new_tokens=512)
    model.parameters.side_effect = lambda: iter([SimpleNamespace(dtype='torch.bfloat16'), SimpleNamespace(dtype='torch.float32')])
    factory = Mock(return_value=(model, {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}))
    native = SimpleNamespace(MODELS={'captioner': {'revision': revision}}, validate_manifest=Mock(),
        verify_cuda_residency=Mock(return_value={'cuda:0': 2}), processor=Mock(return_value=object()))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(bfloat16='bf16', __version__='fixture',
        version=SimpleNamespace(cuda='fixture'), cuda=SimpleNamespace(is_available=lambda: True,
        device_count=lambda: gpu_count, get_device_properties=lambda index: SimpleNamespace(total_memory=80 * 1024 ** 3),
        get_device_name=lambda index: 'fixture GPU')))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(from_pretrained=factory)))
    monkeypatch.setitem(sys.modules, 'transformers.models.qwen3_5.modeling_qwen3_5', SimpleNamespace(Qwen3_5PreTrainedModel=object))
    keep_fp32 = Mock()
    verify = Mock(return_value={'all_runtime_fp32': True})
    monkeypatch.setitem(sys.modules, 'production_gdn_fix', SimpleNamespace(_keep_native_gdn_fp32=keep_fp32))
    monkeypatch.setitem(sys.modules, 'verify_gdn', SimpleNamespace(verify=verify))
    monkeypatch.setitem(sys.modules, 'batch_utils.models', native)
    monkeypatch.setitem(sys.modules, 'batch_utils.bootstrap', SimpleNamespace(production=object()))
    monkeypatch.setitem(sys.modules, 'flora_unified.unified_input', object())

    if is_empty_revision:
        with pytest.raises(ValueError, match='missing or have a different revision'):
            FloraCaptioner({'flora_captioner_revision': revision, 'flora_sample_stride': 8})
        factory.assert_not_called()
        return
    obj = FloraCaptioner({'flora_captioner_revision': revision, 'flora_sample_stride': 8})

    kwargs = factory.call_args.kwargs
    assert kwargs['local_files_only'] is True
    assert kwargs['device_map'] == 'balanced'
    assert kwargs['max_memory'] == {index: '68GiB' for index in range(gpu_count)}
    assert kwargs['dtype'] == 'bf16'
    keep_fp32.assert_called_once_with(object)
    verify.assert_called_once_with(model, cache)
    native.verify_cuda_residency.assert_called_once_with(model)
    assert obj.records['parameter_dtypes'] == {'torch.bfloat16': 1, 'torch.float32': 1}
    assert vars(model.generation_config) == {'no_repeat_ngram_size': 4, 'eos_token_id': 99, 'max_new_tokens': 512}


@pytest.mark.parametrize('camera_count', [1, 3])
@pytest.mark.parametrize('dimensions', [(20, 18), (1100, 900)])
def test_memory_pixels_match_lossless_png_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera_count: int, dimensions: tuple[int, int],
) -> None:
    """RGB conversion and native PIL resizing match an actual PNG round trip."""
    import math
    import sys

    monkeypatch.setitem(sys.modules, 'transformers.video_utils', SimpleNamespace(VideoMetadata=SimpleNamespace))
    width, height = dimensions
    pixels = np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype=np.uint8)
    reference = Image.fromarray(pixels[:, :, ::-1])
    path = tmp_path / 'reference.png'
    reference.save(path)
    with Image.open(path) as saved:
        expected = saved.convert('RGB')
    limit = 524288 if camera_count == 3 else 262144
    if width * height > limit:
        scale = math.sqrt(limit / (width * height))
        expected = expected.resize((int(width * scale), int(height * scale)))
    obj = object.__new__(FloraCaptioner)
    obj.adapter = native_adapter()
    obj.unified = SimpleNamespace(prompt=lambda sample, token: 'prompt')
    obj.processor = Mock(return_value={'inputs': 'cpu'})
    obj.processor.apply_chat_template.return_value = 'prompt'
    source = SimpleNamespace(fps=30., instruction='', camera_keys=['camera'] * camera_count)
    plan = {'event_index': 0, 'source_fps_num': 30, 'source_fps_den': 1,
            'blocks': [{'role': 'TARGET', 'start_frame': 0, 'end_frame_exclusive': 2, 'frame_indices': [0, 1]}]}
    _, audit = obj._prepare_request([pixels, pixels], plan, {}, source)
    images = obj.processor.call_args.kwargs['videos'][0]
    assert all(np.array_equal(np.asarray(image), np.asarray(expected)) for image in images)
    assert audit['frame_receipts'][0]['rgb_sha256'] == hashlib.sha256(reference.tobytes()).hexdigest()
    assert audit['image_sizes'][0][0] == {'original': [width, height], 'regularized': list(expected.size)}
    assert not list(tmp_path.glob('caption-*'))


def test_memory_cache_retains_only_current_request_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache reuse is bounded by the request, not the episode's duration."""
    import sys

    monkeypatch.setitem(sys.modules, 'transformers.video_utils', SimpleNamespace(VideoMetadata=SimpleNamespace))
    reads = []

    class Frames:
        """Supply synthetic pixels while tracking context reuse."""

        def __getitem__(self, index: int) -> np.ndarray:
            """Count each decode of a requested frame."""
            reads.append(index)
            return np.zeros((2, 2, 3), dtype=np.uint8)

    obj = object.__new__(FloraCaptioner)
    obj.adapter = native_adapter()
    obj.unified = SimpleNamespace(prompt=lambda sample, token: 'prompt')
    obj.processor = Mock(return_value={})
    obj.processor.apply_chat_template.return_value = 'prompt'
    source = SimpleNamespace(fps=30., instruction='')
    cache = {}
    for start in range(10):
        plan = {'event_index': start, 'source_fps_num': 30, 'source_fps_den': 1,
                'blocks': [{'role': 'TARGET', 'start_frame': start, 'end_frame_exclusive': start + 2,
                            'frame_indices': [start, start + 1]}]}
        obj._prepare_request(Frames(), plan, cache, source)
        assert set(cache) == {start, start + 1}
    assert reads == list(range(11))
