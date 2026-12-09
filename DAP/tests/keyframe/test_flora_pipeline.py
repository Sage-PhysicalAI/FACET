"""Test GPU isolation, lifecycle and native result topology without CUDA or models."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import Mock

import numpy as np
import pytest

from dap.annotations.keyframe import flora_pipeline as pipeline
from dap.registry import NODES


@pytest.mark.parametrize('mask', ['7,3', 'GPU-abc,GPU-def,GPU-ghi', 'MIG-one,MIG-two,MIG-three,MIG-four'])
def test_gpu_subsets_preserve_assigned_identities(monkeypatch: pytest.MonkeyPatch, mask: str) -> None:
    """Model-local ranks select assigned IDs, including UUID/MIG device identities."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    pipeline.restrict_stage_devices(list(range(1, len(mask.split(',')))))
    assert pipeline.assigned_devices() == mask.split(',')[1:]


@pytest.mark.parametrize('indices', [[], [0, 0], [-1], [2], [True]])
def test_gpu_subset_cannot_expand_or_duplicate_allocation(monkeypatch: pytest.MonkeyPatch, indices: list[int]) -> None:
    """A model child cannot access GPUs outside its parent allocation."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '5,9')
    with pytest.raises(ValueError, match='subset'):
        pipeline.restrict_stage_devices(indices)
    assert pipeline.assigned_devices() == ['5', '9']


@pytest.mark.parametrize('gpu_count', [2, 3, 4])
def test_models_stay_resident_and_use_disjoint_allocations(
    monkeypatch: pytest.MonkeyPatch, gpu_count: int,
) -> None:
    """One segmenter and one multi-GPU captioner are started once per worker."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ','.join(str(index + 10) for index in range(gpu_count)))
    clients = [Mock(), Mock()]
    factory = Mock(side_effect=clients)
    monkeypatch.setattr(pipeline, 'ResidentClient', factory)
    obj = pipeline.FloraPipeline(NODES['keyframe'].defaults)
    assert factory.call_count == 2
    assert factory.call_args_list[0].args[2]['_flora_gpu_indices'] == [0]
    assert factory.call_args_list[1].args[2]['_flora_gpu_indices'] == list(range(1, gpu_count))
    assert factory.call_args_list[0].args[0]['env']['DAP_GPU_LEASE_DIRECTORY'] == ''
    assert clients[0].close.call_count == clients[1].close.call_count == 0
    obj.close()
    obj.close()
    clients[0].close.assert_called_once()
    clients[1].close.assert_called_once()


def test_failed_caption_setup_closes_segmenter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partially initialized worker cannot leak a resident model process."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,8')
    segmenter = Mock()
    monkeypatch.setattr(pipeline, 'ResidentClient', Mock(side_effect=[segmenter, RuntimeError('load failed')]))
    with pytest.raises(RuntimeError, match='load failed'):
        pipeline.FloraPipeline(NODES['keyframe'].defaults)
    segmenter.close.assert_called_once()


def test_close_still_ends_segmenter_if_caption_cleanup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both process groups get cleanup even when one client reports an error."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,8')
    segmenter, captioner = Mock(), Mock()
    captioner.close.side_effect = OSError('fixture cleanup')
    monkeypatch.setattr(pipeline, 'ResidentClient', Mock(side_effect=[segmenter, captioner]))
    obj = pipeline.FloraPipeline(NODES['keyframe'].defaults)
    with pytest.raises(OSError):
        obj.close()
    segmenter.close.assert_called_once()
    assert obj.segmenter is None and obj.captioner is None


def test_native_output_removes_overlaps_and_merges_short_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Short overlapping events are resolved before requesting a caption."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,8')
    segmenter, captioner = Mock(), Mock()
    events = [{'start_frame': 0, 'end_frame': 4}, {'start_frame': 3, 'end_frame': 6}]
    segmenter.request.return_value = {'segments': events, 'seconds': 1.5}
    captioner.request.return_value = {'captions': ['Lift cup'], 'seconds': 2.5}
    monkeypatch.setattr(pipeline, 'ResidentClient', Mock(side_effect=[segmenter, captioner]))
    frames = [np.zeros((8, 8, 3), np.uint8) for _ in range(10)]

    @contextmanager
    def frame_source(width: int | None) -> Iterator[list[np.ndarray]]:
        """Supply bounded real pixels for the existing episode finishing contract."""
        yield frames

    source = SimpleNamespace(frame_source=frame_source, fps=30., root=tmp_path, video_length=10,
        camera_key='observation.images.top', instruction='move cup', episode={
        'episode_index': 1, 'length': 10, 'first_index': 0,
        'videos': {'observation.images.top': [{'start': 0, 'path': 'video.mp4'}]},
        'data_spans': [{'path': 'data.parquet'}]})
    monkeypatch.setattr(pipeline.NativeEpisodeInput, 'from_work', lambda work: source)
    params = dict(NODES['keyframe'].defaults)
    obj = pipeline.FloraPipeline(params)
    (tmp_path / 'flora').mkdir()

    result = obj.annotate({'id': 'fixture'}, tmp_path)

    assert [(item['start_frame'], item['end_frame']) for item in result['subtasks']] == [(0, 9)]
    assert result['covered_frames'] == 10 and result['uncovered_frames'] == 0
    assert result['output_schema'] == 'keyframe_subtasks_flora'
    assert all(item['object'] == item['target'] == '' for item in result['subtasks'])
    final = captioner.request.call_args.kwargs['work']['flora_segments']
    assert [(item['start_frame'], item['end_frame']) for item in final] == [(0, 9)]
    assert json.loads((tmp_path / 'flora/pipeline.json').read_text())['caption_sampling_policy'] == 'native_duration_adaptive_8hz'
    assert segmenter.close.call_count == captioner.close.call_count == 0
    obj.close()


@pytest.mark.parametrize('gpu_count', [2, 4])
def test_real_stage_processes_are_isolated_and_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu_count: int,
) -> None:
    """Real CPU processes inherit disjoint GPU masks without reacquiring the parent lease."""
    from filelock import FileLock
    import socket
    from dap.contracts import fingerprint
    from dap.execution.resident import ResidentClient

    mask = ','.join(f'GPU-test-{index}' for index in range(gpu_count))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    lease_root = tmp_path / 'leases'
    lease_root.mkdir()
    monkeypatch.setenv('DAP_GPU_LEASE_DIRECTORY', str(lease_root))

    def client(runtime: dict[str, Any], implementation: str, params: dict[str, Any], timeout: int) -> ResidentClient:
        """Replace only model implementation; retain actual environment and protocol handling."""
        return ResidentClient(runtime, 'tests.keyframe.fake_native:DeviceProbe', params, timeout)

    monkeypatch.setattr(pipeline, 'ResidentClient', client)
    params = {**NODES['keyframe'].defaults, 'agent_timeout': 30}
    host_leases = lease_root / fingerprint(socket.gethostname())
    host_leases.mkdir()
    with FileLock(str(host_leases / f'{fingerprint(mask)}.lock')):
        obj = pipeline.FloraPipeline(params)
        assert obj.segmenter is not None and obj.captioner is not None
        try:
            seg = obj.segmenter.request('annotate', work={}, output=str(tmp_path / 'seg'))
            cap = obj.captioner.request('annotate', work={}, output=str(tmp_path / 'cap'))
            assert seg['devices'] == 'GPU-test-0'
            assert cap['devices'] == ','.join(mask.split(',')[1:])
            assert seg['lease_directory'] == cap['lease_directory'] == ''
            assert seg['parent_signal'] == cap['parent_signal'] == '9'
            assert pipeline.assigned_devices() == mask.split(',')
            processes = [obj.segmenter.process, obj.captioner.process]
        finally:
            obj.close()
    assert all(process is not None and process.poll() is not None for process in processes)


@pytest.mark.parametrize('role', ['segmenter', 'captioner'])
def test_stage_lifecycle_restricts_devices_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str,
) -> None:
    """Production stage methods isolate first, then run and close their owned model."""
    from dap.contracts import ArtifactWriter
    from dap.annotations.keyframe import flora, flora_caption

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a,GPU-b,GPU-c')
    death_signal = Mock()
    monkeypatch.setattr(pipeline, 'bind_parent_lifetime', death_signal)
    backend = Mock()
    backend.segment.return_value = [{'start_frame': 0, 'end_frame': 15}]
    backend.caption.return_value = ['Lift cup']
    indices = [0] if role == 'segmenter' else [1, 2]
    expected = ['GPU-a'] if role == 'segmenter' else ['GPU-b', 'GPU-c']

    def load(params: dict[str, Any]) -> Any:
        """Observe the environment at the actual model constructor boundary."""
        death_signal.assert_called_once()
        assert pipeline.assigned_devices() == expected
        return backend

    monkeypatch.setattr(flora, 'FloraSegmenter', load)
    monkeypatch.setattr(flora_caption, 'FloraCaptioner', load)
    class Pixels(list):
        """Supply stage pixels while exposing the native alignment audit hook."""

        def write_alignment_audit(self, path: Path) -> None:
            """The fixture has no source clocks to persist."""

    pixels = Pixels([np.zeros((4, 4, 3), np.uint8) for _ in range(16)])

    @contextmanager
    def frames(width: int | None) -> Iterator[list[np.ndarray]]:
        """Expose bounded frames to the real segmentation stage wrapper."""
        yield pixels

    source = SimpleNamespace(frame_source=frames, fps=30., instruction='move cup')
    monkeypatch.setattr(pipeline.NativeEpisodeInput, 'from_work', lambda work: source)
    stage = pipeline.FloraSegmentStage() if role == 'segmenter' else pipeline.FloraCaptionStage()
    stage.setup({'_flora_gpu_indices': indices})
    result = stage.annotate({'flora_segments': [{'start_frame': 0, 'end_frame': 15}]}, ArtifactWriter(tmp_path))
    assert result['seconds'] >= 0
    if role == 'segmenter':
        assert result['segments'] == [{'start_frame': 0, 'end_frame': 15}]
        backend.segment.assert_called_once_with(pixels, 30., 'move cup', tmp_path / 'flora')
    else:
        assert result['captions'] == ['Lift cup']
        backend.caption.assert_called_once_with(source, [{'start_frame': 0, 'end_frame': 15}], tmp_path / 'flora')
    stage.close()
    assert getattr(stage, role) is None
