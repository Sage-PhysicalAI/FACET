"""Cross-episode overlap retains one caller per native model stage."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from dap.annotations.keyframe import flora_pipeline as module
from dap.registry import NODES


def test_caption_a_overlaps_segmentation_b_without_duplicate_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use real pipeline coordination, interval merging and per-episode evidence."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a,GPU-b')
    caption_a = threading.Event()
    segmentation_b = threading.Event()
    release_a = threading.Event()
    instances = []
    active = {'segment':0, 'caption':0}
    lock = threading.Lock()

    class Stage:
        """Substitute only the two native model requests, keeping pipeline logic."""

        def __init__(self, runtime: dict[str, Any], implementation: str, params: dict[str, Any], timeout: int) -> None:
            """Identify the two distinct resident stages and count their creation."""
            self.role = 'segment' if implementation.endswith('FloraSegmentStage') else 'caption'
            instances.append(self)

        def request(self, operation: str, **payload: Any) -> dict[str, Any]:
            """Prove cross-stage concurrency while rejecting same-stage overlap."""
            name = payload['work']['name']
            with lock:
                active[self.role] += 1
                assert active[self.role] == 1
            try:
                if self.role == 'segment':
                    if name == 'b':
                        assert caption_a.is_set()
                        segmentation_b.set()
                    return {'seconds': .1, 'segments': [{'start_frame':0, 'end_frame':29}]}
                if name == 'a':
                    caption_a.set()
                    assert release_a.wait(10)
                return {'seconds': .1, 'captions': [name]}
            finally:
                with lock:
                    active[self.role] -= 1

        def close(self) -> None:
            """No model resource is allocated in this CPU-only test."""

    @contextmanager
    def frames(width: int | None) -> Iterator[list[int]]:
        """Supply minimal frames to the output boundary."""
        yield list(range(30))

    source = SimpleNamespace(fps=30., video_length=30, frame_source=frames)
    monkeypatch.setattr(module, 'ResidentClient', Stage)
    monkeypatch.setattr(module.NativeEpisodeInput, 'from_work', lambda work: source)
    monkeypatch.setattr(module, 'finish_episode', lambda source, labelled, *args, **kwargs: {'segments': labelled})
    params = dict(NODES['keyframe'].defaults)
    pipeline = module.FloraPipeline(params)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(pipeline.annotate, {'name':'a'}, tmp_path/'a')
            assert caption_a.wait(10)
            b = pool.submit(pipeline.annotate, {'name':'b'}, tmp_path/'b')
            try:
                assert segmentation_b.wait(10)
                assert not a.done()
            finally:
                release_a.set()
            assert a.result(timeout=10)['segments'][0]['name'] == 'a'
            assert b.result(timeout=10)['segments'][0]['name'] == 'b'
        assert len(instances) == 2
        for name in ['a', 'b']:
            timings = json.loads((tmp_path/name/'flora/pipeline.json').read_text())['timings']
            assert timings['caption_queue_seconds'] >= 0
            assert timings['segmentation_queue_seconds'] >= 0
    finally:
        release_a.set()
        pipeline.close()
