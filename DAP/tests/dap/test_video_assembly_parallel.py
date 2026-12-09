"""Parallel video validation preserves timeline ordering and complete-output checks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from dap.media.video import concat_segments
from dap.outputs.videos import assemble_videos
from dap.storage.objects import ObjectStore


def test_segment_checks_overlap_and_concat_keeps_source_order(tmp_path: Path) -> None:
    """Out-of-order validation completion cannot reorder the concat list."""
    barrier = threading.Barrier(2)
    first, second = tmp_path / 'first.mp4', tmp_path / 'second.mp4'
    target = tmp_path / 'final.mp4'
    details = {'codec_name': 'h264', 'pix_fmt': 'yuv420p', 'width': 32, 'height': 24,
               'r_frame_rate': '10/1', 'time_base': '1/10240', 'fps': 10.0}

    def probe(path: Path, **kwargs: Any) -> dict[str, Any]:
        """Require both segment scans to be in flight before either can finish."""
        assert kwargs['decode_threads'] == 4
        if path in (first, second):
            barrier.wait(timeout=5)
        return {**details, 'frames': 6 if path not in (first, second) else 3}

    def concat(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        """Inspect the real ordered concat list and materialize its temporary output."""
        listing = Path(command[command.index('-i') + 1]).read_text().splitlines()
        assert listing == [f"file '{first}'", f"file '{second}'"]
        Path(command[-1]).write_bytes(b'complete')
        return subprocess.CompletedProcess(command, 0)

    with patch('dap.media.video.probe', side_effect=probe), \
            patch('dap.media.video.subprocess.run', side_effect=concat):
        result = concat_segments([(3, 6, second), (0, 3, first)], target, 6, decode_threads=4)
    assert result['frames'] == 6 and target.read_bytes() == b'complete'


def test_parallel_bad_segment_never_starts_concat(tmp_path: Path) -> None:
    """All segment decode checks must pass before any merged file can appear."""
    with patch('dap.media.video.probe', return_value={'frames': 2}), \
            patch('dap.media.video.subprocess.run') as command:
        with pytest.raises(ValueError, match='segment frame count'):
            concat_segments([(0, 3, tmp_path / 'a.mp4'), (3, 6, tmp_path / 'b.mp4')],
                            tmp_path / 'output.mp4', 6, decode_threads=4)
    command.assert_not_called()
    assert not (tmp_path / 'output.mp4').exists()


def test_independent_videos_overlap_with_exact_pixels_and_mappings(tmp_path: Path) -> None:
    """Real copied bitstreams preserve selected pixels while final videos assemble concurrently."""
    store = ObjectStore(str(tmp_path / 'state'))
    receipts = []
    expected = {}
    for camera in ['top', 'wrist']:
        logical = f'edge/fixture/videos/{camera}/file.mp4'
        expected[logical] = []
        for episode in range(2):
            path = tmp_path / f'{camera}-{episode}.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (32, 24))
            assert writer.isOpened()
            for intensity in [30 + episode * 80, 60 + episode * 80]:
                writer.write(np.full((24, 32, 3), intensity, dtype=np.uint8))
            writer.release()
            capture = cv2.VideoCapture(str(path))
            while True:
                success, frame = capture.read()
                if not success:
                    break
                expected[logical].append(frame)
            capture.release()
            mapping = [{'episode_index': episode, 'episode_start': 0, 'source_start': episode * 2,
                        'source_stop': episode * 2 + 2, 'output_start': 0, 'output_stop': 2}]
            artifact = store.upload_unique(f'{camera}/{episode}.mp4', path)
            report = tmp_path / f'{camera}-{episode}.json'
            report.write_text(json.dumps({'frame_mapping': mapping, 'frames': 2}))
            sidecar = store.upload_unique(f'{camera}/{episode}.json', report)
            receipts.append({'node': 'edge', 'artifacts': [
                {**artifact, 'logical_path': logical, 'metadata': {'kind': 'video', 'frame_mapping': mapping}},
                {**sidecar, 'logical_path': logical + '.selection.json', 'metadata': {'kind': 'selection_report'}},
            ]})
    barrier = threading.Barrier(2)

    def assemble(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Require both final-file jobs to run before entering real decoding and concat."""
        barrier.wait(timeout=5)
        return concat_segments(*args, **kwargs)

    with patch('dap.outputs.videos.concat_segments', side_effect=assemble):
        result = assemble_videos(store, list(reversed(receipts)), tmp_path / 'assembly', {})
    for logical, frames in expected.items():
        artifact = result[logical]
        assert artifact['metadata']['video_info']['frames'] == 4
        assert [span['output_start'] for span in artifact['metadata']['frame_mapping']] == [0, 2]
        capture = cv2.VideoCapture(str(store.root / artifact['key']))
        for frame in frames:
            success, actual = capture.read()
            assert success
            np.testing.assert_array_equal(actual, frame)
        assert not capture.read()[0]
        capture.release()
