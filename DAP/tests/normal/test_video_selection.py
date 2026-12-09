"""Selected source ranges retain their pixels, order, and native video geometry."""

from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from dap.annotations.normal.normal_ops import Intrinsics
from dap.annotations.normal.video import render_video, validate_video


def test_disjoint_ranges_skip_unselected_pixels(tmp_path: Path) -> None:
    """Actual seeking and encoding compact two ranges, including tail batches."""
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    assert writer.isOpened()
    for intensity in [10, 30, 60, 90, 120, 150, 180, 220]:
        writer.write(np.full((24, 32, 3), intensity, dtype=np.uint8))
    writer.release()
    observed: list[float] = []

    def predict(images: list[np.ndarray], intrinsics: list[Any]) -> list[Any]:
        """Substitute inference while observing the actual decoded selection."""
        observed.extend(float(image.mean()) for image in images)
        return [SimpleNamespace(normal=np.tile(np.array([0, 0, -1], np.float32), (24, 32, 1))) for image in images]

    target = tmp_path / "selected.mp4"
    report = render_video(SimpleNamespace(torch=None, predict_batch=predict), source, target,
                          frame_count=5, frame_ranges=[(1, 3), (5, 8)], batch_size=2,
                          intrinsics=Intrinsics.from_focal(600, 32, 24), shape=(24, 32, 3),
                          fps=10, prefetch=2, write_depth=2)
    assert observed == pytest.approx([30, 60, 150, 180, 220], abs=5)
    assert report["frames"] == 5
    assert validate_video(target, frames=5, shape=(24, 32, 3), fps=10)["width"] == 32


@pytest.mark.parametrize("ranges", [[], [(-1, 2)], [(2, 2)], [(2, 4), (3, 4)], [(0, 2)]])
def test_invalid_ranges_fail_before_opening_media(tmp_path: Path, ranges: list[tuple[int, int]]) -> None:
    """Invalid intervals cannot produce successful partial output."""
    with pytest.raises(ValueError, match="frame ranges"):
        render_video(None, tmp_path / "missing.mp4", tmp_path / "output.mp4", frame_count=3,
                     frame_ranges=ranges, batch_size=2, intrinsics=Intrinsics.from_focal(600, 32, 24),
                     shape=(24, 32, 3))
    assert not (tmp_path / "output.mp4").exists()


def test_output_validation_uses_one_four_thread_scan(tmp_path: Path) -> None:
    """One real scan retains decoded counts, stream properties and GOP checks."""
    from dap.annotations.normal.video import open_encoder, finish_encoder

    path = tmp_path / 'normal.mp4'
    encoder = open_encoder(path, 32, 24, 10, 2)
    assert encoder.stdin is not None
    for intensity in range(5):
        encoder.stdin.write(np.full((24, 32, 3), intensity * 40, dtype=np.uint8).tobytes())
    finish_encoder(encoder)
    with patch('dap.annotations.normal.video.subprocess.run', wraps=subprocess.run) as run:
        details = validate_video(path, frames=5, shape=(24, 32, 3), fps=10, max_gop=2)
    assert run.call_count == 1
    command = run.call_args.args[0]
    assert '-count_frames' in command and '-show_frames' in command
    assert command[command.index('-threads') + 1] == '4'
    assert details['nb_read_frames'] == '5'
    assert details['keyframe_indices'] == [0, 2, 4]
    with pytest.raises(RuntimeError, match='keyframe interval'):
        validate_video(path, frames=5, shape=(24, 32, 3), fps=10, max_gop=1)


@pytest.mark.parametrize('change', ['count', 'records', 'first_keyframe', 'size', 'fps', 'duration'])
def test_combined_scan_retains_each_qc_rejection(tmp_path: Path, change: str) -> None:
    """No successful stream count can hide missing frame records or invalid metadata."""
    stream = {'width': 32, 'height': 24, 'avg_frame_rate': '10/1', 'nb_read_frames': '3', 'duration': '0.3'}
    records = [{'key_frame': 1}, {'key_frame': 0}, {'key_frame': 1}]
    if change == 'count':
        stream['nb_read_frames'] = '2'
    elif change == 'records':
        records.pop()
    elif change == 'first_keyframe':
        records[0]['key_frame'] = 0
    elif change == 'size':
        stream['width'] = 30
    elif change == 'fps':
        stream['avg_frame_rate'] = '20/1'
    else:
        stream['duration'] = '0.4'
    response = subprocess.CompletedProcess([], 0, stdout=json.dumps({'streams': [stream], 'frames': records}))
    with patch('dap.annotations.normal.video.subprocess.run', return_value=response), pytest.raises(RuntimeError):
        validate_video(tmp_path / 'normal.mp4', frames=3, shape=(24, 32, 3), fps=10)
