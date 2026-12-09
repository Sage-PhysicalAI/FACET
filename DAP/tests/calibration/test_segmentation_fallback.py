"""SAM subprocess failures retain explicit prior-pose QA without pretending to fit."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.robot_camera_calibration.inference import run_episode
from tests.calibration.helpers import calibration_settings


@pytest.mark.parametrize('is_enforced', [False, True])
@pytest.mark.parametrize('has_overlap', [False, True])
def test_sam_failure_prior_export_and_strict_rejection(
    tmp_path: Path, is_enforced: bool, has_overlap: bool,
) -> None:
    """Use actual projection serialization and retain every source index in report-only mode."""
    output = tmp_path / 'run'
    args = calibration_settings(output)
    args.enforce_quality = is_enforced
    args.video_frames = -1
    gate = threading.Lock() if has_overlap else None
    alignment = pa.table({'timestamp': [0., 1 / 30], 'frame_index': [0, 1],
                          'episode_index': [4, 4], 'index': [2762, 2763], 'task_index': [0, 0]})
    info = {'episode_uuid': 'source-episode', 'length': 2, 'width': 224, 'height': 168,
            'fps': 30., 'calibration_topic': '/top-camera-info', 'sample_frames': [0, 1],
            'D': [0.] * 5, 'distortion_model': 'plumb_bob'}
    prior = np.eye(4)
    prior[0, 3] = .25
    model = SimpleNamespace(prior=prior, world_bases=[np.eye(4), np.eye(4)],
                            faces=np.array([[0, 1, 2]], dtype=np.int32), vertex_arm=np.zeros(3, dtype=int),
                            set_state=MagicMock(), endpoints=lambda: np.array([[0., 0., 1.], [.2, 0., 1.]]))
    intrinsic = np.array([[100., 0., 112.], [0., 100., 84.], [0., 0., 1.]])

    def fail_segmentation(*values: Any, **options: Any) -> None:
        """Write the child's quality rejection before it exits nonzero."""
        stream = options.get('stdout')
        if stream is not None:
            stream.write('ValueError: SAM3 segmented too few frames: 7/14')
        raise subprocess.CalledProcessError(1, ['sam3'])

    with (
        patch.dict(sys.modules, {'torch': MagicMock(Tensor=type('Tensor', (), {}))}),
        patch('dap.annotations.robot_camera_calibration.inference.prepare',
              return_value=(info, alignment, {}, model, intrinsic, np.empty((0, 3)))),
        patch('dap.annotations.robot_camera_calibration.inference.subprocess.run', side_effect=fail_segmentation),
        patch('dap.annotations.robot_camera_calibration.inference.calibrate') as fit,
    ):
        if is_enforced:
            with pytest.raises(subprocess.CalledProcessError):
                run_episode(args, device_lock=gate)
            assert json.loads((output / 'status.json').read_text())['status'] == 'failed'
            assert not (output / 'final_extrinsics.json').exists()
            assert not (output / 'points.parquet').exists()
            return
        run_episode(args, device_lock=gate)
        fit.assert_not_called()
    assert gate is None or not gate.locked()
    quality = json.loads((output / 'quality.json').read_text())
    assert quality['passed'] is False and quality['needs_review'] is True
    assert quality['failure_reason'] == 'sam_segmentation_failed'
    assert quality['fallback'] == 'xml_camera_prior'
    assert '7/14' in quality['error']
    pose = json.loads((output / 'final_extrinsics.json').read_text())
    np.testing.assert_array_equal(pose['camera_T_world'], prior)
    np.testing.assert_array_equal(np.array(pose['world_T_camera']) @ prior, np.eye(4))
    assert pose['quality'] == quality
    points = pq.ParquetFile(output / 'points.parquet').read()
    assert points.select(alignment.column_names).equals(alignment)
    assert points['left_gripper'][0].as_py()['camera_xyz_m'] == [.25, 0., 1.]
    status = json.loads((output / 'status.json').read_text())
    assert status['status'] == 'complete' and status['quality_passed'] is False


def test_failed_fallback_export_never_marks_episode_complete(tmp_path: Path) -> None:
    """An output storage error must remain a real execution failure."""
    output = tmp_path / 'run'
    args = calibration_settings(output)
    info = {'episode_uuid': 'source', 'length': 1, 'width': 224, 'height': 168}
    model = SimpleNamespace(prior=np.eye(4), world_bases=[np.eye(4)] * 2)
    with (
        patch('dap.annotations.robot_camera_calibration.inference.prepare',
              return_value=(info, pa.table({}), {}, model, np.eye(3), np.empty((0, 3)))),
        patch('dap.annotations.robot_camera_calibration.inference.subprocess.run',
              side_effect=subprocess.CalledProcessError(1, ['sam3'])),
        patch('dap.annotations.robot_camera_calibration.render.export', side_effect=OSError('disk full')),
    ):
        with pytest.raises(OSError, match='disk full'):
            run_episode(args)
    assert json.loads((output / 'status.json').read_text())['status'] == 'failed'
