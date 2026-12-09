"""Camera preparation and export overlap while SAM and fitting share one gate."""

from concurrent.futures import ThreadPoolExecutor
import json
import importlib
from pathlib import Path
from threading import Event, Lock
from typing import Any

import numpy as np
import pytest

from dap.annotations.robot_camera_calibration import inference
from tests.calibration.helpers import calibration_settings


def test_abc_preparation_and_export_do_not_hold_device_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second input prepares during SAM; first output exports during peer SAM."""
    gate = Lock()
    first_sam = Event()
    peer_prepared = Event()
    first_export = Event()
    peer_sam = Event()
    completed_export = Event()
    active_calls: list[str] = []

    def prepare(args: Any) -> tuple[Any, ...]:
        """Keep episode-specific CPU preparation outside the shared GPU entry."""
        if args.episode == 1:
            assert first_sam.wait(5)
            peer_prepared.set()
            assert first_export.wait(5)
        return {'length': 8}, None, None, None, np.eye(3), np.zeros((3, 3))

    def segment(command: list[str], **kwargs: Any) -> None:
        """Simulate asynchronous SAM completion under exclusive model ownership."""
        assert gate.locked()
        output = Path(command[command.index('--output') + 1])
        active_calls.append(output.name)
        if output.name == 'a':
            first_sam.set()
            assert peer_prepared.wait(5)
        else:
            peer_sam.set()
            assert completed_export.wait(5)

    def fit(args: Any, *unused: Any) -> np.ndarray:
        """Geometry fitting must retain the same device protection as SAM."""
        assert gate.locked()
        (args.output / 'quality.json').write_text(json.dumps({'passed': True}))
        return np.eye(4)

    def export(output: Path, *args: Any, **kwargs: Any) -> int:
        """Output work can progress while a peer is actively using the model."""
        assert kwargs['device_lock'] is gate
        if output.name == 'a':
            first_export.set()
            try:
                assert peer_sam.wait(5)
            finally:
                completed_export.set()
        return 0

    monkeypatch.setattr(inference, 'prepare', prepare)
    monkeypatch.setattr(inference.subprocess, 'run', segment)
    monkeypatch.setattr(inference, 'calibrate', fit)
    monkeypatch.setattr(importlib.import_module('dap.annotations.robot_camera_calibration.render'), 'export', export)
    monkeypatch.setenv('PATH', '/usr/bin:/bin')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(inference.run_episode,
                               calibration_settings(tmp_path / name, episode=index), device_lock=gate)
                   for index, name in enumerate(['a', 'b'])]
        for future in futures:
            future.result(timeout=15)
    assert active_calls == ['a', 'b']
    assert not gate.locked()
    for name in ['a', 'b']:
        assert json.loads((tmp_path / name / 'status.json').read_text())['status'] == 'complete'
