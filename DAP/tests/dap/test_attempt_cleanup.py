"""Transient cleanup errors must not invalidate a completed isolated attempt."""
from __future__ import annotations

import errno
from pathlib import Path
from typing import Any
import tempfile
from unittest.mock import Mock

import pytest

from dap.storage.temporary import attempt_directory


@pytest.mark.parametrize('failures', [0, 1, 4])
def test_cleanup_retries_only_owned_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int,
) -> None:
    """Reproduce ENOTEMPTY and then really remove the complete attempt tree."""
    real_cleanup = tempfile.TemporaryDirectory.cleanup
    calls = 0

    def cleanup(temporary: tempfile.TemporaryDirectory[str]) -> None:
        """Report the observed race before using the real cleanup implementation."""
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise OSError(errno.ENOTEMPTY, 'Directory not empty', temporary.name)
        real_cleanup(temporary)

    monkeypatch.setattr(tempfile.TemporaryDirectory, 'cleanup', cleanup)
    sleep = Mock()
    monkeypatch.setattr('dap.storage.temporary.time.sleep', sleep)
    neighbor = tmp_path / 'another-attempt'
    neighbor.mkdir()
    (neighbor / 'keep').write_text('accepted unrelated data')
    with attempt_directory(tmp_path) as root:
        (root / 'output/parts').mkdir(parents=True)
        (root / 'output/parts/part.parquet').write_bytes(b'fixture')
    assert not root.exists()
    assert (neighbor / 'keep').read_text() == 'accepted unrelated data'
    assert calls == failures + 1
    assert sleep.call_count == failures


@pytest.mark.parametrize('code,expected_calls', [(errno.ENOTEMPTY, 5), (errno.EACCES, 1), (errno.EIO, 1)])
def test_cleanup_propagates_persistent_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, expected_calls: int,
) -> None:
    """A bounded retry must not hide permission, IO or persistent cleanup failures."""
    cleanup = Mock(side_effect=OSError(code, 'fixture cleanup failure'))
    monkeypatch.setattr(tempfile.TemporaryDirectory, 'cleanup', cleanup)
    monkeypatch.setattr('dap.storage.temporary.time.sleep', Mock())
    with pytest.raises(OSError) as error:
        with attempt_directory(tmp_path):
            pass
    assert error.value.errno == code
    assert cleanup.call_count == expected_calls


def test_body_failure_is_preserved_after_cleanup(tmp_path: Path) -> None:
    """Cleanup still happens when inference or validation raises an error."""
    with pytest.raises(ValueError, match='inference failed'):
        with attempt_directory(tmp_path) as root:
            (root / 'input').write_text('fixture')
            raise ValueError('inference failed')
    assert not root.exists()


def test_worker_acceptance_survives_transient_cleanup(
    run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: an already accepted real worker result must not become failed."""
    from dap.execution.plan import build_plan, output_store
    from dap.outputs.publication import accepted
    from tests.dap.fake_models import FixtureWorker

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-test-assigned')
    plan = build_plan(run_config)
    real_cleanup = tempfile.TemporaryDirectory.cleanup
    injected = False
    owned = []

    def cleanup(temporary: tempfile.TemporaryDirectory[str]) -> None:
        """Fail exactly once after the worker has produced and accepted its output."""
        nonlocal injected
        path = Path(temporary.name)
        if path.name.startswith('attempt-') and not injected:
            injected = True
            owned.append(path)
            raise OSError(errno.ENOTEMPTY, 'Directory not empty', str(path / 'output/parts'))
        real_cleanup(temporary)

    monkeypatch.setattr(tempfile.TemporaryDirectory, 'cleanup', cleanup)
    monkeypatch.setattr('dap.storage.temporary.time.sleep', Mock())
    worker = FixtureWorker(run_config, run_config['nodes'][0])
    try:
        task = plan['tasks'][0]
        receipt = worker.execute(task)
        assert accepted(output_store(run_config), task['unit_id'], task['signature']) == receipt
        assert worker.execute(task) == receipt
    finally:
        worker.close()
    assert injected and all(not path.exists() for path in owned)
