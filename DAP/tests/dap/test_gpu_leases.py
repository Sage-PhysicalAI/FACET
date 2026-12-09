"""Exercise GPU lease isolation across model processes without CUDA."""

from __future__ import annotations

import io
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest


def _hold_runtime_lease(directory: str, hostname: str, ready: Any, release: Any) -> None:
    """Hold the real runtime setup lease until the parent releases this child."""
    from dap.runtime.process import serve

    class Fixture:
        """Signal entry into setup after the runtime has acquired its lease."""

        def setup(self, params: dict[str, Any]) -> None:
            """Keep the lease occupied for a second model process to contend."""
            ready.set()
            if not release.wait(15):
                raise TimeoutError("Test parent did not release the model lease")

        def close(self) -> None:
            """The runtime releases the lease after closing the model."""

    requests = [
        {"id": 1, "operation": "setup", "implementation": "fixture:Fixture", "params": {}},
        {"id": 2, "operation": "close"},
    ]
    environment = {"DAP_GPU_LEASE_DIRECTORY": directory, "CUDA_VISIBLE_DEVICES": "0,1", "DAP_PARENT_PID": "0"}
    with patch.dict(os.environ, environment), patch("socket.gethostname", return_value=hostname), \
         patch("dap.runtime.process.importlib.import_module", return_value=SimpleNamespace(Fixture=Fixture)):
        serve(io.StringIO("\n".join(json.dumps(item) for item in requests) + "\n"), io.StringIO())


@pytest.mark.parametrize("is_same_host", [False, True])
def test_gpu_lease_is_host_scoped(tmp_path: Path, is_same_host: bool) -> None:
    """Equal GPU masks contend on one host and run concurrently on distinct hosts."""
    context = multiprocessing.get_context("spawn")
    first_ready, second_ready = context.Event(), context.Event()
    release = context.Event()
    first = context.Process(target=_hold_runtime_lease, args=(str(tmp_path), "host-a", first_ready, release))
    second = context.Process(target=_hold_runtime_lease, args=(
        str(tmp_path), "host-a" if is_same_host else "host-b", second_ready, release))
    first.start()
    try:
        assert first_ready.wait(5), "First model never acquired its GPU lease"
        second.start()
        try:
            assert second_ready.wait(1 if is_same_host else 5) is not is_same_host
        finally:
            release.set()
            second.join(5)
            if second.is_alive():
                second.terminate()
                second.join(5)
        assert second.exitcode == 0
    finally:
        release.set()
        first.join(5)
        if first.is_alive():
            first.terminate()
            first.join(5)
    assert first.exitcode == 0
