"""Regression coverage for empty Clusterx ranks in independent SAM children."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from dap.annotations.robot_camera_calibration.environment import calibration_environment


@pytest.mark.parametrize("rank", ["", "7"])
def test_calibration_child_has_single_process_ranks(rank: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """SAM's integer rank imports work without changing the allocated GPU mask."""
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(name, rank)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    environment = calibration_environment(sys.executable, str(Path.cwd()))
    subprocess.run([sys.executable, "-c",
                    "import os; assert int(os.environ['RANK']) == 0; "
                    "assert int(os.environ['LOCAL_RANK']) == 0; "
                    "assert int(os.environ['WORLD_SIZE']) == 1; "
                    "assert int(os.environ['LOCAL_WORLD_SIZE']) == 1; "
                    "assert os.environ['CUDA_VISIBLE_DEVICES'] == '6'"],
                   env=environment, check=True)
    assert os.environ["RANK"] == rank
