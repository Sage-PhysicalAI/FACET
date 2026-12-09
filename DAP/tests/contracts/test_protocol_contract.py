"""Sixteen input, storage, device and subprocess boundary contracts.

These tests exercise dap's resident protocol and object store.
See docs/ray_yaml_runtime.md for the execution and storage contracts.
"""

import sys
from pathlib import Path
from typing import Any

import pytest

from dap.execution.resident import ResidentClient
from dap.storage.objects import ObjectStore


@pytest.fixture
def runtime() -> dict[str, Any]:
    """Use this repository and test interpreter without model dependencies."""
    return {"python": sys.executable, "working_dir": str(Path(__file__).resolve().parents[2]), "env": {}}


@pytest.mark.parametrize("value", ["spaces in path", "中文", "$(touch forbidden)", "a;b", "", "--x=1"])
def test_arguments_are_not_shell_code(value: str, runtime: dict[str, Any], tmp_path: Path) -> None:
    """A real child preserves every JSON value, including empty strings."""
    client = ResidentClient(runtime, "tests.contracts.runtime_fixtures:EchoAnnotator", {"value": value}, 10)
    try:
        result = client.request("annotate", work={"value": value}, output=str(tmp_path))
        assert result[0]["params"]["value"] == result[0]["work"]["value"] == value
    finally:
        client.close()


@pytest.mark.parametrize("prefix,expected", [("nested", 5), ("nested/special", 1), ("missing", 0), ("", 5)])
def test_object_listing_counts_only_matching_keys(tmp_path: Path, prefix: str, expected: int) -> None:
    """Storage discovery retains recursive object identities and prefix filtering."""
    store = ObjectStore(str(tmp_path))
    for name in ["special/one.mp4", "two.MOV", "three.json", "four.parquet", "five.txt"]:
        store.write("nested/" + name, b"fixture")
    assert len(list(store.list(prefix))) == expected


@pytest.mark.parametrize("mask", ["3,7", "GPU-abc", ""])
def test_device_mask_is_inherited(mask: str, runtime: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The resident preserves scheduler identifiers, including a CPU allocation."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    client = ResidentClient(runtime, "tests.contracts.runtime_fixtures:EchoAnnotator", {}, 10)
    try:
        assert client.request("annotate", work={}, output=str(tmp_path))[0]["gpu"] == mask
    finally:
        client.close()


@pytest.mark.parametrize("mode", ["success", "failure", "timeout"])
def test_subprocess_completion_contract(mode: str, runtime: dict[str, Any], tmp_path: Path) -> None:
    """Only a completed response succeeds; failures and timeouts reap the process."""
    client = ResidentClient(runtime, "tests.contracts.runtime_fixtures:EchoAnnotator", {"mode": mode}, 10)
    client.timeout = 1 if mode == "timeout" else 10
    try:
        if mode == "success":
            assert client.request("annotate", work={}, output=str(tmp_path))[0]["params"] == {"mode": mode}
        else:
            with pytest.raises(TimeoutError if mode == "timeout" else RuntimeError):
                client.request("annotate", work={}, output=str(tmp_path))
    finally:
        client.terminate()
    assert client.process.poll() is not None
