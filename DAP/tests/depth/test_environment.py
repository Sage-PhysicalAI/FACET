"""Child processes must not search the remote dataset cwd for shared libraries."""

import os

import pytest

from dap.annotations.depth.inference import remove_empty_library_search_paths


@pytest.mark.parametrize("value, expected", [
    (None, None),
    ("", ""),
    ("/opencv/lib64:", "/opencv/lib64"),
    (":/cuda/lib::/opencv/lib64:", "/cuda/lib:/opencv/lib64"),
    ("/cuda/lib:/opencv/lib64", "/cuda/lib:/opencv/lib64"),
])
def test_remove_empty_library_search_paths(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: str | None,
) -> None:
    """Drop implicit cwd searches while preserving explicit paths and unset state."""
    if value is None:
        monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH", value)
    remove_empty_library_search_paths()
    assert os.environ.get("LD_LIBRARY_PATH") == expected
