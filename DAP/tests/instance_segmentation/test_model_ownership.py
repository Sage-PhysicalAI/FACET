"""Explicit model ownership within one Ray-assigned runtime."""

from _thread import LockType
from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Iterator
from unittest.mock import Mock

import pytest

from dap.annotations.instance_segmentation.annotator import InstanceSegmentationAnnotator
from dap.annotations.instance_segmentation import resident


@pytest.fixture
def model_clients(monkeypatch: pytest.MonkeyPatch) -> Iterator[InstanceSegmentationAnnotator]:
    """Exercise real request locking without starting model interpreters."""
    client_type = resident.ResidentClient

    def create_client(python: str, kind: str, *, request_lock: LockType | None = None) -> resident.ResidentClient:
        """Substitute pipe execution while retaining production request methods."""
        client = client_type.__new__(client_type)
        client.request_lock = request_lock if request_lock is not None else threading.Lock()
        client._request = Mock(return_value={"model": kind})
        client.close = Mock()
        return client

    monkeypatch.setenv("SAM3_PY", "/runtime/sam/python")
    monkeypatch.setenv("VLM_PY", "/runtime/vlm/python")
    monkeypatch.setattr(resident, "ResidentClient", create_client)
    node = InstanceSegmentationAnnotator()
    node.setup({})
    try:
        yield node
    finally:
        node.close()


def test_sam_and_vlm_requests_can_overlap(model_clients: InstanceSegmentationAnnotator) -> None:
    """A blocked SAM request must not prevent VLM from completing its request."""
    sam, vlm = model_clients._client("sam"), model_clients._client("vlm")
    assert sam.request_lock is not vlm.request_lock
    started = threading.Event()
    release = threading.Event()

    def block_sam(payload: dict[str, str]) -> dict[str, str]:
        """Keep one real request lock held until its peer completes."""
        started.set()
        assert release.wait(5)
        return {"model": "sam"}

    sam._request.side_effect = block_sam
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(sam.request, {})
        try:
            assert started.wait(5)
            assert pool.submit(vlm.request, {}).result(timeout=5) == {"model": "vlm"}
        finally:
            release.set()
        assert pending.result(timeout=5) == {"model": "sam"}


@pytest.mark.parametrize("kind", ["sam", "vlm"])
def test_same_model_requests_remain_serial(
    model_clients: InstanceSegmentationAnnotator, kind: str,
) -> None:
    """Concurrent callers cannot enter the same model's pipe exchange together."""
    client = model_clients._client(kind)
    assert model_clients._client(kind) is client
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempted = threading.Event()

        def request() -> dict[str, str]:
            """Signal admission before waiting on the actual model lock."""
            attempted.set()
            return client.request({})

        client.request_lock.acquire()
        try:
            pending = pool.submit(request)
            assert attempted.wait(5)
            client._request.assert_not_called()
        finally:
            client.request_lock.release()
        assert pending.result(timeout=5) == {"model": kind}
    client._request.assert_called_once_with({})


def test_node_reuses_children_and_reaps_both_on_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """SAM and VLM stay local to the node and their interpreter selection is explicit."""
    monkeypatch.setenv("SAM3_PY", "/runtime/sam/python")
    monkeypatch.setenv("VLM_PY", "/runtime/vlm/python")
    clients = [Mock(), Mock()]
    factory = Mock(side_effect=clients)
    monkeypatch.setattr(resident, "ResidentClient", factory)
    node = InstanceSegmentationAnnotator()
    node.setup({})
    assert node._client("sam") is node._client("sam") is clients[0]
    assert node._client("vlm") is clients[1]
    assert factory.call_args_list[0].args == ("/runtime/sam/python", "sam")
    assert factory.call_args_list[1].args == ("/runtime/vlm/python", "vlm")
    node.close()
    node.close()
    assert not node.clients
    for client in clients:
        client.close.assert_called_once()


def test_close_error_does_not_leave_other_child_running() -> None:
    """All owned children are reaped even when one process cleanup fails."""
    node = InstanceSegmentationAnnotator()
    sam, vlm = Mock(), Mock()
    sam.close.side_effect = RuntimeError("cleanup failed")
    node.clients = {"sam": sam, "vlm": vlm}
    with pytest.raises(RuntimeError, match="cleanup failed"):
        node.close()
    vlm.close.assert_called_once()
    assert not node.clients
