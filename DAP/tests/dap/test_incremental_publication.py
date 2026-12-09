"""Bounded publication overlaps inference and propagates delivery failures."""

from threading import Event
from typing import Any

import pytest

from dap.execution import publication


def test_completion_notifications_coalesce_without_blocking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many completions during one upload require only one additional snapshot."""
    entered = Event()
    release = Event()
    calls: list[str] = []

    def assemble(config: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
        """Hold the first upload while more task completions arrive."""
        calls.append(catalog["dataset_key"])
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return {"status": "published", "published_units": len(calls)}

    monkeypatch.setattr(publication, "assemble_catalog", assemble)
    catalog = {"node_id": "normal", "dataset_key": "dataset"}
    publisher = publication.IncrementalPublisher({}, [catalog])
    try:
        publisher.schedule(catalog)
        assert entered.wait(5)
        for _ in range(100):
            publisher.schedule(catalog)
        assert len(publisher.pending) == 1
        assert len(publisher.dirty) == 1
    finally:
        release.set()
        results = publisher.finish()
    assert calls == ["dataset", "dataset"]
    assert results == [{"status": "published", "published_units": 2}]


def test_upload_failure_is_not_reported_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed delivery is raised to the driver even after inference completed."""
    def fail(config: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
        """Represent a storage failure without changing accepted artifacts."""
        raise OSError("injected upload failure")

    monkeypatch.setattr(publication, "assemble_catalog", fail)
    catalog = {"node_id": "normal", "dataset_key": "dataset"}
    publisher = publication.IncrementalPublisher({}, [catalog])
    publisher.schedule(catalog)
    with pytest.raises(OSError, match="injected upload failure"):
        publisher.finish()
