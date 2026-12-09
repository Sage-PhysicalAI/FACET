"""Bounded execution-plan records on the shared filesystem."""

from pathlib import Path
from typing import Any

import pytest

from dap.execution.runner import _record_plan
from dap.storage.objects import ObjectStore


def test_plan_record_is_small_and_idempotent(tmp_path: Path) -> None:
    """State stores identity and counts without duplicating execution payloads."""
    plan: dict[str, Any] = {
        "plan_id": "fixture", "schema_version": 1, "code_revision": "revision",
        "tasks": [{"payload": "x" * 1000000}], "catalogs": [{"dataset_key": "one"}],
    }
    store = ObjectStore(str(tmp_path))

    _record_plan(store, plan)
    _record_plan(store, plan)

    record = store.read_json("_plans/fixture.summary.json")
    assert record == {"schema_version": 1, "plan_id": "fixture", "plan_schema_version": 1,
                      "code_revision": "revision", "task_count": 1, "catalog_count": 1}
    assert (tmp_path / "_plans/fixture.summary.json").stat().st_size < 1024
    assert not (tmp_path / "_plans/fixture.json").exists()


def test_plan_record_rejects_conflicting_identity(tmp_path: Path) -> None:
    """An existing summary cannot silently change its recorded execution counts."""
    store = ObjectStore(str(tmp_path))
    plan: dict[str, Any] = {"plan_id": "fixture", "schema_version": 1,
                            "code_revision": "revision", "tasks": [], "catalogs": []}
    _record_plan(store, plan)
    plan["tasks"].append({"unit_id": "changed"})

    with pytest.raises(ValueError, match="Plan identity conflicts"):
        _record_plan(store, plan)
