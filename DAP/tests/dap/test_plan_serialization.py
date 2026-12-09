"""Compact plan size, integrity, and unchanged worker payloads."""

import copy
import json
from typing import Any
from pathlib import Path
from unittest.mock import patch

import pytest

from dap.cli import main
from dap.contracts import canonical_json, fingerprint
from dap.execution.plan import build_plan
from dap.execution.serialization import compact_plan, expand_plan


def test_compact_plan_preserves_real_task_contract(run_config: dict[str, Any]) -> None:
    """Pinned source versions and temporal mappings survive a JSON round trip."""
    original = build_plan(run_config)
    frozen = compact_plan(original)
    restored = expand_plan(json.loads(canonical_json(frozen)))

    assert restored["tasks"] == original["tasks"]
    assert restored["catalogs"] == original["catalogs"]
    assert restored["config"] == original["config"]
    assert restored["schema_version"] == 1
    assert restored["plan_id"] == frozen["plan_id"]


def test_repeated_metadata_is_stored_once(run_config: dict[str, Any]) -> None:
    """Equal independently allocated metadata shrinks on disk and shares in memory."""
    original = build_plan(run_config)
    task = original["tasks"][0]
    task["info"]["fixture_metadata"] = "x" * 10000
    original["tasks"] = [copy.deepcopy(task) for _ in range(100)]
    for index, item in enumerate(original["tasks"]):
        item["unit_id"] = str(index)
    original["selection_index_id"] = "pinned-selection"

    frozen = compact_plan(original)
    restored = expand_plan(json.loads(canonical_json(frozen)))

    assert len(canonical_json(frozen)) < len(canonical_json(original)) / 10
    assert len(frozen["shared"]["info"]) == 1
    assert len(frozen["shared"]["episodes"]) == len(original["catalogs"][0]["layout"]["episodes"])
    assert restored["tasks"] == original["tasks"]
    assert restored["selection_index_id"] == "pinned-selection"
    assert restored["tasks"][0]["info"] is restored["tasks"][1]["info"]
    assert restored["tasks"][0]["episodes"][0] is restored["tasks"][1]["episodes"][0]


def test_plan_checksum_covers_shared_metadata(run_config: dict[str, Any]) -> None:
    """Changing a pinned file version invalidates the frozen plan."""
    frozen = compact_plan(build_plan(run_config))
    frozen["shared"]["files"][0]["etag"] = "changed"
    with pytest.raises(ValueError, match="checksum mismatch"):
        expand_plan(frozen)


@pytest.mark.parametrize("index", [-1, True, 100000, "0"])
def test_invalid_shared_reference_is_rejected(run_config: dict[str, Any], index: object) -> None:
    """Even a correctly checksummed file cannot use invalid table indices."""
    frozen = compact_plan(build_plan(run_config))
    frozen["tasks"][0]["info"] = index
    frozen["plan_id"] = fingerprint({key: value for key, value in frozen.items() if key != "plan_id"})
    with pytest.raises(ValueError, match="Invalid plan reference"):
        expand_plan(frozen)


def test_uncompacted_plan_is_rejected(run_config: dict[str, Any]) -> None:
    """A plan without its shared tables cannot execute; run `dap plan` to write a frozen plan."""
    with pytest.raises(ValueError, match="Invalid execution plan shared tables"):
        expand_plan(build_plan(run_config))


def test_cli_writes_compact_plan_and_executes_expanded_payload(run_yaml: Path, tmp_path: Path) -> None:
    """Both CLI stages agree on the compact checksum and the worker contract."""
    path = tmp_path / "frozen.json"
    assert main(["plan", str(run_yaml), "--output", str(path)]) == 0
    frozen = json.loads(path.read_bytes())
    assert frozen["schema_version"] == 1
    with patch("dap.execution.runner.run_plan", return_value={"computed": 1}) as execute:
        assert main(["run", "--plan", str(path)]) == 0
    assert execute.call_args.args[0] == expand_plan(frozen)


@pytest.mark.parametrize("tables", [None, {}, {"info": []},
    {"info": [0], "params": [], "episodes": [], "files": []}])
def test_malformed_shared_tables_are_rejected(run_config: dict[str, Any], tables: object) -> None:
    """A checksummed external file still needs valid table types and names."""
    frozen = compact_plan(build_plan(run_config))
    frozen["shared"] = tables
    frozen["plan_id"] = fingerprint({key: value for key, value in frozen.items() if key != "plan_id"})
    with pytest.raises(ValueError, match="Invalid execution plan shared tables"):
        expand_plan(frozen)
