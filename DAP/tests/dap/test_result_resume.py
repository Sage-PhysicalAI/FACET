"""Local execution state and source-pinned episode recovery configuration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dap.config import resolve_run
from dap.contracts import canonical_json
from dap.execution.plan import build_plan, output_store, result_store
from dap.execution.serialization import compact_plan


@pytest.mark.parametrize('key', ['state_backend', 'layout_version', 'update_mode', 'publication', 'resume_policy'])
def test_single_behaviour_output_options_are_rejected(run_yaml: Path, key: str) -> None:
    """Options whose only supported value was the default are no longer accepted."""
    run = yaml.safe_load(run_yaml.read_text())
    run['output'][key] = 'anything'
    run_yaml.write_text(yaml.safe_dump(run))
    with pytest.raises(ValueError, match=key):
        resolve_run(run_yaml)


def test_result_plan_contains_only_selected_mappings(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Selected episodes keep source indices without retaining large statistics."""
    run_config['selection']['episodes'] = [1]
    metadata = lerobot_root / 'meta/episodes/chunk-000/file-000.parquet'
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        row['stats/action/mean'] = list(range(1000))
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    plan = build_plan(run_config)
    assert len(plan['tasks']) == 1
    assert [episode['episode_index'] for episode in plan['catalogs'][0]['layout']['episodes']] == [0, 1]
    assert b'"stats/' not in canonical_json(compact_plan(plan))
    assert plan['tasks'][0]['episodes'][1]['first_index'] == 3
    assert output_store(run_config).root is not None
    assert output_store(run_config).uri != result_store(run_config).uri


def test_metadata_version_changes_task_identity(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Updated task vocabulary changes task identity even if media is unchanged."""
    path = lerobot_root / 'meta/tasks.parquet'
    pq.write_table(pa.table({'task_index': [0], 'task': ['move cup']}), path)
    before = build_plan(run_config)['tasks'][0]['unit_id']
    pq.write_table(pa.table({'task_index': [0], 'task': ['move plate']}), path)
    assert build_plan(run_config)['tasks'][0]['unit_id'] != before


def test_progress_cli_uses_frozen_selection(run_config: dict[str, Any], tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    """Progress checks formal results without rediscovering source datasets."""
    from dap.cli import main

    plan = build_plan(run_config)
    path = tmp_path / 'plan.json'
    path.write_bytes(canonical_json(compact_plan(plan)))
    assert main(['progress', '--plan', str(path)]) == 0
    progress = json.loads(capsys.readouterr().out)
    assert progress['total_episodes'] == 2
    assert progress['completed_episodes'] == 0
    assert progress['pending_inference'] == 1
