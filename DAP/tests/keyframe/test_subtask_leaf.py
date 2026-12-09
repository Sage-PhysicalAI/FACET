"""Leaf aggregation preserves episode identities, holes and interval bounds."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.keyframe.subtasks import SCHEMA, SUBTASK_PATH, merge_subtasks
from dap.execution.grouping import publication_groups, ready_receipts


def test_leaf_merge_sorts_episodes_and_preserves_sparse_intervals(tmp_path: Path) -> None:
    """Episode IDs above 1000 still belong to the same leaf file."""
    rows = [
        {'episode_index': 0, 'subtask_index': 0, 'label': 'lift', 'start_frame': 0, 'end_frame': 2},
        {'episode_index': 0, 'subtask_index': 1, 'label': 'place', 'start_frame': 4, 'end_frame': 6},
        {'episode_index': 1001, 'subtask_index': 0, 'label': 'turn', 'start_frame': 1, 'end_frame': 3},
    ]
    first, last = tmp_path / 'first.parquet', tmp_path / 'last.parquet'
    pq.write_table(pa.Table.from_pylist(rows[:2], schema=SCHEMA), first)
    pq.write_table(pa.Table.from_pylist(rows[2:], schema=SCHEMA), last)
    target = tmp_path / SUBTASK_PATH
    merge_subtasks([(last, 1001, 3), (first, 0, 6)], target)
    table = pq.read_table(target)
    assert table.to_pylist() == pa.Table.from_pylist(rows, schema=SCHEMA).to_pylist()
    assert target.name == 'file-000.parquet'


@pytest.mark.parametrize('case', ['empty', 'duplicate', 'wrong_episode', 'overlap'])
def test_leaf_merge_rejects_invalid_parts(tmp_path: Path, case: str) -> None:
    """Invalid or duplicated episode parts cannot silently overwrite labels."""
    rows = [{'episode_index': 0, 'subtask_index': 0, 'label': 'lift', 'start_frame': 0, 'end_frame': 3}]
    if case == 'overlap':
        rows.append({'episode_index': 0, 'subtask_index': 1, 'label': 'place', 'start_frame': 2, 'end_frame': 4})
    part = tmp_path / 'part.parquet'
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), part)
    parts = [(part, 1 if case == 'wrong_episode' else 0, 4)]
    if case == 'duplicate':
        parts *= 2
    if case == 'empty':
        parts = []
    with pytest.raises(ValueError):
        merge_subtasks(parts, tmp_path / SUBTASK_PATH)
    assert not (tmp_path / SUBTASK_PATH).exists()


def test_flora_publication_waits_only_for_selected_units_in_each_leaf() -> None:
    """Distinct leaves publish independently, regardless of source data chunks."""
    tasks = [dict(unit_id=unit, dataset_key=leaf, node='keyframe', params={})
             for unit, leaf in [('a0', 'A'), ('a1001', 'A'), ('b0', 'B')]]
    groups = publication_groups(tasks)
    assert groups == [['a0', 'a1001'], ['b0']]
    receipts = [{'unit_id': 'a0'}, {'unit_id': 'b0'}]
    assert ready_receipts({'publication_groups': groups}, receipts) == [{'unit_id': 'b0'}]
    receipts.append({'unit_id': 'a1001'})
    assert ready_receipts({'publication_groups': groups}, receipts) == receipts
