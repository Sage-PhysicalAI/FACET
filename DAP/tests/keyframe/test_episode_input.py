"""Keyframe-specific state adaptation uses precomputed source mappings."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.keyframe.episode import EpisodeInput
from tests.feature_helpers import feature_layout, feature_work


def test_planned_episode_does_not_rediscover_metadata(lerobot_root: Path) -> None:
    """An episode uses physical offsets from work even after metadata staging is removed."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    (lerobot_root / "meta/info.json").unlink()
    (lerobot_root / "meta/episodes/chunk-000/file-000.parquet").unlink()
    source = EpisodeInput.from_work(work)
    assert source.instruction == "move cup"
    assert source.states("observation.state") == [None] * 3
    with source.frame_source(None) as frames:
        assert len(frames) == 3
        assert frames[0].mean() > 180


@pytest.mark.parametrize("invalid", ["timestamp", "task_index", "index"])
def test_keyframe_retains_alignment_and_time_checks(lerobot_root: Path, invalid: str) -> None:
    """Shared row checks and keyframe semantic checks still reject malformed input."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    source = EpisodeInput.from_work(work)
    path = lerobot_root / work["episodes"][0]["data_spans"][0]["path"]
    table = pq.ParquetFile(path).read()
    values = table[invalid].to_pylist()
    values[3] = 99
    table = table.set_column(table.schema.get_field_index(invalid), invalid, pa.array(values, type=table[invalid].type))
    pq.write_table(table, path)
    with pytest.raises(ValueError):
        source.states("observation.state")
