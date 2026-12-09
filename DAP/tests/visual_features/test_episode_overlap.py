"""Check episode overlap without changing sampling or feature serialization."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

from dap.contracts import ArtifactWriter
from tests.feature_helpers import ClipFixture, FeatureFixture, feature_layout, feature_work


def read_parts(output: ArtifactWriter, artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read real serialized rows in artifact order."""
    return [row for artifact in artifacts
            for row in pq.ParquetFile(output.root / artifact['path']).read().to_pylist()]


@pytest.mark.parametrize('fixture_type', [FeatureFixture, ClipFixture])
@pytest.mark.parametrize('limit', [1, 2, 4])
def test_episode_overlap_preserves_rows_and_serializes_model(
    lerobot_root: Path, tmp_path: Path, fixture_type: type[FeatureFixture], limit: int,
) -> None:
    """Parallel preparation retains source identities and exact deterministic values."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    annotator = fixture_type()
    annotator.setup({'sample_fps': 10, 'sample_all_frames': False, 'batch_size': 1,
                     'rows_per_part': 1, 'prefetch_batches': 1})
    baseline = ArtifactWriter(tmp_path / 'baseline')
    expected = read_parts(baseline, annotator.annotate(work, baseline))
    prepare_barrier = threading.Barrier(limit)
    model_entry = threading.Lock()
    original_prepare = annotator.prepare
    original_extract = annotator.extract_prepared
    local = threading.local()
    calls: list[int] = []

    def prepare(images: Any) -> Any:
        """Require every episode to prepare before any can finish."""
        if not getattr(local, 'entered', False):
            local.entered = True
            prepare_barrier.wait(timeout=10)
        return original_prepare(images)

    def extract(images: Any) -> Any:
        """Assert ownership of the shared model and feature/VQ result boundary."""
        assert annotator.inference_lock.locked()
        assert model_entry.acquire(blocking=False), 'shared model reentered'
        try:
            calls.append(threading.get_ident())
            return original_extract(images)
        finally:
            model_entry.release()

    def execute(index: int) -> list[dict[str, Any]]:
        """Give each admitted episode an independent output directory."""
        output = ArtifactWriter(tmp_path / f'attempt-{index}')
        return read_parts(output, annotator.annotate({**work, '_episode_overlap': True}, output))

    with patch.object(annotator, 'prepare', side_effect=prepare), patch.object(
        annotator, 'extract_prepared', side_effect=extract,
    ), ThreadPoolExecutor(max_workers=limit) as pool:
        results = list(pool.map(execute, range(limit)))
    assert results == [expected] * limit
    assert len(calls) == 3 * limit
    annotator.close()


@pytest.mark.parametrize('fixture_type', [FeatureFixture, ClipFixture])
def test_model_failure_releases_lock_and_keeps_peer_output(
    lerobot_root: Path, tmp_path: Path, fixture_type: type[FeatureFixture],
) -> None:
    """A failed request cannot strand the model lock or erase another output."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    annotator = fixture_type()
    annotator.setup({'sample_fps': 10, 'batch_size': 1, 'rows_per_part': 1,
                     'prefetch_batches': 1})
    failed = ArtifactWriter(tmp_path / 'failed')
    with patch.object(annotator, 'extract_prepared', side_effect=RuntimeError('model failed')):
        with pytest.raises(RuntimeError, match='model failed'):
            annotator.annotate({**work, '_episode_overlap': True}, failed)
    assert not annotator.inference_lock.locked()
    assert not list(failed.root.rglob('*.parquet'))
    peer = ArtifactWriter(tmp_path / 'peer')
    assert len(read_parts(peer, annotator.annotate({**work, '_episode_overlap': True}, peer))) == 3
    annotator.close()
