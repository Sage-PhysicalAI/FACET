import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


# Prefer an explicit manifest and retain the legacy filename as a fallback.
def _resolve_manifest() -> Path:
    configured = os.environ.get("DFP_SMOKE_MANIFEST")
    if configured:
        return Path(configured)
    data_root = Path(os.environ.get("DFP_DATA_ROOT", "datasets"))
    candidates = [
        data_root / "dfp_sample_manifest.json",
        data_root / "dpp_sample_manifest.json",
    ]
    return next((path for path in candidates if path.exists()), candidates[0])


MANIFEST = _resolve_manifest()


@pytest.mark.skipif(not MANIFEST.exists(), reason="sample dataset not downloaded")
def test_full_run_on_real_dataset(tmp_path):
    from dfp.cli import main

    dataset_root = Path(json.loads(MANIFEST.read_text())["path"])
    assert (dataset_root / "meta" / "info.json").exists()
    run_yaml = Path("configs/runs/20260721_so101.yaml").resolve()
    output_root = tmp_path / "out"
    # Single machine, single shard: --output writes the final result directly,
    # no separate aggregate step.
    overrides = [f"dataset.root_uri={dataset_root}"]
    assert (
        main(
            ["run", "--config", str(run_yaml), "--output", str(output_root)] + overrides
        )
        == 0
    )
    ds_dirs = [d for d in output_root.iterdir() if d.is_dir()]
    assert len(ds_dirs) == 1
    rows = [
        json.loads(l) for l in (ds_dirs[0] / "episodes.jsonl").read_text().splitlines()
    ]
    assert rows and all(r["status"] in ("kept", "filtered", "failed") for r in rows)
    # Every metadata episode produces exactly one output row.
    import pyarrow.parquet as pq

    meta_rows = sum(
        pq.read_metadata(p).num_rows
        for p in (dataset_root / "meta" / "episodes").rglob("*.parquet")
    )
    assert len(rows) == meta_rows
