"""Verify depth-aligned flow provenance through real annotation and publication."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.flow_helpers import read_visualization_video
from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.outputs.assembly import assemble_catalog
from dap.registry import NODES
from tests.dap.fake_models import FlowFixture
from tests.dap.test_parquet_assembly import accept_parts


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("crf", [23, 30])
def test_flow_grid_annotation_and_publication(run_config: dict[str, Any], lerobot_root: Path,
                                             tmp_path: Path, selected: bool, crf: int) -> None:
    """Publish valid grid metadata and retain compact selected-episode source mapping."""
    run_config["nodes"][0]["params"]["crf"] = crf
    if selected:
        run_config["selection"]["episodes"] = [1]
    plan = build_plan(run_config)
    task = plan["tasks"][0]
    annotator = FlowFixture()
    annotator.setup(task["params"])
    root = tmp_path / "artifacts"
    artifacts = annotator.annotate({**task, "local_source": str(lerobot_root)}, ArtifactWriter(root))
    report = json.loads((root / artifacts[1]["path"]).read_text())
    assert NODES["optical_flow"].schema_version == "1"
    assert artifacts[0]["metadata"]["schema_version"] == report["schema_version"] == 1
    assert report["feature"]["info"]["video.crf"] == crf
    assert report["feature"]["shape"] == [24, 32, 3]
    assert report["feature"]["info"]["flow.scale_x"] == 32 / 504
    assert report["feature"]["info"]["flow.scale_y"] == 24 / 378
    assert report["frame_mapping"][0]["source_start"] == 0
    decoded = read_visualization_video(root / artifacts[0]["path"])
    assert decoded.shape == (6, 24, 32, 3)
    assert decoded[0].max() <= 3
    assert decoded[1].max() > 3
    accept_parts(run_config, task, artifacts, root)
    for index, remaining in enumerate(plan["tasks"][1:]):
        segment = tmp_path / f"remaining-{index}"
        parts = annotator.annotate({**remaining, "local_source": str(lerobot_root)}, ArtifactWriter(segment))
        accept_parts(run_config, remaining, parts, segment)
    assemble_catalog(run_config, plan["catalogs"][0])
    public = Path(run_config["output"]["root_uri"]) / "optical_flow/task/schema=one"
    info = json.loads((public / "meta/info.json").read_text())
    feature = info["features"]["observation.optical_flow.top"]
    assert feature == report["feature"]
    assert info["annotation"]["schema_version"] == 1
    assert info["annotation"]["settings"]["encoding"]["format"] == "flow_visualization"
