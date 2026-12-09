"""Selected Edge/flow episodes keep source identity and compact output timestamps."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.media.selection import video_frame_mapping
from dap.media.video import probe
from dap.outputs.assembly import assemble_catalog
from dap.registry import NODES
from tests.dap.test_parquet_assembly import accept_parts


@pytest.mark.parametrize("pipeline", ["edge", "optical_flow"])
@pytest.mark.parametrize("episode", [0, 1])
def test_single_episode_encodes_and_publishes_selected_frames(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path, pipeline: str, episode: int,
) -> None:
    """Real decoding, codecs, mapping, and publication omit unselected episodes."""
    run_config["nodes"][0].update(type=pipeline, params={**NODES[pipeline].defaults,
        **{key: "fixture" for key in NODES[pipeline].required}})
    run_config["selection"].update(episodes=[episode], shard_policy="strict")
    plan = build_plan(run_config)
    task = plan["tasks"][0]
    assert [ep["episode_index"] for ep in task["episodes"]] == [0, 1]
    observed: list[float] = []
    if pipeline == "edge":
        from dap.annotations.edge.annotator import EdgeAnnotator

        def prepare(images: list[np.ndarray]) -> list[np.ndarray]:
            """Observe real selected source pixels without changing preprocessing."""
            observed.extend(float(image.mean()) for image in images)
            return images

        annotator = EdgeAnnotator()
        annotator.args = SimpleNamespace(**NODES["edge"].defaults)
        annotator.args.encoder_threads = 1
        annotator.args.prefetch_frames = 2
        annotator.backend = SimpleNamespace(prepare_batch=prepare,
            enqueue_prepared=lambda images: SimpleNamespace(result=lambda: [np.zeros(image.shape[:2], np.uint8) for image in images], prediction_seconds=0.),
            synchronize=lambda: None)
    else:
        from dap.annotations.optical_flow.annotator import OpticalFlowAnnotator

        def predict(sequence: list[np.ndarray]) -> np.ndarray:
            """Observe the correct within-episode pairs and return a known field."""
            observed.extend(float(image.mean()) for image in sequence)
            return np.ones((len(sequence) - 1, *sequence[0].shape[:2], 2), np.float32)

        annotator = OpticalFlowAnnotator()
        annotator.params = {**NODES["optical_flow"].defaults, "batch_size": 8}
        annotator.backend = SimpleNamespace(predict=predict)
    output = tmp_path / "selected"
    artifacts = annotator.annotate({**task, "local_source": str(lerobot_root)}, ArtifactWriter(output))
    assert probe(output / artifacts[0]["path"])["frames"] == 6
    assert len(observed) == 6
    assert all(value < 60 for value in observed[:3])
    assert all(value > 180 for value in observed[3:])
    report = json.loads((output / artifacts[1]["path"]).read_text())
    mapping = report["frame_mapping"][0]
    assert mapping["source_start"] == 0
    assert mapping["output_start"] == 0
    assert mapping["output_stop"] == 3
    if pipeline == "optical_flow":
        from tests.flow_helpers import read_visualization_video

        decoded = read_visualization_video(output / artifacts[0]["path"])
        height, width, _ = task["info"]["features"][task["camera"]]["shape"]
        assert decoded.shape == (6, height, width, 3)
        assert decoded[0].max() <= 3
        assert decoded[3].max() <= 3
        assert decoded[[1, 2, 4, 5]].max() > 3
    accept_parts(run_config, task, artifacts, output)
    assemble_catalog(run_config, plan["catalogs"][0])
    public = Path(run_config["output"]["root_uri"])
    logical = artifacts[0]["logical_path"]
    assert probe(public / logical)["frames"] == 6
    table = pq.ParquetFile(public / pipeline / "task/schema=one/meta/episodes/chunk-000/file-000.parquet").read()
    feature = task["camera"] if pipeline == "edge" else task["camera"].replace(".images.", ".optical_flow.", 1)
    assert table[f"videos/{feature}/from_timestamp"].to_pylist() == [0., .3]
    assert table[f"videos/{feature}/to_timestamp"].to_pylist() == [.3, .6]
    assert table["dataset_from_index"].to_pylist() == [0, 3]
    # Selecting another episode in the same file has identical physical work.
    original = (public / logical).read_bytes()
    run_config["selection"]["episodes"] = [1 - episode]
    other = build_plan(run_config)
    other_task = other["tasks"][0]
    assert other_task["unit_id"] == task["unit_id"]
    assemble_catalog(run_config, other["catalogs"][0])
    assert (public / logical).read_bytes() == original


@pytest.mark.parametrize("ranges", [[], [(2, 1)], [(-1, 2)], [(1, 4), (3, 5)]])
def test_invalid_frame_mapping_is_rejected(ranges: list[tuple[int, int]]) -> None:
    """Empty, reversed, negative, and overlapping spans cannot claim success."""
    episodes = [{"episode_index": index, "videos": {"camera": [
        {"path": "file.mp4", "start": start, "stop": stop, "episode_start": 0}]}}
        for index, (start, stop) in enumerate(ranges)]
    with pytest.raises(ValueError, match="selection"):
        video_frame_mapping(episodes, "camera", "file.mp4")
