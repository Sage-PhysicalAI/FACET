"""Real feature planning, serialization and failure boundaries without model weights."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
from loguru import logger

from dap.contracts import ArtifactWriter, fingerprint
from dap.annotations.dinov2.config import validate_dinov2_input_size
from dap.annotations.visual_features.decoder import decode_plan
from dap.annotations.visual_features.planning import build_work_plans
from dap.annotations.visual_features.qc import validate_output_file
from dap.annotations.visual_features.storage.batches import build_frames_batch, build_feature_batches
from dap.annotations.visual_features.storage.writer import FeaturePartWriter
from tests.feature_helpers import FeatureFixture, ClipFixture, feature_layout, feature_work


@pytest.mark.parametrize("sample_fps,indices", [(2, [3]), (10, [3, 4, 5])])
def test_work_sampling_preserves_ids_and_video_offset(
    lerobot_root: Path, sample_fps: int, indices: list[int],
) -> None:
    """Controller mappings retain physical offset and work without layout metadata files."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    dataset_id = "ds_" + fingerprint(work["dataset_uri"])[:32]
    (lerobot_root / "meta/info.json").unlink()
    (lerobot_root / "meta/episodes/chunk-000/file-000.parquet").unlink()
    plans = build_work_plans(work, dataset_id=dataset_id, sample_fps=sample_fps)
    assert [request.context.index for request in plans[0].requests] == indices
    frames = list(decode_plan(plans[0]))
    assert [frame.video_frame_index for frame in frames] == indices
    assert frames[0].rgb.mean() > 180
    assert frames[0].actual_source_timestamp_us == 300000
    assert frames[0].actual_timestamp_us == 0


@pytest.mark.parametrize("source_fps", [10, 30, 60])
def test_all_frame_planning_preserves_every_source_row(
    lerobot_root: Path, source_fps: int,
) -> None:
    """Full coverage bypasses the sampling grid for different source rates."""
    import pyarrow as pa

    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    work["info"]["fps"] = source_fps
    data_path = lerobot_root / work["episodes"][0]["data_spans"][0]["path"]
    table = pq.read_table(data_path)
    timestamps = pa.array([index / source_fps for index in table.column("frame_index").to_pylist()],
                          type=table.schema.field("timestamp").type)
    table = table.set_column(table.schema.get_field_index("timestamp"), table.schema.field("timestamp"), timestamps)
    pq.write_table(table, data_path)

    sampled = build_work_plans(work, dataset_id="fixture", sample_fps=2)
    full = build_work_plans(work, dataset_id="fixture", sample_fps=2, sample_all_frames=True)

    assert len(sampled[0].requests) == 1
    assert [request.context.index for request in full[0].requests] == [3, 4, 5]
    assert [request.context.frame_index for request in full[0].requests] == [0, 1, 2]
    assert [request.context.timestamp for request in full[0].requests] == pytest.approx(
        [0, 1 / source_fps, 2 / source_fps])


@pytest.mark.parametrize("node,sample_fps,sample_all_frames", [
    (FeatureFixture, 10, False), (ClipFixture, 10, False), (FeatureFixture, 2, True),
])
def test_annotator_writes_only_checked_parts(
    lerobot_root: Path, tmp_path: Path, node: type[FeatureFixture],
    sample_fps: int, sample_all_frames: bool,
) -> None:
    """Three batches remain three immutable parts with one logical destination."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    annotator = node()
    annotator.setup({"sample_fps": sample_fps, "sample_all_frames": sample_all_frames,
                     "batch_size": 1, "rows_per_part": 1, "prefetch_batches": 1})
    output = ArtifactWriter(tmp_path / "attempt")
    with patch("dap.annotations.visual_features.stages.logger.info", wraps=logger.info) as logged:
        artifacts = annotator.annotate(work, output)
    diagnostics = "\n".join(call.args[0].format(*call.args[1:]) for call in logged.call_args_list)
    for field in ("decode=", "preprocess=", "inference_and_batch=", "write_and_qc=", "stages overlap"):
        assert field in diagnostics
    assert len(artifacts) == 3
    assert len({artifact["logical_path"] for artifact in artifacts}) == 1
    assert not list(output.root.rglob("info.json"))
    assert sorted(path.relative_to(output.root).as_posix() for path in output.root.rglob("*.parquet")) == [item["path"] for item in artifacts]
    tables = [pq.ParquetFile(output.root / item["path"]).read() for item in artifacts]
    assert [table["index"][0].as_py() for table in tables] == [3, 4, 5]
    for item in artifacts:
        assert item["metadata"]["info"]["model"]["model_revision"] == "fixture-v1"
        assert item["metadata"]["dense"] is False


@pytest.mark.parametrize("failure", ["duplicate", "model_change", "zero_features", "existing_file"])
def test_part_failure_cleanup_and_nonoverwrite(lerobot_root: Path, tmp_path: Path, failure: str) -> None:
    """Reject invalid inference/overlap while preserving unrelated attempt files."""
    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    plan = build_work_plans(work, dataset_id="ds_fixture", sample_fps=10)[0]
    frames = list(decode_plan(plan))
    extractor = FeatureFixture()
    features = extractor.extract_prepared([frame.rgb for frame in frames])
    first = build_feature_batches(build_frames_batch(frames[:1], pipeline_name="dinov2"), features[:1])
    output = ArtifactWriter(tmp_path / "attempt")
    writer = FeaturePartWriter(output, pipeline_name="dinov2", dataset_id="ds_fixture",
                               validate_file=partial(validate_output_file, pipeline_name="dinov2",
                                                     validate_input_size=validate_dinov2_input_size))
    marker = output.path("keep.txt")
    marker.write_text("keep")
    if failure == "existing_file":
        occupied = output.path("parts/part-000000.parquet")
        occupied.write_bytes(b"keep original")
        with pytest.raises(FileExistsError):
            writer.write_part(first)
    else:
        writer.write_part(first)
        second = features[1]
        if failure == "model_change":
            second = replace(second, model_revision="different")
        elif failure == "zero_features":
            second = replace(second, global_feature=second.global_feature * 0)
        batch = first if failure == "duplicate" else build_feature_batches(
            build_frames_batch(frames[1:2], pipeline_name="dinov2"), [second])
        with pytest.raises(ValueError, match={"duplicate": "duplicate", "model_change": "layout changed", "zero_features": "all-zero"}[failure]):
            writer.write_part(batch)
    writer.abort()
    assert marker.read_text() == "keep"
    if failure == "existing_file":
        assert occupied.read_bytes() == b"keep original"
    else:
        assert not list(output.root.rglob("*.parquet"))


def test_feature_index_precision_is_rejected_before_inference(lerobot_root: Path) -> None:
    """Fixed FP32 feature serialization must not silently narrow FP64 source timestamps."""
    import pyarrow as pa

    work = feature_work(lerobot_root, feature_layout(lerobot_root))
    path = lerobot_root / work["episodes"][0]["data_spans"][0]["path"]
    table = pq.ParquetFile(path).read()
    pq.write_table(table.set_column(0, "timestamp", table["timestamp"].cast(pa.float64())), path)
    with pytest.raises(ValueError, match="timestamp index must use Arrow type"):
        build_work_plans(work, dataset_id="ds_fixture", sample_fps=10)


@pytest.mark.parametrize("pipeline,class_name,revision_key", [
    ("dinov2", "Dinov2FeatureExtractor", "revision"),
    ("clip", "ClipFeatureExtractor", "model_revision"),
])
def test_setup_loads_flat_model_module_with_pinned_assets(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, class_name: str, revision_key: str,
) -> None:
    """Renamed modules retain backend constructor contracts and assigned logical GPU."""
    import importlib
    import sys
    from types import SimpleNamespace
    from dap.registry import NODES

    calls = []

    def extractor(**kwargs: object) -> object:
        """Capture only the model constructor; setup itself remains production code."""
        calls.append(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, f"dap.annotations.{pipeline}.model", SimpleNamespace(**{class_name: extractor}))
    module, name = NODES[pipeline].implementation.split(":")
    node = getattr(importlib.import_module(module), name)()
    params = {**NODES[pipeline].defaults, "model": "fixture-model", "patch_vq_model": "fixture-vq", "model_revision": "model-pin", "patch_vq_revision": "vq-pin"}
    node.setup(params)
    assert calls == [{"model_id": params["model"], "input_size": params["input_size"],
                      "patch_vq_model_id": params["patch_vq_model"], "patch_vq_revision": "vq-pin",
                      "device": "cuda:0", revision_key: "model-pin"}]
    node.close()
    assert node.extractor is None
