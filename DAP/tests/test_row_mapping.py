"""Datasets whose data rows repeat or skip physical video frames declare a row mapping."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.execution.plan import build_plan
from dap.media.row_mapping import row_mapping, usable_frames, validate_row_mapping
from dap.outputs.assembly import assemble_catalog
from dap.storage.objects import ObjectStore
from tests.dap.test_instance_files import configure, worker
from tests.feature_helpers import feature_layout

VERSION = "row-mapping-v1"
# The adapter reads the declared names; both vocabularies describe the same files.
NAMINGS = {"dotted": ("source.timestamp", "source_timestamp_ns"),
           "plain": ("source_timestamp", "source_timestamp_nanosecond")}


def declaration(row_timestamp: str, sidecar_timestamp: str) -> dict[str, Any]:
    """Describe how data rows and per-video sidecars refer to physical frames."""
    return {"version": VERSION,
            "row": {"timestamp": row_timestamp, "frame_index": "source_frame_index",
                    "valid": ["valid_frame", "valid_video_frame"]},
            "sidecar": {"timestamp": sidecar_timestamp, "frame_index": "video_frame_index",
                        "status": "mapping_status", "confirmed": "confirmed_by_rule",
                        "fallback": {"status": "accepted_error_prior_audit",
                                     "frame_index": "candidate_source_frame_index"}}}


def resample(config: dict[str, Any], root: Path, naming: str = "dotted") -> dict[str, Any]:
    """Turn two three-frame episodes into four rows each that repeat and skip frames."""
    result = configure(config, root)
    result["source"]["row_mapping"] = resample_source(config, root, naming)
    return result


def resample_source(config: dict[str, Any], root: Path, naming: str = "dotted") -> dict[str, Any]:
    """Rewrite the source rows and sidecars; return the matching declaration."""
    row_timestamp, sidecar_timestamp = NAMINGS[naming]
    mapping = declaration(row_timestamp, sidecar_timestamp)
    source = root / "data/chunk-000/file-003.parquet"
    original = pq.read_table(source)
    table = original.take([0, 0, 1, 2, 3, 4, 4, 5])
    for name, values in {"index": list(range(8)), "frame_index": [0, 1, 2, 3] * 2,
                         "timestamp": [0., .1, .2, .3] * 2}.items():
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=original[name].type))
    table = table.append_column(row_timestamp, pa.array([100, 100, 200, 300, 400, 500, 500, 600], type=pa.int64()))
    table = table.append_column("source_frame_index", pa.array([0, 0, 1, 2, 0, 1, 1, 2], type=pa.int64()))
    table = table.append_column("valid_frame", pa.array([True, True, False, True] * 2))
    table = table.append_column("valid_video_frame", pa.array([True] * 8))
    pq.write_table(table.replace_schema_metadata({b"sync_version": VERSION.encode()}), source)
    metadata = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(metadata).to_pylist()
    for episode, row in enumerate(rows):
        row.update(length=4, dataset_from_index=episode * 4, dataset_to_index=episode * 4 + 4)
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    for video in (root / "videos").rglob("*.mp4"):
        reference = ObjectStore(str(root)).stat(video.relative_to(root).as_posix())
        sidecar = pa.table({"episode_index": [0] * 3 + [1] * 3, "video_frame_index": list(range(6)),
                            sidecar_timestamp: [100, 200, 300, 400, 500, 600],
                            "mapping_status": ["confirmed_by_rule"] * 6})
        sidecar = sidecar.replace_schema_metadata({
            b"version": VERSION.encode(),
            b"output_identity": json.dumps({"etag": reference.etag, "size": reference.size}).encode()})
        pq.write_table(sidecar, video.with_suffix(".parquet"))
    return mapping


def feature_config(config: dict[str, Any], root: Path, node: str, naming: str = "dotted",
                   selected: int = 0) -> dict[str, Any]:
    """Select one camera of one mapped episode for a feature node."""
    from dap.registry import NODES

    feature_layout(root)
    result = resample(config, root, naming)
    params = {**NODES[node].defaults, **{key: "fixture" for key in NODES[node].required}, "sample_fps": 10.0}
    result["nodes"][0].update(type=node, params=params)
    result["selection"].update(episodes=[selected], cameras=["observation.images.top"])
    return result


@pytest.mark.parametrize("mapping, message", [
    ({**declaration("t", "st"), "row": {"timestamp": "t"}}, "row_mapping.row requires exactly"),
    ({**declaration("t", "st"), "extra": 1}, "row_mapping requires exactly"),
    ({**declaration("t", "st"), "row": {**declaration("t", "st")["row"], "valid": "flag"}}, "row_mapping.row.valid must name source columns"),
    ({**declaration("t", "st"), "sidecar": {"timestamp": "st"}}, "row_mapping.sidecar requires"),
])
def test_declaration_must_be_complete(mapping: dict[str, Any], message: str) -> None:
    """Half-declared mappings are rejected while the configuration is resolved."""
    with pytest.raises(ValueError, match=message):
        validate_row_mapping(mapping)


@pytest.mark.parametrize("naming", sorted(NAMINGS))
def test_instance_projects_physical_masks_onto_rows(run_config: dict[str, Any], lerobot_root: Path,
                                                    naming: str) -> None:
    """Infer six physical images, publish eight rows and keep the declared columns."""
    config = resample(run_config, lerobot_root, naming)
    plan = build_plan(config)
    assert plan["catalogs"][0]["row_mapping"] == config["source"]["row_mapping"]
    for task in plan["tasks"]:
        assert task["row_mapping"] == config["source"]["row_mapping"]
        assert any(key.endswith(".parquet") and key.startswith("videos/") for key in task["files"])
        instance = worker(config, task)
        try:
            instance.execute(task)
        finally:
            instance.close()
    assemble_catalog(config, plan["catalogs"][0])
    source = pq.read_table(lerobot_root / "data/chunk-000/file-003.parquet")
    for namespace in ("instance_segmentation", "instance_segmentation_reid"):
        path = Path(config["output"]["root_uri"]) / namespace / "task/schema=one/data/chunk-000/file-003.parquet"
        result = pq.read_table(path)
        assert result.select(source.column_names).equals(source)
        assert result.schema.metadata[b"sync_version"] == VERSION.encode()
        for camera in ("top", "wrist"):
            values = result[f"observation.instance_segmentation.{camera}"].to_pylist()
            assert len(values) == 8
            assert values[0] == values[1]
            assert values[5] == values[6]
            assert all(row[0]["track_id"] == 1 for row in values)
    info = json.loads((Path(config["output"]["root_uri"]) / "instance_segmentation/task/schema=one/meta/info.json").read_text())
    assert info["annotation"]["row_mapping"] == VERSION
    assert info["annotation"]["validity"].startswith("payload retained on invalid rows")


def test_ambiguous_mapping_is_rejected(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """A valid row cannot arbitrarily select the first duplicate timestamp."""
    config = resample(run_config, lerobot_root)
    task = build_plan(config)["tasks"][0]
    path = (lerobot_root / task["episodes"][0]["videos"][task["camera"]][0]["path"]).with_suffix(".parquet")
    table = pq.read_table(path)
    table = table.set_column(2, "source_timestamp_ns", pa.array([100, 100, 300, 400, 500, 600]))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="missing or ambiguous"):
        row_mapping({**task, "local_source": str(lerobot_root)})


def test_undeclared_mapping_rejects_rows_that_differ_from_video_frames(
    run_config: dict[str, Any], lerobot_root: Path,
) -> None:
    """Unequal frame counts alone never select a mapping."""
    config = resample(run_config, lerobot_root)
    del config["source"]["row_mapping"]
    with pytest.raises(ValueError, match="declare source.row_mapping"):
        build_plan(config)


@pytest.mark.parametrize("invalid_column", ["valid_frame", "valid_video_frame"])
def test_invalid_rows_use_the_declared_fallback(run_config: dict[str, Any], lerobot_root: Path,
                                                invalid_column: str) -> None:
    """False validity never removes a physical input frame or its projected masks."""
    config = resample(run_config, lerobot_root)
    config["nodes"][0]["params"]["fixture_frame_scores"] = True
    source_path = lerobot_root / "data/chunk-000/file-003.parquet"
    table = pq.read_table(source_path)
    table = table.set_column(table.schema.get_field_index(invalid_column), invalid_column, pa.array([False] * 8))
    pq.write_table(table, source_path)
    for path in (lerobot_root / "videos").rglob("*.parquet"):
        sidecar = pq.read_table(path)
        sidecar = sidecar.set_column(2, "source_timestamp_ns", pa.array([None] * 6, type=pa.int64()))
        sidecar = sidecar.set_column(3, "mapping_status", pa.array(["accepted_error_prior_audit"] * 6))
        sidecar = sidecar.append_column("candidate_source_frame_index", pa.array([0, 1, 2] * 2))
        pq.write_table(sidecar, path)
    plan = build_plan(config)
    for task in plan["tasks"]:
        instance = worker(config, task)
        try:
            instance.execute(task)
        finally:
            instance.close()
    assemble_catalog(config, plan["catalogs"][0])
    expected_scores = [.25, .25, .5, .75, .25, .5, .5, .75]
    for namespace in ("instance_segmentation", "instance_segmentation_reid"):
        path = Path(config["output"]["root_uri"]) / namespace / "task/schema=one/data/chunk-000/file-003.parquet"
        result = pq.read_table(path)
        assert result[invalid_column].to_pylist() == [False] * 8
        for camera in ("top", "wrist"):
            records = result[f"observation.instance_segmentation.{camera}"].to_pylist()
            assert all(len(row) == 1 for row in records)
            assert [row[0]["score"] for row in records] == pytest.approx(expected_scores)


def test_fallback_never_serves_a_valid_row(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Candidate links are reserved for rows whose validity flags are not all true."""
    config = resample(run_config, lerobot_root)
    task = build_plan(config)["tasks"][0]
    path = (lerobot_root / task["episodes"][0]["videos"][task["camera"]][0]["path"]).with_suffix(".parquet")
    sidecar = pq.read_table(path)
    sidecar = sidecar.set_column(2, "source_timestamp_ns", pa.array([None] * 6, type=pa.int64()))
    sidecar = sidecar.set_column(3, "mapping_status", pa.array(["accepted_error_prior_audit"] * 6))
    sidecar = sidecar.append_column("candidate_source_frame_index", pa.array([0, 1, 2] * 2))
    pq.write_table(sidecar, path)
    with pytest.raises(ValueError, match="missing or ambiguous"):
        row_mapping({**task, "local_source": str(lerobot_root)})


@pytest.mark.parametrize("node", ["clip", "dinov2"])
@pytest.mark.parametrize("naming", sorted(NAMINGS))
@pytest.mark.parametrize("episode,indices,physical", [(0, [0, 2, 3], [0, 1, 2]), (1, [4, 5, 7], [3, 4, 5])])
def test_features_sample_physical_frames(run_config: dict[str, Any], lerobot_root: Path, node: str,
                                         naming: str, episode: int, indices: list[int],
                                         physical: list[int]) -> None:
    """Source validity does not remove mapped physical frames or duplicate requests."""
    from dap.annotations.visual_features.decoder import decode_plan
    from dap.annotations.visual_features.planning import build_work_plans

    config = feature_config(run_config, lerobot_root, node, naming, episode)
    task = build_plan(config)["tasks"][0]
    assert task["video_path"].removesuffix(".mp4") + ".parquet" in task["files"]
    plans = build_work_plans({**task, "local_source": str(lerobot_root)}, dataset_id="fixture", sample_fps=10)
    assert [request.context.index for request in plans[0].requests] == indices
    with patch("dap.annotations.visual_features.decoder._packet_timestamps",
               side_effect=AssertionError("A declared mapping must not scan video packets")):
        frames = list(decode_plan(plans[0], source_fps=task["info"]["fps"]))
    assert [frame.video_frame_index for frame in frames] == physical
    assert [frame.request.context.index for frame in frames] == indices


@pytest.mark.parametrize("node", ["clip", "dinov2"])
@pytest.mark.parametrize("is_all_invalid", [False, True])
def test_features_publish_valid_source_rows(run_config: dict[str, Any], lerobot_root: Path,
                                            node: str, is_all_invalid: bool) -> None:
    """Run real sampling, decoding, feature QC and sparse publication with a CPU model."""
    from dap.execution.resident import ResidentClient
    from dap.execution.worker import Worker

    config = feature_config(run_config, lerobot_root, node)
    config["nodes"][0]["params"]["input_size"] = 224
    if is_all_invalid:
        source_path = lerobot_root / "data/chunk-000/file-003.parquet"
        source = pq.ParquetFile(source_path).read()
        for name in ("valid_frame", "valid_video_frame"):
            source = source.set_column(source.schema.get_field_index(name), name, pa.array([False] * len(source)))
        pq.write_table(source, source_path)
    for camera in ("top", "wrist"):
        config["selection"].update(cameras=[f"observation.images.{camera}"])
        plan = build_plan(config)
        task = plan["tasks"][0]
        resident = Worker(config, config["nodes"][0])
        resident.resident = ResidentClient(config["environment"]["runtimes"]["cpu_fixture"],
                                           "tests.feature_helpers:" + ("ClipFixture" if node == "clip" else "FeatureFixture"),
                                           task["params"], 60)
        try:
            resident.execute(task)
            assemble_catalog(config, plan["catalogs"][0])
        finally:
            resident.close()
    path = Path(config["output"]["root_uri"]) / f"{node}/task/schema=one/data/chunk-000/file-003.parquet"
    table = pq.ParquetFile(path).read()
    assert table["index"].to_pylist() == [0, 2, 3]
    assert table["frame_index"].to_pylist() == [0, 2, 3]
    assert table["timestamp"].to_pylist() == pytest.approx([0, .2, .3])
    assert "valid_frame" not in table.column_names
    assert "valid_video_frame" not in table.column_names
    for camera in ("top", "wrist"):
        assert all(len(value) == 1 for value in table[f"observation.{node}.{camera}"].to_pylist())
    annotation = json.loads((path.parents[2] / "meta/info.json").read_text())["annotation"]
    assert annotation["row_mapping"] == VERSION
    assert "validity" not in annotation


@pytest.mark.parametrize("node", ["clip", "dinov2"])
@pytest.mark.parametrize("source_timestamp, message", [(999, "missing or ambiguous"), (300, "must be nonempty and ordered")])
def test_features_reject_unmapped_or_unordered_rows(run_config: dict[str, Any], lerobot_root: Path, node: str,
                                                    source_timestamp: int, message: str) -> None:
    """Including invalid source rows never permits guessing physical frame mappings."""
    from dap.annotations.visual_features.planning import build_work_plans

    config = feature_config(run_config, lerobot_root, node)
    path = lerobot_root / "data/chunk-000/file-003.parquet"
    table = pq.ParquetFile(path).read()
    timestamps = table["source.timestamp"].to_pylist()
    timestamps[0] = source_timestamp
    table = table.set_column(table.schema.get_field_index("source.timestamp"), "source.timestamp", pa.array(timestamps))
    pq.write_table(table, path)
    task = build_plan(config)["tasks"][0]
    with pytest.raises(ValueError, match=message):
        build_work_plans({**task, "local_source": str(lerobot_root)}, dataset_id="fixture", sample_fps=10)


def test_declared_version_must_match_the_source(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """A declaration names one source contract; other versions are never guessed."""
    from dap.annotations.visual_features.planning import build_work_plans

    config = feature_config(run_config, lerobot_root, "clip")
    path = lerobot_root / "data/chunk-000/file-003.parquet"
    pq.write_table(pq.ParquetFile(path).read().replace_schema_metadata({b"sync_version": b"row-mapping-v2"}), path)
    task = build_plan(config)["tasks"][0]
    with pytest.raises(ValueError, match="declared row-mapping version"):
        build_work_plans({**task, "local_source": str(lerobot_root)}, dataset_id="fixture", sample_fps=10)


@pytest.mark.parametrize("node", ["clip", "dinov2"])
def test_declared_mapping_pins_sidecars_even_for_equal_row_counts(
    run_config: dict[str, Any], lerobot_root: Path, node: str,
) -> None:
    """The declaration, not a heuristic over lengths, decides which inputs are pinned."""
    config = feature_config(run_config, lerobot_root, node)
    metadata = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        for camera in ("observation.images.top", "observation.images.wrist"):
            row[f"videos/{camera}/to_timestamp"] = row[f"videos/{camera}/from_timestamp"] + .4
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    for task in build_plan(config)["tasks"]:
        assert task["row_mapping"] == config["source"]["row_mapping"]
        assert any(key.startswith("videos/") and key.endswith(".parquet") for key in task["files"])


@pytest.fixture
def mapped_rows(tmp_path: Path) -> dict[str, Any]:
    """Create repeated, skipped and invalid rows with a nonzero video offset."""
    table = pa.table({"index": [10, 11, 12, 13, 14], "frame_index": list(range(5)),
                      "timestamp": [0., .1, .2, .3, .4], "episode_index": [2] * 5, "task_index": [0] * 5,
                      "source.timestamp": [1, 1, 3, 4, 4], "source_frame_index": [0, 0, 2, 3, 3],
                      "valid_frame": [True, True, False, True, True],
                      "valid_video_frame": [True] * 5}).replace_schema_metadata({b"sync_version": VERSION.encode()})
    pq.write_table(table, tmp_path / "data.parquet")
    sidecar = pa.table({"episode_index": [1, 1, 2, 2, 2, 2], "video_frame_index": list(range(6)),
                        "source_timestamp_ns": [5, 6, 1, 3, 4, 7], "mapping_status": ["confirmed_by_rule"] * 6}
                       ).replace_schema_metadata({b"version": VERSION.encode(),
                                                  b"output_identity": b'{"etag": "video", "size": 123}'})
    pq.write_table(sidecar, tmp_path / "head.parquet")
    return {"local_source": str(tmp_path), "camera": "observation.images.head", "row_mapping": declaration("source.timestamp", "source_timestamp_ns"),
            "files": {"head.mp4": {"etag": "video", "size": 123}},
            "episodes": [{"episode_index": 2, "data_spans": [{"path": "data.parquet", "start": 10, "stop": 15, "episode_start": 0}],
                          "videos": {"observation.images.head": [{"path": "head.mp4", "start": 2, "stop": 6}]}}]}


def test_usable_frames_deduplicate_physical_frames_and_exclude_invalid_rows(mapped_rows: dict[str, Any]) -> None:
    """Repeated frames contribute one observation; invalid rows keep their frame but never fit."""
    assert usable_frames(mapped_rows) == {"video_frame_indices": [2, 2, 3, 4, 4], "eligible_rows": [0, 3],
                                          "source_frame_indices": [0, 0, 2, 3, 3]}


@pytest.mark.parametrize("failure", ["ambiguous", "video_identity", "wrong_episode", "version", "unmapped"])
def test_mapping_rejects_unproven_correspondence(mapped_rows: dict[str, Any], failure: str) -> None:
    """No arbitrary timestamp match or unrelated video can become a fit sample."""
    path = Path(mapped_rows["local_source"]) / "head.parquet"
    table = pq.ParquetFile(path).read()
    if failure == "ambiguous":
        table = table.set_column(2, "source_timestamp_ns", pa.array([5, 6, 1, 3, 3, 7]))
    elif failure == "video_identity":
        mapped_rows["files"]["head.mp4"]["etag"] = "changed"
    elif failure == "wrong_episode":
        table = table.set_column(0, "episode_index", pa.array([1] * 6))
    elif failure == "version":
        table = table.replace_schema_metadata({})
    else:
        data = Path(mapped_rows["local_source"]) / "data.parquet"
        rows = pq.ParquetFile(data).read()
        rows = rows.set_column(6, "source.timestamp", pa.array([1, 1, 3, 4, 99]))
        pq.write_table(rows, data)
    pq.write_table(table, path)
    with pytest.raises(ValueError):
        usable_frames(mapped_rows)


def test_calibration_keeps_mapped_rows_and_columns(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """Real planning/storage allow unequal timelines and retain invalid rows."""
    from dap.execution.worker import Worker
    from tests.dap.test_calibration_files import CalibrationResident, configure

    config = configure(run_config, lerobot_root, "g1_urdf")
    config["source"]["row_mapping"] = resample_source(config, lerobot_root)
    plan = build_plan(config)
    resident = Worker(config, config["nodes"][0])
    resident.resident = CalibrationResident(plan["tasks"][0]["params"])
    for task in plan["tasks"]:
        assert any(key.startswith("videos/") and key.endswith(".parquet") for key in task["files"])
        mapped = usable_frames({**task, "local_source": str(lerobot_root)})
        assert len(mapped["eligible_rows"]) == (2 if task["episodes"][0]["episode_index"] == 0 else 3)
        resident.execute(task)
    assemble_catalog(config, plan["catalogs"][0])
    table = pq.read_table(lerobot_root / "data/chunk-000/file-003.parquet")
    for namespace in ("camera_calibration", "ee_calibration"):
        path = Path(config["output"]["root_uri"]) / namespace / "task/schema=one/data/chunk-000/file-003.parquet"
        assert pq.ParquetFile(path).read().select(table.column_names).equals(table)
        annotation = json.loads((path.parents[2] / "meta/info.json").read_text())["annotation"]
        assert {episode["row_mapping"] for episode in annotation["inference_by_episode"].values()} == {VERSION}
