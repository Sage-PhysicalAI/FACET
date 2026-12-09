"""Exercise node adapters using real codecs/schemas and only model substitutes."""

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.contracts import ArtifactWriter
from dap.execution.plan import build_plan
from dap.outputs.assembly import assemble_catalog
from dap.registry import NODES
from tests.dap.test_parquet_assembly import accept_parts


@pytest.fixture
def video_work(run_config: dict[str, Any], lerobot_root: Path, request: pytest.FixtureRequest) -> dict[str, Any]:
    """Use a real planned whole-video mapping, avoiding model initialization."""
    if getattr(request, "param", None) == "abc-sim":
        import cv2

        info_path = lerobot_root / "meta/info.json"
        info = json.loads(info_path.read_text())
        old_fps = info["fps"]
        info["fps"] = 30
        for feature in info["features"].values():
            if feature["dtype"] == "video":
                feature["shape"] = [168, 224, 3]
        info_path.write_text(json.dumps(info))
        for video in (lerobot_root / "videos").rglob("*.mp4"):
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (224, 168))
            assert writer.isOpened()
            for index in range(6):
                writer.write(np.full((168, 224, 3), index * 30, np.uint8))
            writer.release()
        for path in (lerobot_root / "meta/episodes").rglob("*.parquet"):
            rows = pq.ParquetFile(path).read().to_pylist()
            for row in rows:
                for key in row:
                    if key.endswith(("/from_timestamp", "/to_timestamp")):
                        row[key] *= old_fps / 30
            pq.write_table(pa.Table.from_pylist(rows), path)
        for path in (lerobot_root / "data").rglob("*.parquet"):
            table = pq.ParquetFile(path).read()
            table = table.set_column(table.column_names.index("timestamp"), "timestamp",
                                     pa.array([frame / 30 for frame in table["frame_index"].to_pylist()], type=pa.float32()))
            pq.write_table(table, path)
    plan = build_plan(run_config)
    return {**plan["tasks"][0], "local_source": str(lerobot_root)}


def test_all_business_nodes_have_importable_interfaces() -> None:
    """Every public node exposes the same lifecycle without importing model stacks."""
    assert len(NODES) == 9
    for spec in NODES.values():
        module, name = spec.implementation.split(":")
        cls = getattr(importlib.import_module(module), name)
        assert all(callable(getattr(cls, method)) for method in ("setup", "annotate", "close"))


@pytest.mark.parametrize("pipeline", ["dinov2", "clip"])
def test_feature_adapters_real_sampling_and_incremental_qc(run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path, pipeline: str) -> None:
    """Decode real videos and run original Arrow feature QC across separate episodes."""
    from dap.annotations.visual_features.annotator import VisualFeatureAnnotator
    from dap.annotations.visual_features.records import FrameFeatures

    config = copy.deepcopy(run_config)
    pq.write_table(pa.table({"task_index": [0], "task": ["Move the cup"]}), lerobot_root / "meta/tasks.parquet")
    meta_path = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    meta = pq.ParquetFile(meta_path).read().append_column("tasks", pa.array([["Move the cup"], ["Move the cup"]]))
    pq.write_table(meta, meta_path)
    spec = NODES[pipeline]
    config["nodes"][0].update(type=pipeline, params={name: "fixture" for name in spec.required})

    def predict(images: list[np.ndarray]) -> list[Any]:
        """Use fixed features with valid geometry and VQ semantics."""
        return [FrameFeatures(model_id="fixture", model_revision="fixture", input_height=448, input_width=448,
                    resize_policy="openpi_resize_with_pad_bilinear_zero", resized_height=336, resized_width=448,
                    padding_top=56, padding_bottom=56, padding_left=0, padding_right=0,
                    global_feature=np.ones(4, np.float16), patch_vq_model_id="fixture", patch_vq_revision="fixture",
                    patch_codebook_size=8, patch_tokens=np.zeros((2, 2), np.uint16), padding_codes=np.array([], np.uint16)) for _ in images]

    for episode in (0, 1):
        config["selection"]["episodes"] = [episode]
        if pipeline == "dinov2":
            # A changed selection within one owned file uses a new output root.
            config["output"]["root_uri"] = str(tmp_path / f"results-dinov2-{episode}")
            config["output"].pop("state_uri", None)
        plan = build_plan(config)
        work = {**plan["tasks"][0], "local_source": str(lerobot_root)}
        if pipeline == "dinov2":
            work["camera"] = work["cameras"][0]
        annotator = VisualFeatureAnnotator()
        annotator.pipeline = pipeline
        annotator.params = {**spec.defaults, **config["nodes"][0]["params"]}
        annotator.extractor = SimpleNamespace(prepare=lambda images: images, extract_prepared=predict)
        root = tmp_path / f"{pipeline}-{episode}"
        artifacts = annotator.annotate(work, ArtifactWriter(root))
        part = pq.ParquetFile(root / artifacts[0]["path"]).read()
        assert part["index"].to_pylist() == [episode * 3]
        accept_parts(config, work, artifacts, root)
        assert assemble_catalog(config, plan["catalogs"][0])["published_units"] == (1 if pipeline == "dinov2" else episode + 1)


def test_instance_adapter_and_native_reid_reports(video_work: dict[str, Any], run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native masks, original ReID audit and validation publish together."""
    from dap.annotations.instance_segmentation.annotator import InstanceSegmentationAnnotator
    from dap.annotations.instance_segmentation import inference as optimized_episode

    work = copy.deepcopy(video_work)
    work.update(node="instance_segmentation", params={**NODES["instance_segmentation"].defaults, "model_revision": "fixture"})
    work["episodes"] = work["episodes"][:1]

    def infer(episode: Any, directory: Path, fps: float, *, client_factory: Any) -> Any:
        """Check explicit model ownership at the legacy algorithm boundary."""
        assert episode.frame_count == 3 and fps == 10
        assert client_factory.__self__ is annotator
        from dap.annotations.instance_segmentation.coco_rle import encode_mask
        mask = np.ones((24, 32), dtype=np.uint8)
        record = dict(track_id=1, category_id=0, category="cup", raw_prompt="cup", bbox_xyxy_norm=[0., 0., 1., 1.], area=768,
                      score=1., mask_height=24, mask_width=32, mask_rle=encode_mask(mask), visible=True)
        return SimpleNamespace(rows=[[record], [record], [record]], vlm_task={"sam_prompts": ["cup"]})

    monkeypatch.setattr(optimized_episode, "annotate_episode", infer)
    annotator = InstanceSegmentationAnnotator()
    annotator.params = work["params"]
    root = tmp_path / "instance"
    artifacts = annotator.annotate(work, ArtifactWriter(root))
    config = copy.deepcopy(run_config)
    config["nodes"][0].update(type="instance_segmentation", params={**work["params"], "task_granularity": "episode_camera"})
    config["selection"]["episodes"] = [0]
    plan = build_plan(config)
    task = {**plan["tasks"][0], "local_source": work["local_source"]}
    accept_parts(config, task, artifacts, root)
    assemble_catalog(config, plan["catalogs"][0])
    result_root = Path(config["output"]["root_uri"]) / "instance_segmentation_reid" / task["dataset_key"]
    assert (result_root / "meta/reid/observation.instance_segmentation.top/episode_000000.json").exists()
    assert (result_root / "meta/reid_validation/observation.instance_segmentation.top/episode_000000.json").exists()
    assert not (result_root / "audit").exists()




@pytest.mark.parametrize("is_passed", [True, False])
def test_calibration_adapter_extracts_two_namespaces(video_work: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_passed: bool) -> None:
    """Only optimization is substituted; extraction retains schema, indices and QA."""
    from dap.annotations.robot_camera_calibration.annotator import RobotCameraCalibrationAnnotator
    from dap.annotations.robot_camera_calibration import inference as run

    work = copy.deepcopy(video_work)
    work.update(node="robot_camera_calibration", kind="episode", file_group_id="fixture-group", data_path=work["episodes"][0]["data_spans"][0]["path"], episodes=work["episodes"][1:])

    def infer(args: Any) -> None:
        """Substitute optimization only; emit typed points for the assigned episode."""
        from dap.lerobot.reader import read_episode_index
        from dap.annotations.robot_camera_calibration.render import POINT_TYPE

        assert not args.output.exists()
        args.output.mkdir(parents=True)
        table = read_episode_index(Path(work["local_source"]), work["episodes"][0])
        point = {"uv_px": [10., 20.], "camera_xyz_m": [0., 0., 1.], "in_front": True, "in_frame": True}
        for side in ("left_gripper", "right_gripper"):
            table = table.append_column(side, pa.array([point] * len(table), type=POINT_TYPE))
        pq.write_table(table, args.output / "points.parquet")
        (args.output / "final_extrinsics.json").write_text(json.dumps({"world_T_camera": np.eye(4).tolist(), "camera_T_world": np.eye(4).tolist(), "episode_uuid": "fixture"}))
        (args.output / "episode.json").write_text(json.dumps({"episode_uuid": "fixture", "K": np.eye(3).tolist(), "D": [0.] * 5,
                                                             "distortion_model": "none", "width": 32, "height": 24}))
        (args.output / "camera_calibration.json").write_text(json.dumps({"episode_uuid": "fixture"}))
        (args.output / "quality.json").write_text(json.dumps({"passed": is_passed}))
        (args.output / "status.json").write_text(json.dumps({"status": "complete", "quality_passed": is_passed, "quality_policy": "report_only"}))

    monkeypatch.setattr(run, "run_episode", infer)
    annotator = RobotCameraCalibrationAnnotator()
    annotator.setup({**NODES["robot_camera_calibration"].defaults, **{key: "fixture" for key in NODES["robot_camera_calibration"].required}})
    root = tmp_path / "calibration"
    artifacts = annotator.annotate(work, ArtifactWriter(root))
    assert {item["logical_path"].split("/")[0] for item in artifacts} == {"camera_calibration", "ee_calibration", "robot_camera_calibration"}
    for artifact in [item for item in artifacts if item["metadata"]["kind"] == "parquet_part"]:
        table = pq.ParquetFile(root / artifact["path"]).read()
        assert table["index"].to_pylist() == [3, 4, 5]
        assert artifact["metadata"]["quality"]["passed"] is is_passed
    assert not any("/meta/calibration/" in item["logical_path"] for item in artifacts)
    diagnostics = [item for item in artifacts if item["metadata"]["kind"] == "diagnostic"]
    assert diagnostics
    assert all("robot_camera_calibration/runs/task/schema=one/episode_000001/" in item["logical_path"] for item in diagnostics)






def test_instance_adapter_passes_only_a_configured_inventory_prompt(
    video_work: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A domain prompt reaches the VLM boundary only when the node declares one."""
    from dap.annotations.instance_segmentation.annotator import InstanceSegmentationAnnotator
    from dap.annotations.instance_segmentation import inference as optimized_episode

    seen = []

    def infer(episode: Any, directory: Path, fps: float, *, client_factory: Any,
              inventory_prompt: str | None = None) -> Any:
        """Record the prompt at the model boundary and return one empty frame table."""
        seen.append(inventory_prompt)
        return SimpleNamespace(rows=[[] for _ in range(episode.frame_count)], vlm_task={"sam_prompts": []})

    monkeypatch.setattr(optimized_episode, "annotate_episode", infer)
    work = copy.deepcopy(video_work)
    work.update(node="instance_segmentation", episodes=work["episodes"][:1])
    annotator = InstanceSegmentationAnnotator()
    for index, params in enumerate(({**NODES["instance_segmentation"].defaults, "model_revision": "fixture"},
                                    {**NODES["instance_segmentation"].defaults, "model_revision": "fixture",
                                     "inventory_prompt": "Only visible objects."})):
        annotator.params = params
        annotator.annotate(work, ArtifactWriter(tmp_path / f"instance-{index}"))
    assert seen == [None, "Only visible objects."]


def test_native_keyframe_keeps_audit_without_review_images(
    video_work: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native route bypasses API clients and publishes topology/precision evidence."""
    from dap.annotations.keyframe.annotator import KeyframeAnnotator
    from dap.annotations.keyframe import flora_pipeline
    from unittest.mock import Mock

    work = copy.deepcopy(video_work)
    work.update(node='keyframe', episodes=work['episodes'][1:])
    work['params'] = dict(NODES['keyframe'].defaults)
    result = {'episode_index': 1, 'camera_key': work['camera'], 'length': 3,
        'source_video': 'temporary', 'output_schema': 'keyframe_subtasks_flora',
        'covered_frames': 2, 'uncovered_frames': 1, 'subtasks': [
        {'subtask_id': 0, 'name': 'Pick cup', 'start_frame': 0, 'end_frame': 1,
         'boundary_frame': None, 'representative_frame': 0}]}

    def annotate(payload: dict[str, Any], output: Path) -> dict[str, Any]:
        """Provide a synthetic inference result while retaining real parquet publication."""
        (output / 'flora').mkdir(parents=True)
        (output / 'flora/pipeline.json').write_text('{"coverage_policy":"nonoverlap_min_0.5s"}')
        return copy.deepcopy(result)

    backend = Mock()
    backend.annotate.side_effect = annotate
    monkeypatch.setattr(flora_pipeline, 'FloraPipeline', lambda params: backend)
    annotator = KeyframeAnnotator()
    annotator.setup(work['params'])

    artifacts = annotator.annotate(work, ArtifactWriter(tmp_path / 'native'))

    table = pq.ParquetFile(tmp_path / 'native' / artifacts[0]['path']).read()
    assert table['start_frame'].to_pylist() == [0]
    assert table['end_frame'].to_pylist() == [2]
    assert artifacts[0]['metadata']['schema'] == 'keyframe_subtasks_flora'
    assert artifacts[0]['metadata']['quality']['uncovered_frames'] == 1
    assert any(item['path'] == 'flora/pipeline.json' for item in artifacts)
    annotator.close()
    backend.close.assert_called_once()
