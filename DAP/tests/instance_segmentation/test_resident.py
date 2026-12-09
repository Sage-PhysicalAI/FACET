"""CPU regression tests: pytest instance_segmentation/tests/test_resident.py."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pyarrow as pa
import pytest

from dap.annotations.instance_segmentation.records import EpisodeFrames
from dap.annotations.instance_segmentation.schema import feature_arrow_type
from dap.annotations.instance_segmentation.coco_rle import decode_mask
from dap.annotations.instance_segmentation.mask_io import detection_mask, mask_record
from dap.annotations.instance_segmentation.inference import manifest_rows, tracking_options
from dap.annotations.instance_segmentation import inference as optimized_episode
from dap.annotations.instance_segmentation.resident import WindowFrameCache, SamRuntime, VlmRuntime, ResidentClient
from dap.annotations.instance_segmentation.tracking import sam as tracking


@pytest.fixture
def frames(tmp_path: Path) -> Path:
    """Create a tiny numbered episode spanning three overlapping windows."""
    root = tmp_path / "frames"
    root.mkdir()
    for index in range(8):
        assert cv2.imwrite(str(root / f"{index:06d}.jpg"), np.full((12, 14, 3), index, np.uint8))
    return root


class FakePredictor:
    """Deterministic independent sessions matching the SAM request API."""

    def __init__(self) -> None:
        """Track session ownership and synthetic per-frame outputs."""
        self._all_inference_states: dict[str, Any] = {}
        self.counter = 0
        self.closed = 0

    def output(self, frame: int) -> dict[str, Any]:
        """Generate one stable mask regardless of window scheduling order."""
        mask = np.zeros((1, 12, 14), bool)
        mask[0, 3:9, 4:10] = True
        return {"frame_index": frame, "outputs": {
            "out_obj_ids": np.array([0]), "out_binary_masks": mask,
            "out_probs": np.array([0.9]),
        }}

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Model session creation, reset, prompt and closing."""
        kind = request["type"]
        if kind == "start_session":
            self.counter += 1
            session = str(self.counter)
            self._all_inference_states[session] = True
            return {"session_id": session}
        session = request["session_id"]
        assert session in self._all_inference_states
        if kind == "close_session":
            del self._all_inference_states[session]
            self.closed += 1
            return {}
        if kind == "reset_session":
            return {}
        return self.output(request["frame_index"])

    def handle_stream_request(self, request: dict[str, Any]) -> Any:
        """Yield synthetic frames through the requested direction."""
        start = request["start_frame_index"]
        step = 1 if request["propagation_direction"] == "forward" else -1
        for offset in range(1, request["max_frame_num_to_track"] + 1):
            yield self.output(start + step * offset)


def argv(frames: Path, tmp_path: Path, storage: str) -> list[str]:
    """Build a tracker invocation with quality thresholds suited to small masks."""
    objects = tmp_path / "objects.json"
    objects.write_text(json.dumps({"objects": ["vase"]}))
    return ["--frames_dir", str(frames), "--object_list", str(objects),
            "--out_dir", str(tmp_path / storage), "--sam3_ckpt", "fake", "--bpe_path", "fake",
            "--chunk_length", "4", "--chunk_overlap", "1", "--min_area", "1",
            "--seed_search_frames", "2", "--min_duration_sec", "0", "--mask_storage", storage, "--resume"]


@pytest.mark.parametrize("error", ["unexpected model failure"])
def test_propagation_failure_reports_window_context(frames: Path, tmp_path: Path, error: str) -> None:
    """Unrecoverable streams expose prompt and frame mapping in controller errors."""
    class FailingPredictor(FakePredictor):
        """Fail before returning a propagation frame."""

        def handle_stream_request(self, request: dict[str, Any]) -> Any:
            """Raise the requested model failure."""
            raise RuntimeError(error)

    predictor = FailingPredictor()
    with pytest.raises(RuntimeError, match="prompt='vase'.*window=0.*frames=0:4.*direction=forward.*seed=0.*received_frames=0") as failure:
        tracking.main(argv(frames, tmp_path, "rle"), lambda **kwargs: predictor)
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert str(failure.value.__cause__) == error
    assert not predictor._all_inference_states


def test_condition_loss_retains_seed_masks(frames: Path, tmp_path: Path) -> None:
    """Seed masks survive a condition loss that occurs before any propagated frame."""
    class ConditionLossPredictor(FakePredictor):
        """Ground seed masks but lose conditioning during propagation."""

        def handle_stream_request(self, request: dict[str, Any]) -> Any:
            """Simulate the known recoverable native model failure."""
            raise RuntimeError("No points are provided; please add points first")

    predictor = ConditionLossPredictor()
    tracking.main(argv(frames, tmp_path, "rle"), lambda **kwargs: predictor)
    manifest = json.loads((tmp_path / "rle/instance_mask_manifest.json").read_text())
    assert manifest["objects"][0]["instances"]
    assert not predictor._all_inference_states


@pytest.mark.parametrize("storage", ["png", "rle"])
def test_mask_roundtrip(tmp_path: Path, storage: str) -> None:
    """Dense, empty and sparse masks preserve exact pixels in both encodings."""
    for mask in [np.zeros((12, 14), bool), np.ones((12, 14), bool), np.eye(12, 14, dtype=bool)]:
        record = mask_record(mask, tmp_path / "mask.png", storage)
        np.testing.assert_array_equal(detection_mask(record), mask)


def test_mask_errors(tmp_path: Path) -> None:
    """Invalid modes, missing PNGs and malformed RLE fail explicitly."""
    with pytest.raises(ValueError):
        mask_record(np.zeros((2, 2)), tmp_path / "bad", "invalid")
    with pytest.raises(FileNotFoundError):
        detection_mask({"mask": str(tmp_path / "missing.png")})
    with pytest.raises(ValueError):
        detection_mask({"mask_rle": "1", "mask_height": 2, "mask_width": 2})


def test_tracking_png_rle_equivalence(frames: Path, tmp_path: Path) -> None:
    """Tracking, overlap stitching, quality filtering and Arrow rows stay equivalent."""
    manifests = []
    for storage in ["png", "rle"]:
        predictor = FakePredictor()
        tracking.main(argv(frames, tmp_path, storage), lambda **kwargs: predictor)
        assert not predictor._all_inference_states
        assert predictor.closed == 3
        manifests.append(json.loads((tmp_path / storage / "instance_mask_manifest.json").read_text()))
    png = manifests[0]["objects"][0]["instances"][0]
    rle = manifests[1]["objects"][0]["instances"][0]
    assert png["track_quality"] == rle["track_quality"]
    assert len(rle["detections"]) == 8
    assert not list((tmp_path / "rle").rglob("*.png"))
    for left, right in zip(png["detections"], rle["detections"]):
        np.testing.assert_array_equal(detection_mask(left), detection_mask(right))
        assert left["box"] == right["box"]
        assert left["score"] == right["score"]
    rows = manifest_rows(manifests[1], sorted(frames.glob("*.jpg")))
    array = pa.array(rows, type=feature_arrow_type())
    assert len(array) == 8
    assert array.null_count == 0
    assert max(rows[0][0]["bbox_xyxy_norm"]) <= 1
    np.testing.assert_array_equal(decode_mask(rows[0][0]["mask_rle"], 12, 14), detection_mask(rle["detections"][0]))


def test_shard_resume_assemble(frames: Path, tmp_path: Path) -> None:
    """Window-major execution assembles every window without further inference."""
    arguments = argv(frames, tmp_path, "rle")
    predictor = FakePredictor()
    for index in range(3):
        tracking.main(arguments + ["--window_shard_count", "3", "--window_shard_index", str(index)],
                      lambda **kwargs: predictor)
    assert predictor.closed == 3
    tracking.main(arguments + ["--assemble_only"])
    detections = json.loads((tmp_path / "rle/instance_mask_manifest.json").read_text())["objects"][0]["instances"][0]["detections"]
    assert len(detections) == 8
    checkpoint = next((tmp_path / "rle/.window_checkpoints").glob("*.json"))
    payload = json.loads(checkpoint.read_text())
    payload["signature"]["mask_storage"] = "png"
    checkpoint.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="checkpoint"):
        tracking.main(arguments + ["--assemble_only"])


def test_session_closed_on_error(frames: Path, tmp_path: Path) -> None:
    """Model exceptions must not leak a session or be suppressed by cleanup."""
    predictor = FakePredictor()
    predictor.output = Mock(side_effect=RuntimeError("synthetic inference failure"))
    with pytest.raises(RuntimeError, match="synthetic"):
        tracking.main(argv(frames, tmp_path, "rle"), lambda **kwargs: predictor)
    assert predictor.closed == 1
    assert not predictor._all_inference_states


def test_window_frame_cache(frames: Path, tmp_path: Path) -> None:
    """Symlinked windows share only decoded frames, with invalidation on changes."""
    loader = Mock(side_effect=lambda **kwargs: (object(), 12, 14))
    cache = WindowFrameCache(loader)
    kwargs = dict(resource_path=str(frames), image_size=10, offload_video_to_cpu=True,
                  async_loading_frames=False)
    first = cache(**kwargs)
    linked = tmp_path / "linked"
    linked.mkdir()
    for frame in frames.iterdir():
        (linked / frame.name).symlink_to(frame)
    assert cache(**(kwargs | {"resource_path": str(linked)})) is first
    assert loader.call_count == 1
    (linked / "000000.jpg").unlink()
    (linked / "000001.jpg").unlink()
    (linked / "000000.jpg").symlink_to(frames / "000001.jpg")
    (linked / "000001.jpg").symlink_to(frames / "000000.jpg")
    assert cache(**(kwargs | {"resource_path": str(linked)})) is not first
    assert loader.call_count == 2
    assert cache(**(kwargs | {"image_size": 20})) is not first
    (frames / "000000.jpg").write_bytes(b"changed")
    cache(**(kwargs | {"image_size": 20}))
    assert loader.call_count == 4
    cache.clear()
    assert cache.value is None
    cache(**(kwargs | {"offload_video_to_cpu": False}))
    assert cache.value is None


def test_model_reuse_and_config_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resident SAM constructs weights once and rejects changed model settings."""
    import sys
    from types import ModuleType

    builder = ModuleType("sam3.model_builder")
    builder.build_sam3_multiplex_video_predictor = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, "sam3", ModuleType("sam3"))
    monkeypatch.setitem(sys.modules, "sam3.model_builder", builder)
    runtime = SamRuntime.__new__(SamRuntime)
    runtime.predictor = None
    first = runtime.predictor_factory(checkpoint_path="one")
    assert runtime.predictor_factory(checkpoint_path="one") is first
    assert builder.build_sam3_multiplex_video_predictor.call_count == 1
    with pytest.raises(ValueError, match="settings"):
        runtime.predictor_factory(checkpoint_path="two")


def test_window_major_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """All prompts finish each window before the next window is decoded."""
    calls = []
    monkeypatch.setattr(tracking, "main", lambda args, factory: calls.append(args))
    runtime = SamRuntime.__new__(SamRuntime)
    runtime.predictor = None
    runtime.frames = WindowFrameCache(Mock())
    runtime({"jobs": [["a"], ["b"]], "windows": 2})
    assert [args[0] for args in calls] == ["a", "b", "a", "b", "a", "b"]
    assert calls[0][-1] == "0" and calls[2][-1] == "1"
    assert calls[-1][-1] == "--assemble_only"
    assert runtime.frames.value is None


def test_options_and_empty_manifest(monkeypatch: pytest.MonkeyPatch, frames: Path) -> None:
    """Tuning overrides propagate and empty inventories yield valid empty rows."""
    monkeypatch.setenv("SAM31_CHUNK_LENGTH", "64")
    options = tracking_options(frames, frames / "objects.json", 25.0)
    assert options.chunk_length == 64
    assert options.fps == 25.0
    assert manifest_rows({"objects": []}, sorted(frames.glob("*.jpg"))) == [[] for _ in range(8)]


def test_grounding_batch_default_and_override(monkeypatch: pytest.MonkeyPatch, frames: Path) -> None:
    """Default to two frames while retaining explicit deployment overrides."""
    monkeypatch.delenv("SAM31_GROUNDING_BATCH_SIZE", raising=False)
    assert tracking_options(frames, frames / "objects.json", 30.0).grounding_batch_size == 2
    monkeypatch.setenv("SAM31_GROUNDING_BATCH_SIZE", "1")
    assert tracking_options(frames, frames / "objects.json", 30.0).grounding_batch_size == 1


def test_episode_adapter(monkeypatch: pytest.MonkeyPatch, frames: Path, tmp_path: Path) -> None:
    """Exercise parameter forwarding, tracking merge and public episode payload."""
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"objects": ["vase", "flower"]}))
    monkeypatch.setenv("OBJECT_LIST", str(inventory))
    monkeypatch.setenv("ANNO_INSTANCE_GPUS", "3")
    monkeypatch.setenv("SAM31_CHUNK_LENGTH", "4")
    monkeypatch.setenv("SAM31_CHUNK_OVERLAP", "1")
    monkeypatch.setenv("SAM3_MIN_AREA", "1")
    monkeypatch.setenv("TRACK_MIN_DURATION_SEC", "0")

    def request(payload: dict[str, Any]) -> dict[str, Any]:
        """Run the adapter's exact arguments using a deterministic predictor."""
        assert payload["windows"] == 3
        for args in payload["jobs"]:
            assert "--gpus" not in args
            tracking.main(args, lambda **kwargs: FakePredictor())
        return {"ok": True}

    mock_client = Mock()
    mock_client.request.side_effect = request
    result = optimized_episode.annotate_episode(EpisodeFrames(0, 0, 8, frames), tmp_path / "work", client_factory=lambda kind: mock_client)
    assert len(result.rows) == 8
    assert {row["category"] for row in result.rows[0]} == {"vase", "flower"}
    assert {row["track_id"] for row in result.rows[0]} == {0, 1}
    assert result.vlm_task == {"sam_prompts": ["vase", "flower"]}
    assert not list((tmp_path / "work").rglob("*.png"))


def test_vlm_model_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen processor and weights load once; each call can restore GPU residency."""
    import sys
    from types import ModuleType

    transformers = ModuleType("transformers")
    transformers.AutoProcessor = Mock()
    transformers.AutoModelForImageTextToText = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    runtime = VlmRuntime()
    first = runtime.model_factory("qwen")
    assert runtime.model_factory("qwen") == first
    assert transformers.AutoProcessor.from_pretrained.call_count == 1
    assert transformers.AutoModelForImageTextToText.from_pretrained.call_count == 1
    assert first[1].to.call_count == 2
    with pytest.raises(ValueError, match="model path"):
        runtime.model_factory("different")




@pytest.mark.parametrize("reply", ["", '{"ok": false, "error": "synthetic"}\n'])
def test_client_error_closes_process(reply: str) -> None:
    """Pipe EOF and inference errors both reap the failed child immediately."""
    resident = ResidentClient.__new__(ResidentClient)
    resident.request_lock = threading.Lock()
    resident.process = Mock()
    resident.process.poll.return_value = None
    resident.process.stdout.readline.return_value = reply
    resident.log_path = Path("/tmp/synthetic-resident.log")
    resident._finalizer = Mock()
    with pytest.raises(RuntimeError, match="synthetic-resident.log"):
        resident.request({"jobs": []})
    resident._finalizer.assert_called_once()


@pytest.mark.parametrize('prompt', [None, 'Only visible objects.'])
def test_episode_forwards_inventory_prompt(
    frames: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt: str | None,
) -> None:
    """A configured prompt reaches the VLM child as a file through the real request boundary."""
    monkeypatch.delenv('OBJECT_LIST', raising=False)
    client = Mock()
    client.request.side_effect = RuntimeError('stop after VLM request')
    factory = Mock(return_value=client)
    with pytest.raises(RuntimeError, match='stop after VLM request'):
        optimized_episode.annotate_episode(
            EpisodeFrames(0, 0, 8, frames), tmp_path / 'work', client_factory=factory, inventory_prompt=prompt,
        )
    factory.assert_called_once_with('vlm')
    arguments = client.request.call_args.args[0]['argv']
    if prompt is None:
        assert '--prompt_file' not in arguments
    else:
        assert Path(arguments[arguments.index('--prompt_file') + 1]).read_text() == prompt


@pytest.mark.parametrize('limit', [None, '4'])
def test_episode_forwards_inventory_limit(
    frames: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str | None,
) -> None:
    """The resident CLI receives the node limit, defaulting to ten."""
    monkeypatch.delenv('OBJECT_LIST', raising=False)
    if limit is None:
        monkeypatch.delenv('VLM_MAX_OBJECTS', raising=False)
    else:
        monkeypatch.setenv('VLM_MAX_OBJECTS', limit)
    client = Mock()
    client.request.side_effect = RuntimeError('stop after VLM request')
    with pytest.raises(RuntimeError, match='stop after VLM request'):
        optimized_episode.annotate_episode(
            EpisodeFrames(0, 0, 8, frames), tmp_path / 'work', client_factory=lambda kind: client,
        )
    arguments = client.request.call_args.args[0]['argv']
    assert arguments[arguments.index('--max_objects') + 1] == (limit or '10')


def test_new_instance_threshold_forwarding(monkeypatch: pytest.MonkeyPatch, frames: Path, tmp_path: Path) -> None:
    """Apply the override to the actual predictor and retain it in output provenance."""
    monkeypatch.delenv('SAM31_NEW_DET_THRESH', raising=False)
    assert tracking_options(frames, tmp_path / 'objects.json', 30).new_det_thresh == 0.65
    monkeypatch.setenv('SAM31_NEW_DET_THRESH', '0.45')
    assert tracking_options(frames, tmp_path / 'objects.json', 30).new_det_thresh == 0.45
    predictor = FakePredictor()
    predictor.model = Mock()
    arguments = argv(frames, tmp_path, 'rle')
    tracking.main(arguments + ['--new_det_thresh', '0.45'], lambda **kwargs: predictor)
    assert predictor.model.new_det_thresh == 0.45
    manifest = json.loads((tmp_path / 'rle/instance_mask_manifest.json').read_text())
    assert manifest['params']['new_det_thresh'] == 0.45
