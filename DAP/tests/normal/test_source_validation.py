"""Normal validates selected frames without first decoding the entire source."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from dap.annotations.normal.annotator import NormalAnnotator
from dap.annotations.normal.video import probe_source
from dap.contracts import ArtifactWriter
from dap.registry import NODES


@pytest.fixture
def source_video(tmp_path: Path) -> Path:
    """Write six distinct frames into a real, bounded source video."""
    path = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    assert writer.isOpened()
    for intensity in [20, 50, 80, 120, 160, 200]:
        writer.write(np.full((24, 32, 3), intensity, dtype=np.uint8))
    writer.release()
    return path


def annotate_range(source: Path, output: Path, start: int, stop: int,
                   observed: list[float]) -> list[dict[str, Any]]:
    """Run real reading, encoding and QC with only neural inference replaced."""
    def predict(images: list[np.ndarray], intrinsics: list[Any]) -> list[Any]:
        """Record decoded source pixels and return finite synthetic normals."""
        observed.extend(float(image.mean()) for image in images)
        normal = np.tile(np.array([0, 0, -1], np.float32), (24, 32, 1))
        return [SimpleNamespace(normal=normal.copy()) for _ in images]

    annotator = NormalAnnotator()
    annotator.params = {**NODES["normal"].defaults, "batch_size": 2}
    annotator.backend = SimpleNamespace(torch=None, predict_batch=predict)
    annotator.model_load_seconds = 0.0
    annotator.acceleration_setup_seconds = 0.0
    annotator._reported_load = False
    camera = "observation.images.top"
    work = {"local_source": str(source.parent), "video_path": source.name,
            "dataset_key": "fixture", "dataset_uri": "fixture", "camera": camera,
            "episodes": [{"episode_index": 0, "videos": {camera: [
                {"path": source.name, "start": start, "stop": stop, "episode_start": 0}]}}]}
    return annotator.annotate(work, ArtifactWriter(output))


def test_only_selected_frames_are_decoded_before_output_qc(source_video: Path, tmp_path: Path) -> None:
    """Source inspection stays lightweight while selected output is fully validated."""
    observed: list[float] = []
    with patch("subprocess.run", wraps=subprocess.run) as run:
        artifacts = annotate_range(source_video, tmp_path / "output", 2, 5, observed)
    source_commands = [call.args[0] for call in run.call_args_list if str(source_video) in call.args[0]]
    assert len(source_commands) == 1
    assert "-count_frames" not in source_commands[0]
    assert "-show_frames" not in source_commands[0]
    assert observed == pytest.approx([80, 120, 160], abs=5)
    report = json.loads((tmp_path / "output" / artifacts[1]["path"]).read_text())
    assert report["frames"] == 3
    assert report["source_frames"] == 6
    assert report["source_frames_method"] == "container_nb_frames"
    assert report["schema_version"] == 1
    assert report["frame_mapping"][0]["source_start"] == 2
    assert report["video_probe"]["nb_read_frames"] == "3"
    assert all(item["quality_status"] == "passed" for item in artifacts)
    assert any("-count_frames" in call.args[0] for call in run.call_args_list)
    assert any("-show_frames" in call.args[0] for call in run.call_args_list)


@pytest.mark.parametrize("start,stop", [(4, 8), (8, 10)])
def test_truncated_selected_range_never_returns_accepted_artifacts(
    source_video: Path, tmp_path: Path, start: int, stop: int,
) -> None:
    """Actual selected reads reject missing frames even without a source-wide scan."""
    with pytest.raises(RuntimeError, match="missing/wrong-sized source frame|Video seek mismatch"):
        annotate_range(source_video, tmp_path / "output", start, stop, [])
    assert not (tmp_path / "output/source.mp4.normal.json").exists()


@pytest.mark.parametrize("reported_frames", [None, 1, 600])
def test_container_count_does_not_replace_actual_selected_reads(
    source_video: Path, tmp_path: Path, reported_frames: int | None,
) -> None:
    """Missing or inaccurate container totals cannot change the selected content."""
    observed: list[float] = []
    with patch("dap.annotations.normal.video.probe_source", return_value={
        "width": 32, "height": 24, "fps": 10.0, "frames": reported_frames,
    }):
        artifacts = annotate_range(source_video, tmp_path / "output", 2, 5, observed)
    report = json.loads((tmp_path / "output" / artifacts[1]["path"]).read_text())
    assert observed == pytest.approx([80, 120, 160], abs=5)
    assert report["source_frames"] == reported_frames
    assert report["source_frames_method"] == ("unavailable" if reported_frames is None else "container_nb_frames")
    assert report["frames"] == 3


@pytest.mark.parametrize("frame_count", [None, "N/A", "6"])
def test_source_probe_accepts_optional_container_frame_count(tmp_path: Path, frame_count: str | None) -> None:
    """Frame counts remain optional instead of triggering a full decode fallback."""
    stream = {"width": 32, "height": 24, "r_frame_rate": "10/1"}
    if frame_count is not None:
        stream["nb_frames"] = frame_count
    response = subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [stream]}))
    with patch("dap.annotations.normal.video.subprocess.run", return_value=response) as run:
        info = probe_source(tmp_path / "source.mp4")
    assert info == {"width": 32, "height": 24, "fps": 10.0,
                    "frames": 6 if frame_count == "6" else None}
    assert "-count_frames" not in run.call_args.args[0]


@pytest.mark.parametrize("change", [{"width": 0}, {"r_frame_rate": "0/1"},
                                    {"r_frame_rate": "0/0"}, {"nb_frames": "-1"}])
def test_source_probe_rejects_invalid_metadata(tmp_path: Path, change: dict[str, Any]) -> None:
    """Invalid source geometry or clocks fail before rendering or inference."""
    stream = {"width": 32, "height": 24, "r_frame_rate": "10/1", "nb_frames": "6", **change}
    response = subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [stream]}))
    with patch("dap.annotations.normal.video.subprocess.run", return_value=response):
        with pytest.raises(ValueError, match="Invalid Normal source"):
            probe_source(tmp_path / "source.mp4")
