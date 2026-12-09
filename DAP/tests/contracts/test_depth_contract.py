"""Twenty pre-refactor depth coverage and temporal-window regressions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dap.annotations.depth import inference as core, schema as metadata
from dap.lerobot.reader import validate_video_spans


@pytest.mark.parametrize("spans,expected,error", [
    ([(0, 0, 3)], 3, None), ([(0, 0, 3), (1, 3, 7)], 7, None),
    ([], 3, "no mapped"), ([(0, 1, 3)], 3, "non-contiguous"),
    ([(0, 0, 3), (1, 4, 7)], 7, "non-contiguous"),
    ([(0, 0, 3), (0, 3, 6)], 6, "duplicate"),
    ([(0, 0, 0)], 0, "non-contiguous"), ([(0, 0, 3)], 4, "differs"),
])
def test_depth_span_coverage(spans: list[tuple[int, int, int]], expected: int, error: str | None) -> None:
    """Coverage must be ordered, complete and episode-unique before inference."""
    if error:
        with pytest.raises(ValueError, match=error):
            validate_video_spans(spans, expected)
    else:
        validate_video_spans(spans, expected)


def run_episode(monkeypatch: pytest.MonkeyPatch, length: int, failure: str = "") -> tuple[list[int], list[list[int]]]:
    """Substitute only DA3 inference and blending, retaining actual window control."""
    backend = SimpleNamespace(np=np, PROCESS_RES=504, PROCESS_RES_METHOD="upper_bound",
                              REF_VIEW_STRATEGY="middle", estimate_overlap_scale=lambda a, b: 1.0,
                              blend_overlap_depths=lambda a, b: (a + b) / 2)
    monkeypatch.setattr(core, "_backend", backend)
    remaining = list(range(length - (1 if failure == "truncated" else 0)))
    calls: list[list[int]] = []
    output: list[int] = []

    def read(count: int) -> list[int]:
        """Consume a bounded number of synthetic RGB frame identities."""
        frames = remaining[:count]
        del remaining[:count]
        return frames

    def infer(frames: list[int], **kwargs: object) -> SimpleNamespace:
        """Return depth equal to the source frame identity."""
        calls.append(list(frames))
        values = frames[:-1] if failure == "count" else frames
        depth = np.asarray(values, dtype=np.float32).reshape(-1, 1, 1)
        if failure == "size":
            depth = np.repeat(depth, 2, axis=1)
        return SimpleNamespace(depth=depth)

    core.process_one_episode(SimpleNamespace(inference=infer), core.EpisodeSpan(9, 100, 100 + length),
                             read, lambda values: output.extend(values[:, 0, 0].astype(int).tolist()),
                             1, 1, Path("source"), 0)
    return output, calls


@pytest.mark.parametrize("length", [1, 4, 31, 32, 33, 60, 61])
def test_window_edges_preserve_exact_frame_order(monkeypatch: pytest.MonkeyPatch, length: int) -> None:
    """Short episodes, full windows and overlap tails emit every frame exactly once."""
    output, calls = run_episode(monkeypatch, length)
    assert output == list(range(length))
    assert all(len(call) <= 32 for call in calls)
    for previous, following in zip(calls, calls[1:]):
        assert previous[-4:] == following[:4]
    second_output, second_calls = run_episode(monkeypatch, length)
    assert second_output == output and second_calls[0][0] == 0


@pytest.mark.parametrize("failure,message", [("truncated", "ended inside"), ("count", "returned"), ("size", "size")])
def test_bad_depth_input_or_prediction_fails(monkeypatch: pytest.MonkeyPatch, failure: str, message: str) -> None:
    """A truncated decode or malformed model output must not appear successful."""
    with pytest.raises(RuntimeError, match=message):
        run_episode(monkeypatch, 33, failure)


@pytest.mark.parametrize("prefix", ["task/schema=one", "ABC-130K-v3/train/task/schema=two"])
def test_depth_path_preserves_dataset_and_video_shard(tmp_path: Path, prefix: str) -> None:
    """Camera replacement preserves collection identity and independent video IDs."""
    relative = Path(prefix) / "videos/observation.images.top/chunk-004/file-012.mp4"
    assert tmp_path / metadata.video_output_path(relative, "observation.images.top") == tmp_path / prefix / "videos/observation.depth.top/chunk-004/file-012.mp4"
