"""Adapter contract tests without downloading weights or importing torch."""

from contextlib import nullcontext
from dataclasses import asdict
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dfp.filters.video_state_consistency import SAM3Schema
from dfp.media.sam3 import SAM3Segmenter


class Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def __len__(self):
        return len(self.array)

    def __gt__(self, value):
        return Tensor(self.array > value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class Batch(dict):
    def to(self, device):
        assert device == "cpu"
        return self


@pytest.mark.parametrize("backend", ["transformers", "official"])
def test_checkpoint_local_only_thresholds_and_instance_union(
    monkeypatch, tmp_path, backend
):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False), inference_mode=nullcontext
        ),
    )
    cfg = asdict(
        SAM3Schema(
            model_path=str(tmp_path), backend=backend, threshold=0.7, mask_threshold=0.8
        )
    )
    (tmp_path / "sam3.pt").touch()
    masks = np.zeros((2, 1, 4, 5))
    masks[0, 0, 1, 1] = 0.9
    masks[1, 0, 2, 2] = 0.9
    masks[0, 0, 3, 3] = 0.6  # below the configured mask threshold
    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(tmp_path) and kwargs == {"local_files_only": True}
            calls.append("load")
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            pass

        def __call__(self, **kwargs):
            return object()

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(tmp_path) and kwargs == {"local_files_only": True}
            return cls()

        def __call__(self, **kwargs):
            assert kwargs["text"] == cfg["prompt"]
            return Batch(original_sizes=np.array([[4, 5]]))

        def post_process_instance_segmentation(self, outputs, **kwargs):
            assert kwargs == {
                "threshold": 0.7,
                "mask_threshold": 0.8,
                "target_sizes": [[4, 5]],
            }
            return [{"masks": Tensor(masks > 0.8)}]

        def set_image(self, image):
            return {}

        def set_text_prompt(self, **kwargs):
            assert kwargs["prompt"] == cfg["prompt"]
            return {"masks_logits": Tensor(masks)}

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(Sam3Model=Model, Sam3Processor=Processor),
    )

    def build(**kwargs):
        assert kwargs == {
            "checkpoint_path": str(tmp_path / "sam3.pt"),
            "device": "cpu",
            "load_from_HF": False,
        }
        calls.append("load")
        return Model()

    def processor(model, **kwargs):
        assert kwargs == {"device": "cpu", "confidence_threshold": 0.7}
        return Processor()

    monkeypatch.setitem(
        sys.modules, "sam3.model_builder", SimpleNamespace(build_sam3_image_model=build)
    )
    monkeypatch.setitem(
        sys.modules,
        "sam3.model.sam3_image_processor",
        SimpleNamespace(Sam3Processor=processor),
    )
    segmenter = SAM3Segmenter(cfg)
    rgb = np.zeros((4, 5, 3), np.uint8)
    for _ in range(2):
        mask = segmenter.segment(rgb)
        assert mask.shape == (4, 5) and mask.dtype == bool
        assert mask.sum() == 2 and mask[1, 1] and mask[2, 2]
    assert calls == ["load"]
    # Empty detections remain an empty robot mask; no fabricated segmentation.
    masks = np.empty((0, 1, 4, 5))
    assert not segmenter.segment(rgb).any()
