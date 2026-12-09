"""Synthetic feature inference for testing real sampling, codecs and publication."""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dap.annotations.visual_features.annotator import VisualFeatureAnnotator
from dap.annotations.visual_features.constants import RESIZE_POLICY
from dap.annotations.visual_features.preprocessing import plan_dinov2_resize, dinov2_patch_padding_mask
from dap.annotations.visual_features.records import FrameFeatures
from dap.lerobot.reader import read_dataset
from dap.storage.objects import ObjectStore


class FeatureFixture(VisualFeatureAnnotator):
    """Replace GPU inference only; run real decoding, batching, Arrow and QC."""

    def setup(self, params: dict[str, Any]) -> None:
        """Provide a deterministic CPU extractor with the model's real feature shapes."""
        self.params = params
        self.extractor = self

    def prepare(self, images: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        """Keep decoded RGB inputs for deterministic frame-dependent features."""
        return images

    def extract_prepared(self, images: Sequence[np.ndarray]) -> list[FrameFeatures]:
        """Use actual letterbox geometry and padding tokens without loading weights."""
        features = []
        for image in images:
            plan = plan_dinov2_resize(*image.shape[:2], target_size=224,
                                      patch_size=16 if self.pipeline == "clip" else 14)
            mask = dinov2_patch_padding_mask(plan)
            tokens = np.full(mask.shape, 7, dtype=np.uint16)
            tokens[mask] = 8192
            features.append(FrameFeatures(
                model_id="fixture-model", model_revision="fixture-v1", input_height=224, input_width=224,
                resize_policy=RESIZE_POLICY, resized_height=plan.resized_height, resized_width=plan.resized_width,
                padding_top=plan.padding_top, padding_bottom=plan.padding_bottom,
                padding_left=plan.padding_left, padding_right=plan.padding_right,
                global_feature=np.full(512 if self.pipeline == "clip" else 768, float(image.mean()) + 1, dtype=np.float16),
                patch_vq_model_id="fixture-vq", patch_vq_revision="vq-v1", patch_codebook_size=8192,
                patch_tokens=tokens, padding_codes=np.full(int(mask.sum()), 7, dtype=np.uint16),
            ))
        return features


class ClipFixture(FeatureFixture):
    """Use CLIP dimensions with the same real output path."""

    pipeline = "clip"


def feature_layout(root: Path) -> dict[str, Any]:
    """Add the instruction metadata required by visual feature input validation."""
    pq.write_table(pa.table({"task_index": [0], "task": ["move cup"]}), root / "meta/tasks.parquet")
    metadata = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        row["tasks"] = ["move cup"]
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    info = json.loads((root / "meta/info.json").read_text())
    return read_dataset(ObjectStore(str(root)), info)


def feature_work(root: Path, layout: dict[str, Any], episode_index: int = 1) -> dict[str, Any]:
    """Build the same source identities and mappings supplied to production nodes."""
    return {"local_source": str(root), "dataset_uri": "s3://fixture/task/schema=one",
            "dataset_key": "task/schema=one", "info": layout["info"], "camera": layout["cameras"][0],
            "episodes": [layout["episodes"][episode_index]]}
