"""Persistent visual feature extraction with source-indexed Parquet parts."""

from __future__ import annotations

import importlib
import threading
from functools import partial
from typing import Any

from dap.contracts import ArtifactWriter, fingerprint


class VisualFeatureAnnotator:
    """Share the established feature pipeline while retaining separate model instances."""

    pipeline = "dinov2"
    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Protect the shared feature/VQ device calls, not task-local writers."""
        self.inference_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Load model and VQ once per worker with explicitly pinned revisions."""
        self.params = params
        package = "dap.annotations.clip" if self.pipeline == "clip" else "dap.annotations.dinov2"
        module = importlib.import_module(f"{package}.model")
        cls = getattr(module, "ClipFeatureExtractor" if self.pipeline == "clip" else "Dinov2FeatureExtractor")
        options = {"model_id": params["model"], "input_size": params["input_size"], "patch_vq_model_id": params["patch_vq_model"],
                   "patch_vq_revision": params["patch_vq_revision"], "device": "cuda:0"}
        options["model_revision" if self.pipeline == "clip" else "revision"] = params["model_revision"]
        self.extractor = cls(**options)
        import av

        # torchvision enables PyAV's Python log callback while loading models.
        # Restore native error logging after all model/VQ imports, before workers
        # open videos concurrently; discarded index logs must not acquire the GIL.
        av.logging.set_libav_level(av.logging.ERROR)
        av.logging.restore_default_callback()

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Sample the selected work and emit checked, isolated feature parts."""
        from dap.annotations.visual_features.planning import build_work_plans
        from dap.annotations.visual_features.decoder import decode_plan
        from dap.annotations.visual_features.stages import run_parallel_stages

        dataset_id = "ds_" + fingerprint(work["dataset_uri"])[:32]
        plans = build_work_plans(work, dataset_id=dataset_id, sample_fps=self.params["sample_fps"],
                                 sample_all_frames=self.params.get("sample_all_frames", False))
        from dap.annotations.visual_features.storage.writer import FeaturePartWriter
        from dap.annotations.visual_features.storage.batches import build_frames_batch, build_feature_batches
        from dap.annotations.visual_features.qc import validate_output_file

        model_config = importlib.import_module(f"dap.annotations.{self.pipeline}.config")
        validator = getattr(model_config, f"validate_{self.pipeline}_input_size")
        writer = FeaturePartWriter(output, pipeline_name=self.pipeline, dataset_id=dataset_id,
                                   validate_file=partial(validate_output_file, pipeline_name=self.pipeline,
                                                         validate_input_size=validator))
        try:
            result = run_parallel_stages(plans, batch_size=self.params["batch_size"], rows_per_part=self.params["rows_per_part"],
                                         prefetch_batches=self.params["prefetch_batches"], pipeline_label=self.pipeline,
                                         decode_media=partial(decode_plan, source_fps=work["info"]["fps"]),
                                         extractor=self.extractor, writer=writer,
                                         build_frames=partial(build_frames_batch, pipeline_name=self.pipeline),
                                         build_features=build_feature_batches,
                                         inference_lock=self.inference_lock if work.get('_episode_overlap') else None)
            if result.frame_count != sum(len(plan.requests) for plan in plans):
                raise ValueError("Visual feature sampling coverage is incomplete")
            info = writer.info
            if work.get("row_mapping"):
                info.setdefault('annotation', {})['row_mapping'] = work["row_mapping"]["version"]
            return [{"path": item.path.relative_to(output.root).as_posix(),
                     "logical_path": f"{self.pipeline}/{work['dataset_key']}/{item.data_relpath}", "quality_status": "passed",
                     "metadata": {"kind": "parquet_part", "source_data": item.data_relpath, "dense": False,
                                  "camera": work["camera"], "info": info}} for item in result.files]
        except BaseException:
            writer.abort()
            raise

    def close(self) -> None:
        """Release the feature extractor and its VQ model together."""
        self.extractor = None
