"""TransNormal video work with an explicitly retained backend."""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import time
import threading
from pathlib import Path
from typing import Any

from loguru import logger

from dap.contracts import ArtifactWriter


class NormalAnnotator:
    """Render selected episode spans grouped by source video, without a GPU pool."""

    supports_concurrent_requests = True

    def __init__(self) -> None:
        """Initialize model and reversible optimization ownership."""
        self._load_started = time.time()
        self.backend = None
        self._acceleration = ExitStack()
        self.inference_lock = threading.Lock()
        self.report_lock = threading.Lock()

    def setup(self, params: dict[str, Any]) -> None:
        """Load the provisioned model in the assigned worker environment."""
        self.params = params
        from dap.annotations.normal.acceleration import (
            accelerated_inference, fuse_transformer_lora, local_compilation_cache,
            vae_flex_attention,
        )

        with ExitStack() as contexts:
            cache_directory = contexts.enter_context(local_compilation_cache())
            logger.info("Normal resident native cache directory={}", cache_directory)
            from dap.annotations.normal.normal_backends_transnormal import TransNormal2NormalsBackend

            started = time.perf_counter()
            backend = TransNormal2NormalsBackend(base_model=params["base_model"], weights_dir=params["weights_dir"],
                                                dtype=params["dtype"], processing_res=params["processing_res"], device="cuda:0",
                                                seed=params["seed"])
            self.model_load_seconds = time.perf_counter() - started
            started = time.perf_counter()
            if params["fuse_lora"]:
                fuse_transformer_lora(backend.pipe.transformer)
            if params["vae_flex"]:
                contexts.enter_context(vae_flex_attention(True))
            contexts.enter_context(accelerated_inference(backend.pipe))
            self.backend = backend
            self._acceleration = contexts.pop_all()
        self.acceleration_setup_seconds = time.perf_counter() - started
        self._reported_load = False

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> list[dict[str, Any]]:
        """Preserve selected frames and source paths, recording the compacted timeline."""
        from dap.annotations.normal.normal_ops import Intrinsics
        from dap.annotations.normal.video import probe_source, render_video, validate_video

        started = time.perf_counter()
        relative = work["video_path"]
        source = Path(work["local_source"]) / relative
        probe_started = time.perf_counter()
        original = probe_source(source)
        source_probe_seconds = time.perf_counter() - probe_started
        spans = sorted(
            (span["start"], span["stop"], ep["episode_index"], span["episode_start"])
            for ep in work["episodes"] for span in ep["videos"][work["camera"]]
            if span["path"] == relative
        )
        mapping = []
        expected = 0
        previous_stop = 0
        for start, stop, episode_index, episode_start in spans:
            if start < previous_stop or stop <= start:
                raise ValueError("Normal selection has overlapping or invalid source spans")
            mapping.append(dict(episode_index=episode_index, episode_start=episode_start,
                                source_start=start, source_stop=stop,
                                output_start=expected, output_stop=expected + stop - start))
            expected += stop - start
            previous_stop = stop
        if not mapping:
            raise ValueError("Normal work requires selected frames from its source video")
        # Preserve the input-relative file layout for the normal namespace.
        path = output.path(relative)
        timing = render_video(self.backend, source, path, frame_count=expected,
                     frame_ranges=[(start, stop) for start, stop, _, _ in spans], batch_size=self.params["batch_size"],
                     intrinsics=Intrinsics.from_focal(self.params["focal"], original["width"], original["height"]),
                     shape=(original["height"], original["width"], 3), fps=original["fps"],
                     keyframe_interval=self.params["keyframe_interval"], prefetch=self.params["prefetch"],
                     write_depth=self.params["writer_queue_batches"],
                     inference_lock=self.inference_lock if work.get('_episode_overlap') else None)
        validation_started = time.perf_counter()
        details = validate_video(path, frames=expected, shape=(original["height"], original["width"], 3),
                                 fps=original["fps"], max_gop=self.params["keyframe_interval"])
        settings = {key: value for key, value in self.params.items() if key != "model_revision"}
        settings["img_focal"] = settings.pop("focal")
        settings["write_depth"] = settings.pop("writer_queue_batches")
        settings["warmup"] = 0
        logical = f"normal/{work['dataset_key']}/{relative}"
        from dap.media.input import video_input

        prepared_source = video_input(source)
        record = dict(timing or {}, schema_version=1, frame_mapping=mapping,
                      status="complete", input=f"{work['dataset_uri']}/{relative}", video=logical,
                      settings=settings,
                      source_bytes=prepared_source["source"]["size"] if prepared_source else source.stat().st_size,
                      source_mtime_ns=source.stat().st_mtime_ns,
                      output_mtime_ns=path.stat().st_mtime_ns, warmup_calls=[], source_shape=[original["height"], original["width"], 3],
                      source_probe_seconds=source_probe_seconds, source_fps=original["fps"], source_frames=original["frames"], frames=expected,
                      source_frames_method="container_nb_frames" if original["frames"] is not None else "unavailable",
                      video_bytes=path.stat().st_size, gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                      video_probe=details, validation_seconds=time.perf_counter() - validation_started,
                      total_seconds=time.perf_counter() - started)
        report = relative + ".normal.json"
        output.path(report).write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
        with self.report_lock:
            load = dict(model_load_seconds=self.model_load_seconds, acceleration_setup_seconds=self.acceleration_setup_seconds) if not self._reported_load else dict(model_load_seconds=0.0, acceleration_setup_seconds=0.0)
            load.update(started_unix=self._load_started if not self._reported_load else time.time() - record["total_seconds"], finished_unix=time.time())
            self._reported_load = True
        return [{"path": relative, "logical_path": logical, "quality_status": "passed",
                 "metadata": {"kind": "video", "camera": work["camera"], "source_video": relative,
                              "schema_version": 1, "frame_mapping": mapping, "video_info": details}},
                {"path": report, "logical_path": logical + ".normal.json", "quality_status": "passed",
                 "metadata": {"kind": "normal_report", **load}}]

    def close(self) -> None:
        """Restore optimization hooks before releasing the model and runtime."""
        try:
            self._acceleration.close()
        finally:
            self.backend = None
