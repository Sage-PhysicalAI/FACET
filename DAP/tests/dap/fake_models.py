"""Explicit model substitutes for process/Ray tests; never registered in production."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from dap.annotations.optical_flow.annotator import OpticalFlowAnnotator
from dap.annotations.depth.annotator import DepthAnnotator
from dap.execution.resident import ResidentClient
from dap.execution.worker import Worker
from dap.registry import definition


class IdleFixture:
    """A resident-only fixture for ownership/deadline tests without model work."""

    def setup(self, params: dict[str, Any]) -> None:
        """Retain only the configured delay for fault injection."""
        self.delay = params.get("delay", 0)

    def annotate(self, work: dict[str, Any], output: Any) -> list[dict[str, Any]]:
        """Block inside a real child process to test timeout and termination."""
        import time

        time.sleep(self.delay)
        return []

    def close(self) -> None:
        """The fixture owns no model handles."""


class ConstantFlow:
    """A known field exercises actual frame pairing, encoding and assembly."""

    def predict(self, sequence: list[np.ndarray]) -> np.ndarray:
        """Return one dx=dy=1 field per consecutive pair."""
        return np.ones((len(sequence) - 1, *sequence[0].shape[:2], 2), dtype=np.float32)

    def prepare_batch(self, sequence: list[np.ndarray]) -> list[np.ndarray]:
        """Retain CPU source frames for the explicit overlap fixture."""
        return sequence

    def predict_prepared(self, sequence: list[np.ndarray]) -> np.ndarray:
        """Use the same deterministic predictions after separated preparation."""
        return self.predict(sequence)


class FlowFixture(OpticalFlowAnnotator):
    """Replace GPU setup only; run the production annotation path."""

    def setup(self, params: dict[str, Any]) -> None:
        """Use an explicit deterministic predictor."""
        self.params = params
        self.backend = ConstantFlow()


class DepthFixture(DepthAnnotator):
    """Use real temporal control and codecs with a deterministic depth model."""

    def setup(self, params: dict[str, Any]) -> None:
        """Predict at 12x16 and exercise restoration to the 24x32 source grid."""
        from dap.annotations.depth import inference as core

        backend = SimpleNamespace(np=np, PROCESS_RES=32, PROCESS_RES_METHOD="test", REF_VIEW_STRATEGY="middle",
                                  estimate_overlap_scale=lambda a, b: 1., blend_overlap_depths=lambda a, b: (a + b) / 2,
                                  depth_output_size=lambda w, h: (16, 12),
                                  quantize_metric_depth=lambda depth: np.clip(depth * 100, 0, 4095).astype(np.uint16))
        core._backend = backend
        self.core = core
        self.backend = backend
        self.model = SimpleNamespace(inference=lambda frames, **kwargs: SimpleNamespace(depth=np.ones((len(frames), 12, 16), dtype=np.float32)))


class FixtureWorker(Worker):
    """Run the actual Worker and resident bridge, substituting model setup only."""

    def __init__(self, config: dict[str, Any], node: dict[str, Any]) -> None:
        """Install an explicit test resident before executing real work."""
        super().__init__(config, node)
        name = "FlowFixture" if node["type"] == "optical_flow" else "DepthFixture"
        implementation = "tests.feature_helpers:FeatureFixture" if node["type"] == "dinov2" else f"tests.dap.fake_models:{name}"
        if node["type"] == "instance_segmentation":
            implementation = "tests.instance_segmentation.file_fixture:InstanceFileFixture"
        runtime = config["environment"]["runtimes"][node["runtime"]]
        params = {**definition(node["type"]).defaults, **node["params"]}
        self.resident = ResidentClient(runtime, implementation, params, 60,
                                       max_concurrency=node.get("max_in_flight_per_worker", 1))


class CrashAfterAcceptanceWorker(FixtureWorker):
    """Kill a real Ray Actor after durable acceptance but before returning to driver."""

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        """The replacement must recover the accepted unit without new inference."""
        import os
        from dap.outputs.publication import accepted

        was_accepted = accepted(self.destination, task["unit_id"], task["signature"]) is not None
        receipt = super().execute(task)
        if not was_accepted:
            os._exit(23)
        return receipt


class WaitForPublishedWorker(FixtureWorker):
    """Require an earlier file to reach business storage before later inference."""

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        """Gate the second dataset on the first publication, then inject failure."""
        import time

        if task["dataset_key"].endswith("schema=two"):
            path = Path(self.config["output"]["root_uri"]) / "optical_flow/task/schema=one/videos/observation.optical_flow.top/chunk-001/file-007.mp4"
            deadline = time.monotonic() + 10
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(.05)
            if not path.exists():
                raise RuntimeError("Earlier file was not published while later work was pending")
            raise RuntimeError("Injected later-file failure after observing earlier publication")
        return super().execute(task)


class NormalFixture:
    """Construct the production normal adapter with a deterministic CPU backend."""

    supports_concurrent_requests = True

    def setup(self, params: dict[str, Any]) -> None:
        """Substitute model inference while retaining decoding and encoding."""
        from dap.annotations.normal.annotator import NormalAnnotator

        self.adapter = NormalAnnotator()
        self.adapter.params = params
        self.adapter.model_load_seconds = 0.0
        self.adapter.acceleration_setup_seconds = 0.0
        self.adapter._reported_load = False
        self.adapter.backend = SimpleNamespace(
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            predict_batch=lambda images, intrinsics: [SimpleNamespace(
                normal=np.tile(np.array([0, 0, 1], np.float32), (*image.shape[:2], 1))) for image in images])
        self.adapter.backend.prepare_batch = lambda images: images
        self.adapter.backend.predict_prepared_batch = self.adapter.backend.predict_batch

    def annotate(self, work: dict[str, Any], output: Any) -> list[dict[str, Any]]:
        """Run the real normal video renderer."""
        return self.adapter.annotate(work, output)

    def close(self) -> None:
        """Release the CPU adapter."""
        self.adapter.close()


class EdgeFixture:
    """Construct the production edge adapter with deterministic CPU masks."""

    supports_concurrent_requests = True

    def setup(self, params: dict[str, Any]) -> None:
        """Substitute neural masks while retaining video and mapping logic."""
        from dap.annotations.edge.annotator import EdgeAnnotator

        self.adapter = EdgeAnnotator()
        self.adapter.args = SimpleNamespace(**{key: value for key, value in params.items() if key != 'model_revision'})
        self.adapter.backend = SimpleNamespace(prepare_batch=lambda images: images,
            enqueue_prepared=lambda images: SimpleNamespace(
                result=lambda: [np.zeros(image.shape[:2], np.uint8) for image in images], prediction_seconds=0.),
            synchronize=lambda: None)
        self.adapter.backend.prepare_cpu_batch = lambda images: (images, None)
        self.adapter.backend.transfer_batch = lambda images, size: images

    def annotate(self, work: dict[str, Any], output: Any) -> list[dict[str, Any]]:
        """Run the real edge decoder, encoder and validator."""
        return self.adapter.annotate(work, output)

    def close(self) -> None:
        """Release the CPU adapter."""
        self.adapter.close()
