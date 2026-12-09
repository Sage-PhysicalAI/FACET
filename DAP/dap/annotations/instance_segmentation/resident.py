"""Per-GPU inference processes, owned by one annotation worker.

Usage: ResidentClient(python, "sam").request({"jobs": [...]})
The CLI is an internal JSON-lines pipe server, not a network service.
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import threading
from _thread import LockType
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from dap.runtime.environment import model_environment

ROOT = Path(__file__).resolve().parents[3]


def stop_process(process: subprocess.Popen[str]) -> None:
    """Reap an inference child when its owning multiprocessing worker exits."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    if process.stdin is not None:
        process.stdin.close()
    if process.stdout is not None:
        process.stdout.close()


class ResidentClient:
    """Reuse one interpreter and model across requests on an assigned GPU."""

    def __init__(self, python: str, kind: str, *, request_lock: LockType | None = None) -> None:
        """Start a model server with the scheduler-assigned GPU mask unchanged."""
        self.request_lock = request_lock if request_lock is not None else threading.Lock()
        env = model_environment(python, str(ROOT))
        gpu = env.get("CUDA_VISIBLE_DEVICES", "")
        env.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1",
                   GROUP_RANK="0", LOCAL_WORLD_SIZE="1", PYTHONUNBUFFERED="1")
        if kind == "sam":
            resources = Path(env.get("ANNO_RESOURCE_ROOT", str(ROOT)))
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [
                str(resources / "third_party/sam3"), str(ROOT), env.get("PYTHONPATH", ""),
            ]))
        env.setdefault("OMP_NUM_THREADS", "4")
        log = tempfile.NamedTemporaryFile(prefix=f"iseg-{kind}-gpu{gpu}-", suffix=".log", delete=False)
        # Retain diagnostics even when a model exits before sending its response.
        self.log_path = Path(log.name)
        with open(self.log_path, "a") as stream:
            self.process = subprocess.Popen(
                [python, "-m", "dap.annotations.instance_segmentation.resident", kind, str(os.getpid())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stream,
                text=True, env=env, bufsize=1,
            )
        log.close()
        self._finalizer = Finalize(self, stop_process, args=(self.process,), exitpriority=10)
        logger.info("Resident {} GPU={} pid={} log={}", kind, gpu,
                    self.process.pid, self.log_path)

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Serialize this model's pipe exchange through completed GPU offload."""
        with self.request_lock:
            return self._request(payload)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one request and surface model failures with the diagnostic path."""
        if self.process.poll() is not None:
            raise RuntimeError(f"resident exited ({self.process.returncode}): {self.log_path}")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except BrokenPipeError as exc:
            self.close()
            raise RuntimeError(f"resident pipe closed: {self.log_path}") from exc
        if not line:
            self.close()
            raise RuntimeError(f"resident exited without response: {self.log_path}")
        response = json.loads(line)
        if not response["ok"]:
            self.close()
            raise RuntimeError(f"resident inference failed: {response['error']}\n{self.log_path}")
        logger.info("Resident request seconds={:.3f} log={}", response["seconds"], self.log_path)
        return response

    def close(self) -> None:
        """Stop the resident child explicitly."""
        self._finalizer()


class WindowFrameCache:
    """Keep only the current window's CPU tensor, never tracking state.

    SAM's loader returns a preprocessed tensor. Session construction only reads
    this tensor; every prompt still constructs fresh independent tracking state.
    Window-major execution keeps the memory bound independent of episode length.
    """

    def __init__(self, loader: Callable[..., Any]) -> None:
        """Wrap the installed SAM loader, preserving its preprocessing exactly."""
        self.loader = loader
        self.key: Any = None
        self.value: Any = None
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        """Release the previous CPU window before decoding another one."""
        self.key = None
        self.value = None

    def __call__(self, **kwargs: Any) -> Any:
        """Cache synchronous CPU image folders by their source file signatures."""
        source = Path(kwargs["resource_path"])
        if not source.is_dir() or not kwargs.get("offload_video_to_cpu") or kwargs.get("async_loading_frames"):
            return self.loader(**kwargs)
        paths = [path for path in source.iterdir()
                 if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        try:
            paths.sort(key=lambda path: int(path.stem))
        except ValueError:
            paths.sort()
        paths = [path.resolve() for path in paths]
        signature = tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns)
                          for path in paths)
        settings = json.dumps({k: v for k, v in kwargs.items() if k != "resource_path"}, sort_keys=True)
        key = (signature, settings)
        if key == self.key:
            self.hits += 1
            return self.value
        self.clear()
        started = time.monotonic()
        self.value = self.loader(**kwargs)
        self.key = key
        self.misses += 1
        logger.info("Frame decode frames={} seconds={:.3f}", len(paths), time.monotonic() - started)
        return self.value


class SamRuntime:
    """Reuse SAM weights across windows, prompts and episodes on one GPU."""

    def __init__(self) -> None:
        """Install a worker-local cache at SAM's frame-loading call site."""
        from sam3.model import sam3_multiplex_tracking

        self.frames = WindowFrameCache(sam3_multiplex_tracking.load_resource_as_video_frames)
        sam3_multiplex_tracking.load_resource_as_video_frames = self.frames
        self.predictor: Any = None
        self.settings: Any = None

    def predictor_factory(self, **kwargs: Any) -> Any:
        """Load weights once; reject incompatible changes within one worker."""
        if self.predictor is None:
            from sam3.model_builder import build_sam3_multiplex_video_predictor

            started = time.monotonic()
            self.predictor = build_sam3_multiplex_video_predictor(**kwargs)
            self.settings = kwargs
            logger.info("SAM model load seconds={:.3f}", time.monotonic() - started)
        elif kwargs != self.settings:
            raise ValueError("SAM model settings changed within a resident worker")
        return self.predictor

    def __call__(self, request: dict[str, Any]) -> None:
        """Run all prompt jobs window by window, then stitch each prompt."""
        from dap.annotations.instance_segmentation.tracking import sam as tracking

        jobs = request["jobs"]
        windows = request["windows"]
        if windows < 1:
            raise ValueError("windows must be positive")
        if self.predictor is not None:
            self.predictor.model.to("cuda")
        try:
            for index in range(windows):
                for job in jobs:
                    tracking.main(job + ["--window_shard_count", str(windows),
                                         "--window_shard_index", str(index)], self.predictor_factory)
                self.frames.clear()
            if windows > 1:
                for job in jobs:
                    tracking.main(job + ["--assemble_only"], self.predictor_factory)
        finally:
            self.frames.clear()
            if self.predictor is not None:
                # Free tracking state even after an interrupted prompt. Keep
                # weights in host RAM while the VLM uses this GPU next episode.
                for session in list(self.predictor._all_inference_states):
                    self.predictor.handle_request({"type": "close_session", "session_id": session})
                self.predictor.model.to("cpu")
                import torch

                torch.cuda.empty_cache()
            logger.info("Frame cache hits={} misses={}", self.frames.hits, self.frames.misses)


class VlmRuntime:
    """Keep Qwen weights and processor in memory, parking weights on CPU idle."""

    def __init__(self) -> None:
        """Initialize lazy model storage."""
        self.model: Any = None
        self.processor: Any = None
        self.model_path: str | None = None

    def model_factory(self, path: str) -> tuple[Any, Any]:
        """Load once on CPU and transfer to the assigned GPU for generation."""
        if self.model is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            started = time.monotonic()
            self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                path, trust_remote_code=True, torch_dtype="auto", device_map="cpu")
            self.model_path = path
            logger.info("VLM model load seconds={:.3f}", time.monotonic() - started)
        elif self.model_path != path:
            raise ValueError("VLM model path changed within a resident worker")
        self.model.to("cuda")
        return self.processor, self.model

    def __call__(self, request: dict[str, Any]) -> None:
        """Generate one episode inventory and release GPU memory afterwards."""
        from dap.annotations.instance_segmentation import inventory

        try:
            inventory.main(request["argv"], self.model_factory)
        finally:
            if self.model is not None:
                self.model.to("cpu")
                import torch

                torch.cuda.empty_cache()


def serve(kind: str, owner: int) -> None:
    """Serve a private pipe and die if the annotation worker is killed."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot set parent-death signal")
    if os.getppid() != owner:
        return
    # Reserve a duplicate pipe descriptor for responses. Native libraries may
    # write directly to fd 1; route those writes into the diagnostic log too.
    with os.fdopen(os.dup(1), "w", buffering=1) as responses:
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        runtime = {"sam": SamRuntime, "vlm": VlmRuntime}[kind]()
        for line in sys.stdin:
            started = time.monotonic()
            try:
                runtime(json.loads(line))
            except (Exception, SystemExit):
                error = traceback.format_exc()
                logger.error(error)
                responses.write(json.dumps({"ok": False, "error": error}) + "\n")
                return
            responses.write(json.dumps({"ok": True, "seconds": time.monotonic() - started}) + "\n")


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]))
