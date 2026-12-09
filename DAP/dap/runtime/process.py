"""Persistent JSON-line model process with isolated logging and parent monitoring."""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
import signal
import socket
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, TextIO

from dap.contracts import ArtifactWriter, canonical_json, fingerprint
from dap.provenance import code_revision
from dap.runtime.failures import InterruptedModelRequest


def serve(input_stream: TextIO, output_stream: TextIO) -> None:
    """Run setup once, optionally multiplex annotations, and drain before shutdown."""
    annotator: Any = None
    lock = threading.Lock()
    stopped = threading.Event()
    lease: Any = None
    executor: ThreadPoolExecutor | None = None
    capacity: threading.BoundedSemaphore | None = None
    concurrency = 1
    failed = threading.Event()
    failure_owner: str | None = None
    failure_detail: str | None = None

    def request_error(request: dict[str, Any], error: Exception) -> dict[str, Any]:
        """Attribute shared-process failure before waking any interrupted peer."""
        nonlocal failure_owner, failure_detail
        work = request.get('work', {})
        owner = work.get('_failure_owner', work.get('unit_id'))
        with lock:
            if not failed.is_set():
                failure_owner = getattr(error, 'owner', None) or owner
                failure_detail = getattr(error, 'detail', None) or str(error)
            failed.set()
            return {'type': type(error).__name__, 'message': str(error),
                    'owner': failure_owner, 'detail': failure_detail,
                    'interrupted': isinstance(error, InterruptedModelRequest) or bool(
                        owner and failure_owner and owner != failure_owner)}

    def send(value: dict[str, Any]) -> None:
        """Serialize protocol records without mixing concurrent heartbeat bytes."""
        with lock:
            output_stream.write(canonical_json(value).decode() + "\n")
            output_stream.flush()

    def heartbeat() -> None:
        """Report liveness and terminate orphaned models after Actor death."""
        expected_parent = int(os.environ.get("DAP_PARENT_PID", "0"))
        while not stopped.wait(2):
            if expected_parent and os.getppid() != expected_parent:
                os.killpg(os.getpgrp(), signal.SIGTERM)
                return
            send({"event": "heartbeat"})

    def annotate(request: dict[str, Any]) -> None:
        """Reply independently for one episode while retaining its output directory."""
        try:
            if failed.is_set():
                raise InterruptedModelRequest('Shared model failed', failure_owner, failure_detail)
            work = request['work']
            if concurrency > 1:
                work = {**work, '_episode_overlap': True}
            result = annotator.annotate(work, ArtifactWriter(Path(request["output"])))
            response = {"id": request["id"], "result": result}
        except Exception as exc:
            error = request_error(request, exc)
            traceback.print_exc(file=sys.stderr)
            response = {"id": request["id"], "error": error}
        finally:
            if capacity is not None:
                capacity.release()
        send(response)

    def setup(request: dict[str, Any]) -> None:
        """Initialize the annotator once and enable bounded overlap when requested."""
        nonlocal annotator, lease, executor, capacity, concurrency
        if annotator is not None:
            raise ValueError("Runtime is already initialized")
        concurrency = request.get("max_concurrency", 1)
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        directory = os.environ.get("DAP_GPU_LEASE_DIRECTORY")
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if directory and device:
            from filelock import FileLock

            root = Path(directory) / fingerprint(socket.gethostname())
            root.mkdir(parents=True, exist_ok=True)
            lease = FileLock(str(root / f"{fingerprint(device)}.lock"))
            lease.acquire()
        module, name = request["implementation"].split(":", 1)
        from dap.registry import NODES
        from dap.runtime.source_dependencies import check_node_sources

        for spec in NODES.values():
            if spec.implementation == request['implementation']:
                check_node_sources({'type': spec.name, 'params': request['params']},
                                   {'working_dir': str(Path.cwd())})
                break
        annotator = getattr(importlib.import_module(module), name)()
        annotator.setup(request["params"])
        if concurrency > 1:
            if not getattr(annotator, "supports_concurrent_requests", False):
                raise ValueError("Annotator does not support concurrent requests")
            capacity = threading.BoundedSemaphore(concurrency)
            executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="dap-episode")
        send({"id": request["id"], "result": {"ready": True}})

    def submit(request: dict[str, Any]) -> bool:
        """Admit one annotation; return whether the shared model ended serving."""
        if annotator is None:
            raise ValueError("setup must precede annotate")
        if executor is None:
            annotate(request)
            return failed.is_set()
        assert capacity is not None
        if not capacity.acquire(blocking=False):
            raise ValueError("Resident concurrent request capacity exceeded")
        executor.submit(annotate, request)
        return False

    def close(request: dict[str, Any]) -> None:
        """Drain in-flight annotations before releasing the model."""
        nonlocal annotator, executor
        if executor is not None:
            executor.shutdown(wait=True)
            executor = None
        if annotator is not None:
            annotator.close()
            annotator = None
        send({"id": request["id"], "result": {"closed": True}})

    def serve_requests() -> None:
        """Dispatch protocol records until close or the first request-level failure."""
        for line in input_stream:
            request: dict[str, Any] = {}
            try:
                request = json.loads(line)
                operation = request["operation"]
                if failed.is_set() and operation != "close":
                    raise InterruptedModelRequest('Shared model failed', failure_owner, failure_detail)
                if operation == "setup":
                    setup(request)
                elif operation == "annotate":
                    if submit(request):
                        break
                elif operation == "close":
                    close(request)
                    break
                else:
                    raise ValueError(f"Unknown runtime operation: {operation}")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                send({"id": request.get("id"), "error": request_error(request, exc)})
                break

    monitor = threading.Thread(target=heartbeat, name="dap-runtime-heartbeat", daemon=True)
    monitor.start()
    send({"event": "hello", "protocol": 2, "python": list(sys.version_info[:3]), "pid": os.getpid(), "code_revision": code_revision()})
    # stdout redirection is process-global: never enter/exit it per concurrent task.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            serve_requests()
        finally:
            try:
                if executor is not None:
                    executor.shutdown(wait=True)
                if annotator is not None:
                    annotator.close()
            finally:
                if lease is not None:
                    lease.release()
                stopped.set()
                monitor.join(timeout=3)


def main() -> None:
    """Reserve a protocol descriptor, sending even native stdout logs to stderr."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(sys.stdin, protocol)


if __name__ == "__main__":
    main()
