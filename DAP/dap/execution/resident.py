"""Controller-side lifecycle for a model process in its own Python environment."""

from __future__ import annotations

import json
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from dap.contracts import canonical_json
from dap.provenance import code_revision
from dap.runtime.environment import model_environment
from dap.runtime.failures import InterruptedModelRequest, ModelRequestError


class ResidentClient:
    """Own one Annotator process and route bounded concurrent requests by ID."""

    def __init__(self, runtime: dict[str, Any], implementation: str, params: dict[str, Any], timeout: int, *, lease_directory: Path | None = None, max_concurrency: int = 1) -> None:
        """Start the assigned interpreter and complete protocol/setup handshakes."""
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.timeout = timeout
        self.slots = threading.BoundedSemaphore(max_concurrency)
        self.pending: dict[str, Future[Any]] = {}
        self.request_lock = threading.Lock()
        self.termination_lock = threading.Lock()
        self.failure: RuntimeError | None = None
        self.failure_owner: str | None = None
        self.failure_detail: str | None = None
        self.is_terminated = False
        self.messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        directory = str(Path(runtime["working_dir"]).expanduser().resolve())
        env = model_environment(runtime["python"], directory, runtime.get("env"))
        env.setdefault('PYTHONFAULTHANDLER', '1')
        env["DAP_PARENT_PID"] = str(os.getpid())
        if lease_directory is not None:
            env["DAP_GPU_LEASE_DIRECTORY"] = str(lease_directory)
        self.process = subprocess.Popen([runtime["python"], "-m", "dap.runtime.process"], cwd=directory, env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        bufsize=1, start_new_session=True)
        self.reader = threading.Thread(target=self._read_messages, name="dap-resident-reader", daemon=True)
        self.reader.start()
        try:
            hello = self._receive(time.monotonic() + min(timeout, 60))
            if hello.get("event") != "hello" or hello.get("protocol") != 2:
                raise RuntimeError("Incompatible resident protocol")
            if hello.get("code_revision") != code_revision():
                raise RuntimeError("Model process code differs from controller checkout")
            self.hello = hello
            self.request("setup", implementation=implementation, params=params, max_concurrency=max_concurrency)
        except BaseException:
            self.terminate()
            raise

    def _fail_pending(self, error: RuntimeError) -> None:
        """Wake every waiter when the shared transport can no longer reply."""
        with self.request_lock:
            if self.failure_owner is not None:
                error = InterruptedModelRequest(str(error), self.failure_owner, self.failure_detail)
            self.failure = error
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)
            self.pending.clear()

    def _read_messages(self) -> None:
        """Route responses to their owner; heartbeat never extends deadlines."""
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in self.process.stdout:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    self._fail_pending(RuntimeError("Invalid JSON from model process"))
                    return
                if value.get("event") == "hello":
                    self.messages.put(value)
                    continue
                if value.get("event") == "heartbeat":
                    continue
                with self.request_lock:
                    future = self.pending.pop(value.get("id"), None)
                if future is None:
                    self._fail_pending(RuntimeError("Model response ID does not match request"))
                    return
                if "error" in value:
                    error = value['error']
                    if self.failure_owner is None:
                        self.failure_owner = error.get('owner')
                        self.failure_detail = error.get('detail', error['message'])
                    exception = InterruptedModelRequest if error.get('interrupted') else ModelRequestError
                    future.set_exception(exception(f"Model request failed: {error['message']}",
                                                   error.get('owner'), error.get('detail')))
                elif "result" in value:
                    future.set_result(value["result"])
                else:
                    future.set_exception(RuntimeError("Model response has no result"))
        except Exception as error:
            logger.exception('Model response reader failed pid={}', self.process.pid)
            self._fail_pending(RuntimeError(f'Model response reader failed: {type(error).__name__}: {error}'))
        finally:
            if self.failure is None:
                try:
                    status = self.process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    status = None
                message = (f'Model protocol closed while process is still alive pid={self.process.pid}'
                           if status is None else
                           f'Model process exited pid={self.process.pid} exit_code={status}')
                if status is not None and status < 0:
                    message += f' signal={signal.Signals(-status).name}'
                self._fail_pending(RuntimeError(message))
            self.messages.put(None)

    def _receive(self, deadline: float) -> dict[str, Any]:
        """Wait with a total deadline; heartbeat does not extend hung-task limits."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Model process exceeded its task timeout")
        try:
            message = self.messages.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError("Model process exceeded its task timeout") from exc
        if message is None:
            raise RuntimeError("Model process exited before completing its request")
        return message

    def request(self, operation: str, **payload: Any) -> Any:
        """Submit a bounded request and await only its response, even out of order."""
        deadline = time.monotonic() + self.timeout
        if not self.slots.acquire(timeout=self.timeout):
            raise TimeoutError("Model request exceeded its queue timeout")
        request_id = uuid4().hex
        future: Future[Any] = Future()
        try:
            with self.request_lock:
                if self.failure is not None:
                    raise self.failure
                assert self.process is not None and self.process.stdin is not None
                self.pending[request_id] = future
                try:
                    self.process.stdin.write(canonical_json({"id": request_id, "operation": operation, **payload}).decode() + "\n")
                    self.process.stdin.flush()
                except (OSError, ValueError):
                    self.pending.pop(request_id, None)
                    raise
            try:
                return future.result(timeout=max(0, deadline - time.monotonic()))
            except FutureTimeoutError as exc:
                # Attribute the timeout before termination wakes peer requests.
                with self.request_lock:
                    if self.failure_owner is None:
                        work = payload.get('work', {})
                        self.failure_owner = work.get('_failure_owner') or work.get('unit_id')
                        self.failure_detail = 'Model process exceeded its task timeout'
                self.terminate()
                raise TimeoutError("Model process exceeded its task timeout") from exc
        finally:
            self.slots.release()

    def terminate(self) -> None:
        """Reap the resident and all its subprocesses after failure or shutdown."""
        with self.termination_lock:
            if not self.is_terminated:
                self._terminate_process()
                self.is_terminated = True

    def _terminate_process(self) -> None:
        """Reap the process group while holding the single teardown lock."""
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)
        # The leader may already have exited while a child still holds CUDA memory.
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.reader.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()

    def close(self) -> None:
        """Request graceful model cleanup, then ensure the whole process group exits."""
        with self.request_lock:
            has_pending = bool(self.pending)
        if has_pending:
            # A close request cannot acquire a slot held by a hung inference.
            self.terminate()
            return
        try:
            if self.process is not None and self.process.poll() is None:
                self.request("close")
        except (RuntimeError, BrokenPipeError, TimeoutError) as exc:
            logger.warning("Resident cleanup required termination: {}", exc)
        finally:
            self.terminate()
