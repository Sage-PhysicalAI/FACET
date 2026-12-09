"""Bounded loopback access to pinned video bytes for native media readers."""
from __future__ import annotations

from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import socket
import threading
from uuid import uuid4

from dap.contracts import ObjectRef
from dap.storage.objects import ObjectStore


class VideoBytes:
    """Cache source byte blocks while retaining their pinned object identity."""

    block_bytes = 1024 * 1024
    cached_blocks = 16

    def __init__(self, store: ObjectStore, reference: ObjectRef) -> None:
        """Bind one source version and count the bytes actually transferred."""
        self.store = store
        self.reference = reference
        self.transferred = 0
        self.error: Exception | None = None
        self.blocks: OrderedDict[int, bytes] = OrderedDict()
        self.lock = threading.Lock()

    def read(self, position: int, count: int) -> bytes:
        """Return part of one cached block without fetching skipped bytes."""
        with self.lock:
            if self.error is not None:
                raise self.error
            number, offset = divmod(position, self.block_bytes)
            if number not in self.blocks:
                size = min(self.block_bytes, self.reference.size - number * self.block_bytes)
                try:
                    from dap.storage._reader import ObjectReader

                    reader = ObjectReader(self.store, self.reference)
                    reader.seek(number * self.block_bytes)
                    data = bytearray(size)
                    reader.readinto(data)
                except Exception as error:
                    self.error = error
                    raise
                self.transferred += size
                self.blocks[number] = bytes(data)
                while len(self.blocks) > self.cached_blocks:
                    self.blocks.popitem(last=False)
            self.blocks.move_to_end(number)
            return self.blocks[number][offset:offset + count]


class VideoProxy:
    """Serve range requests on loopback without exposing storage credentials.

    Native OpenCV/FFmpeg readers require a URL or filename, not a Python file
    object. This adapter preserves their decoders while pinning every S3 read.
    """

    def __init__(self) -> None:
        """Start one private server for a task's selected camera videos."""
        self.sources: dict[str, VideoBytes] = {}
        self.stop = threading.Event()
        self.connections: set[socket.socket] = set()
        self.connections_lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            """Translate media-reader HTTP requests to bounded pinned reads."""

            protocol_version = "HTTP/1.0"

            def setup(self) -> None:
                """Track native reader connections so task shutdown can close them."""
                super().setup()
                with owner.connections_lock:
                    owner.connections.add(self.connection)

            def finish(self) -> None:
                """Release a completed or cancelled native reader connection."""
                try:
                    super().finish()
                finally:
                    with owner.connections_lock:
                        owner.connections.discard(self.connection)

            def log_message(self, format: str, *args: object) -> None:
                """Keep native transport diagnostics off machine-readable stdout."""

            def do_HEAD(self) -> None:
                """Return metadata without requesting any source payload."""
                self.serve(False)

            def do_GET(self) -> None:
                """Stream requested bytes until the decoder closes its request."""
                self.serve(True)

            def serve(self, has_body: bool) -> None:
                """Serve one single-range request, respecting task shutdown."""
                source = owner.sources.get(self.path)
                if source is None:
                    self.send_error(404)
                    return
                size = source.reference.size
                start, end = 0, size - 1
                header = self.headers.get("Range")
                if header:
                    match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                    if match is None:
                        self.send_error(416)
                        return
                    start = int(match[1])
                    end = min(int(match[2]), end) if match[2] else end
                if start > end or start >= size:
                    self.send_error(416)
                    return
                self.send_response(206 if header else 200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(end - start + 1))
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if has_body:
                    try:
                        while start <= end and not owner.stop.is_set():
                            data = source.read(start, min(64 * 1024, end - start + 1))
                            self.wfile.write(data)
                            start += len(data)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except Exception as error:
                        # VideoBytes retains the source error for the owning task.
                        if source.error is None and not owner.stop.is_set():
                            source.error = error
                        self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False
        self.server.block_on_close = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": .05}, daemon=True)
        self.thread.start()

    def add(self, store: ObjectStore, reference: ObjectRef) -> tuple[str, VideoBytes]:
        """Register a source under an unguessable task-local URL."""
        key = "/" + uuid4().hex
        source = VideoBytes(store, reference)
        self.sources[key] = source
        return f"http://127.0.0.1:{self.server.server_port}{key}", source

    def close(self) -> None:
        """Stop serving and wait for the accept loop to exit."""
        self.stop.set()
        with self.connections_lock:
            for connection in self.connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    # A native decoder can close its socket just before shutdown.
                    continue
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.check()

    def check(self) -> None:
        """Propagate transport/version failures hidden by native decoders."""
        for source in self.sources.values():
            if source.error is not None:
                raise source.error
