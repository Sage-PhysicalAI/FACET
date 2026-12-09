"""Host-wide request slots and start-rate limit shared by pipeline workers."""

from contextlib import contextmanager
import fcntl
import time
from pathlib import Path
from ..storage.artifacts import file_lock


@contextmanager
def request_slot(directory, slots, interval, wait_timeout):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    deadline, held = time.monotonic() + wait_timeout, None
    while held is None:
        for i in range(slots):
            handle = (directory / f"slot-{i}.lock").open("a+b")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = handle
                break
            except BlockingIOError:
                handle.close()
        if held is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("VLM concurrency wait exceeded")
            time.sleep(0.1)
    try:
        with file_lock(directory / "rate.lock"):
            marker = directory / "last-request"
            previous = float(marker.read_text()) if marker.exists() else 0
            delay = max(0, min(interval, interval - (time.time() - previous)))
            if time.monotonic() + delay > deadline:
                raise TimeoutError("VLM rate wait exceeded")
            time.sleep(delay)
            marker.write_text(str(time.time()))
        yield
    finally:
        held.close()
