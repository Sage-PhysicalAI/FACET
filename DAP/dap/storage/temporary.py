"""Owned attempt directories with bounded handling of nonempty cleanup races."""
from __future__ import annotations

from contextlib import contextmanager
import errno
from pathlib import Path
import tempfile
import time
from typing import Iterator

from loguru import logger


@contextmanager
def attempt_directory(parent: Path) -> Iterator[Path]:
    """Remove one owned attempt, retrying only ENOTEMPTY from directory cleanup.

    Distributed filesystems can report a nonempty directory after its entries
    were removed. A cleanup race must not immediately turn accepted annotations
    into a failed task. Retry for at most 1.5 seconds; persistent errors still
    propagate, and unrelated directories and accepted artifacts are never removed.

    Args:
        parent: Configured scratch directory for this worker's attempts.

    Yields:
        A unique directory owned exclusively by the current attempt.

    Raises:
        OSError: Cleanup fails persistently or reports an unrelated filesystem error.
    """
    temporary = tempfile.TemporaryDirectory(prefix='attempt-', dir=parent)
    try:
        yield Path(temporary.name)
    finally:
        for attempt in range(5):
            try:
                temporary.cleanup()
                break
            except OSError as error:
                if error.errno != errno.ENOTEMPTY or attempt == 4:
                    raise
                delay = 0.1 * 2 ** attempt
                logger.warning('Retrying attempt cleanup path={} errno={} retry={} delay_seconds={}',
                               temporary.name, error.errno, attempt + 1, delay)
                time.sleep(delay)
