from dataclasses import dataclass
import multiprocessing
from pathlib import Path

import pytest

from dfp.storage.artifacts import GeneratedCache, ObjectCache
from dfp.storage.base import ObjectInfo


@dataclass
class Remote:
    gate: object = None
    started: object = None
    fail: bool = False
    _bucket: str = "test"

    def _key(self, path):
        return path

    def provenance(self):
        return {}

    def stat(self, path):
        return ObjectInfo(path, 8, "v1", None, None)

    def download_to(self, path, out, expect=None):
        if self.started is not None:
            self.started.put(path)
        if self.gate is not None:
            assert self.gate.wait(10)
        elif path == "dead":
            import time

            time.sleep(30)
        out.write(b"12345678")
        if self.fail:
            raise RuntimeError("interrupted download")


def read_remote(directory, path, gate, started, finished, budget=64):
    try:
        with ObjectCache(directory, budget).local_file(
            Remote(gate, started), path
        ) as file:
            finished.put((path, file.read_bytes()))
    except Exception as exc:
        finished.put((path, str(exc)))


def start(ctx, directory, path, gate, started, finished, budget=64):
    process = ctx.Process(
        target=read_remote, args=(str(directory), path, gate, started, finished, budget)
    )
    process.start()
    return process


def stop(processes, gate):
    if gate is not None:
        gate.set()
    for process in processes:
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)


def test_distinct_downloads_overlap_and_cache_hits_do_not_wait(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    gate, started, finished = ctx.Event(), ctx.Queue(), ctx.Queue()
    with ObjectCache(tmp_path, 64).local_file(Remote(), "cached"):
        pass
    processes = []
    try:
        processes.append(start(ctx, tmp_path, "a", gate, started, finished))
        assert started.get(timeout=5) == "a"
        processes.append(start(ctx, tmp_path, "b", gate, started, finished))
        assert started.get(timeout=5) == "b"
        processes.append(start(ctx, tmp_path, "cached", gate, started, finished))
        assert finished.get(timeout=5) == ("cached", b"12345678")
        gate.set()
        assert {finished.get(timeout=5)[0] for _ in range(2)} == {"a", "b"}
    finally:
        stop(processes, gate)


def test_same_object_downloaded_once(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    gate, started, finished = ctx.Event(), ctx.Queue(), ctx.Queue()
    processes = []
    try:
        processes.append(start(ctx, tmp_path, "same", gate, started, finished))
        assert started.get(timeout=5) == "same"
        processes.append(start(ctx, tmp_path, "same", gate, started, finished))
        gate.set()
        for _ in range(2):
            assert finished.get(timeout=5) == ("same", b"12345678")
        from queue import Empty

        with pytest.raises(Empty):
            started.get(timeout=0.2)
    finally:
        stop(processes, gate)


def test_abandoned_reservation_reclaimed_after_worker_dies(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    gate, started, finished = ctx.Event(), ctx.Queue(), ctx.Queue()
    process = start(ctx, tmp_path, "dead", None, started, finished, budget=8)
    try:
        assert started.get(timeout=5) == "dead"
        assert list(tmp_path.glob("*.reserve"))
        process.terminate()
        process.join(5)
        with ObjectCache(tmp_path, 8).local_file(Remote(), "next") as file:
            assert file.read_bytes() == b"12345678"
        assert not list(tmp_path.glob("*.reserve"))
        assert not list(tmp_path.glob("*.part-*"))
    finally:
        stop([process], None)


def test_failed_download_cleans_up_and_active_reader_is_not_evicted(tmp_path):
    cache = ObjectCache(tmp_path, 8)
    with pytest.raises(RuntimeError):
        with cache.local_file(Remote(fail=True), "failed"):
            pass
    assert not list(tmp_path.glob("*.reserve"))
    assert not list(tmp_path.glob("*.part-*"))
    with cache.local_file(Remote(), "active") as file:
        with pytest.raises(ValueError, match="files in use"):
            with cache.local_file(Remote(), "other"):
                pass
        assert file.read_bytes() == b"12345678"


def test_generated_cache_reuses_evicts_and_pins(tmp_path):
    cache = GeneratedCache(tmp_path, 8, ".npz")
    calls = []

    def build(path):
        calls.append(path)
        path.write_bytes(b"12345678")

    with cache.get("a", build) as a:
        with cache.get("a", build) as b:
            assert a == b
        with pytest.raises(ValueError, match="files in use"):
            with cache.get("b", build):
                pass
        assert a.read_bytes() == b"12345678"
    with cache.get("b", build):
        pass
    assert not (tmp_path / "a.npz").exists()
    assert not list(tmp_path.glob("*.part-*"))
