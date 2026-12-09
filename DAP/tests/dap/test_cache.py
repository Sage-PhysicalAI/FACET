"""Actual input-cache pinning and eviction under concurrent attempt ownership."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
from unittest.mock import patch

from dap.storage.cache import stage_input
from dap.storage.objects import ObjectStore


def test_cache_reuses_pinned_source_without_downloading(tmp_path: Path) -> None:
    """A second attempt uses the same immutable inode while the first is active."""
    source = ObjectStore(str(tmp_path / "input"))
    reference = source.write("video", b"four")
    stage_input(source, reference, tmp_path / "a/video", tmp_path / "cache", 4)
    (tmp_path / "input/video").unlink()
    stage_input(source, reference, tmp_path / "b/video", tmp_path / "cache", 4)
    assert (tmp_path / "a/video").stat().st_ino == (tmp_path / "b/video").stat().st_ino
    assert (tmp_path / "b/video").read_bytes() == b"four"


def test_cache_cannot_evict_an_active_attempt(tmp_path: Path) -> None:
    """A pinned entry survives pressure; another input safely bypasses the cache."""
    source = ObjectStore(str(tmp_path / "input"))
    first = source.write("one", b"1111")
    second = source.write("two", b"2222")
    stage_input(source, first, tmp_path / "a/video", tmp_path / "cache", 4)
    stage_input(source, second, tmp_path / "b/video", tmp_path / "cache", 4)
    assert (tmp_path / "a/video").read_bytes() == b"1111"
    assert (tmp_path / "b/video").read_bytes() == b"2222"
    assert len(list((tmp_path / "cache").glob("*.object"))) == 1


def test_cache_evicts_only_unpinned_entries(tmp_path: Path) -> None:
    """Completed attempt links release old input capacity for a different source."""
    source = ObjectStore(str(tmp_path / "input"))
    first = source.write("one", b"1111")
    second = source.write("two", b"2222")
    stage_input(source, first, tmp_path / "a/video", tmp_path / "cache", 4)
    (tmp_path / "a/video").unlink()
    stage_input(source, second, tmp_path / "b/video", tmp_path / "cache", 4)
    assert [path.read_bytes() for path in (tmp_path / "cache").glob("*.object")] == [b"2222"]


def test_concurrent_workers_download_the_same_object_once(tmp_path: Path) -> None:
    """Separate attempt paths share one download and one immutable inode."""
    source = ObjectStore(str(tmp_path / 'input'))
    reference = source.write('table.parquet', b'parquet bytes')
    destinations = [tmp_path / f'attempt-{i}/table.parquet' for i in range(8)]
    with patch.object(source, 'download', wraps=source.download) as download:
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(stage_input, source, reference, path, tmp_path / 'cache', 1024)
                       for path in destinations]
            for future in futures:
                future.result()
    assert download.call_count == 1
    assert len({path.stat().st_ino for path in destinations}) == 1


def test_cache_separates_changed_source_versions(tmp_path: Path) -> None:
    """A new version of the same path cannot reuse earlier Parquet bytes."""
    source = ObjectStore(str(tmp_path / 'input'))
    first = source.write('table.parquet', b'old')
    stage_input(source, first, tmp_path / 'a/table', tmp_path / 'cache', 1024)
    second = source.write('table.parquet', b'new')
    stage_input(source, second, tmp_path / 'b/table', tmp_path / 'cache', 1024)
    assert (tmp_path / 'a/table').read_bytes() == b'old'
    assert (tmp_path / 'b/table').read_bytes() == b'new'
    assert len(list((tmp_path / 'cache').glob('*.object'))) == 2


def test_cache_hit_refreshes_lru_before_eviction(tmp_path: Path) -> None:
    """Reading the oldest cached file protects it over a less recently used file."""
    source = ObjectStore(str(tmp_path / 'input'))
    cache = tmp_path / 'cache'
    for key in ['a', 'b']:
        reference = source.write(key, key.encode())
        destination = tmp_path / f'attempt-{key}/table'
        stage_input(source, reference, destination, cache, 2)
        inode = destination.stat().st_ino
        entry = next(path for path in cache.glob('*.object') if path.stat().st_ino == inode)
        os.utime(entry, (1 if key == 'a' else 2,) * 2)
        destination.unlink()
    refreshed = tmp_path / 'refresh/table'
    stage_input(source, source.stat('a'), refreshed, cache, 2)
    refreshed.unlink()
    third = source.write('c', b'c')
    stage_input(source, third, tmp_path / 'attempt-c/table', cache, 2)
    assert {path.read_bytes() for path in cache.glob('*.object')} == {b'a', b'c'}
