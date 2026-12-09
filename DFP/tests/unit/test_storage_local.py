import json
import os

import pytest

from dfp.storage.base import (
    DatasetChangedError,
    ObjectMissingError,
    StorageError,
    validate_relpath,
)
from dfp.storage.local import LocalStorage


@pytest.fixture()
def store(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text('{"fps": 30}')
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"PARQUET")
    return LocalStorage(str(tmp_path))


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "/abs/path",
        "a\\b",
        "../x",
        "a/../b",
        "a/..",
        "..",
        "./a",
        "a//b",
    ],
)
def test_validate_relpath_rejects(bad):
    with pytest.raises(ValueError):
        validate_relpath(bad)


def test_validate_relpath_accepts_canonical():
    assert validate_relpath("meta/info.json") == "meta/info.json"


def test_exists_stat_and_missing(store):
    assert store.exists("meta/info.json")
    assert not store.exists("meta/nope.json")
    info = store.stat("meta/info.json")
    assert info.relpath == "meta/info.json" and info.size > 0
    assert info.etag is None and info.version_id is None
    assert info.mtime_ns is not None and info.inode is not None
    with pytest.raises(ObjectMissingError):
        store.stat("meta/nope.json")


def test_list_objects_prefix_suffix(store):
    objs = store.list_objects("data/", suffix=".parquet")
    assert [o.relpath for o in objs] == ["data/chunk-000/file-000.parquet"]


def test_get_json_and_bytes(store):
    assert store.get_json("meta/info.json")["fps"] == 30
    assert store.get_bytes("data/chunk-000/file-000.parquet") == b"PARQUET"


def test_short_read_is_not_silently_accepted(store, monkeypatch):
    monkeypatch.setattr("dfp.storage.local.os.read", lambda fd, size: b"")
    with pytest.raises(StorageError, match="short read"):
        store.get_bytes("data/chunk-000/file-000.parquet")


def test_conditional_read_detects_replacement(store, tmp_path):
    expect = store.stat("meta/info.json")
    # Replace the inode after the snapshot but before the conditional read.
    repl = tmp_path / "meta" / "info.json.new"
    repl.write_text('{"fps": 99}')
    os.replace(repl, tmp_path / "meta" / "info.json")
    with pytest.raises(DatasetChangedError):
        store.get_bytes("meta/info.json", expect=expect)


def test_conditional_read_passes_when_unchanged(store):
    expect = store.stat("meta/info.json")
    assert json.loads(store.get_bytes("meta/info.json", expect=expect))["fps"] == 30


def test_conditional_read_detects_disappeared_object(store, tmp_path):
    expect = store.stat("meta/info.json")
    (tmp_path / "meta" / "info.json").unlink()
    with pytest.raises(DatasetChangedError, match="disappeared"):
        store.get_bytes("meta/info.json", expect=expect)


def test_max_object_bytes(tmp_path):
    (tmp_path / "big.bin").write_bytes(b"x" * 100)
    small = LocalStorage(str(tmp_path), max_object_bytes=10)
    with pytest.raises(Exception, match="max_object_bytes"):
        small.get_bytes("big.bin")


def test_parquet_optional_columns_do_not_narrow_read_all(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "table.parquet"
    pq.write_table(pa.table({"a": [1], "b": [2]}), path)
    table = LocalStorage(str(tmp_path)).read_parquet(
        "table.parquet", optional_columns=["a"]
    )
    assert table.column_names == ["a", "b"]


def test_escape_via_symlink_rejected(store, tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret")
    os.symlink(outside, tmp_path / "meta" / "link.txt")
    with pytest.raises(ValueError, match="root"):
        store.get_bytes("meta/link.txt")


def test_list_objects_skips_symlink_escape(store, tmp_path):
    outside = tmp_path.parent / "outside2.txt"
    outside.write_text("secret")
    os.symlink(outside, tmp_path / "meta" / "leak.txt")
    rels = [o.relpath for o in store.list_objects("meta")]
    assert "meta/leak.txt" not in rels


def test_list_dirs_skips_symlinked_directory_escape(store, tmp_path):
    """Breaks if a listed name is one every later read rejects as an escape."""
    outside = tmp_path.parent / "outside_dir"
    outside.mkdir()
    (tmp_path / "inside_dir").mkdir()
    os.symlink(outside, tmp_path / "leak_dir")

    assert store.list_dirs("") == ["data", "inside_dir", "meta"]
