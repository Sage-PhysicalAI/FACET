import json

import pytest

from dfp.lerobot.meta import (
    codebase_version_major,
    flatten_feature_names,
    load_meta,
    render_data_path,
)
from dfp.storage.local import LocalStorage

from tests.support.v3fixture import build_v3_dataset, simple_episode


@pytest.fixture()
def v3root(tmp_path):
    build_v3_dataset(tmp_path, [simple_episode(0), simple_episode(1, T=40)])
    return tmp_path


def test_load_meta_happy_path(v3root):
    meta = load_meta(LocalStorage(str(v3root)))
    assert meta.fps == 30.0
    assert [e.episode_index for e in meta.episodes] == [0, 1]
    assert meta.episodes[0].length == 60
    assert meta.episodes[1].dataset_from_index == 60
    assert meta.tasks == {0: "pick and place"}
    assert "meta/info.json" in meta.snapshot


def test_missing_info_json_fails(tmp_path):
    (tmp_path / "meta").mkdir()
    with pytest.raises(Exception, match="meta/info.json"):
        load_meta(LocalStorage(str(tmp_path)))


def test_missing_episode_metadata_fails(v3root):
    episode_meta = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    episode_meta.unlink()
    with pytest.raises(ValueError, match="no episode metadata"):
        load_meta(LocalStorage(str(v3root)))


def test_empty_episode_metadata_fails(v3root):
    import pyarrow.parquet as pq
    import pyarrow as pa

    episode_meta = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(episode_meta)
    pq.write_table(
        pa.table(
            {
                name: column.slice(0, 0)
                for name, column in zip(table.column_names, table.columns)
            }
        ),
        episode_meta,
    )
    with pytest.raises(ValueError, match="contains no episodes"):
        load_meta(LocalStorage(str(v3root)))


def _rewrite_codebase_version(v3root, version):
    info_path = v3root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["codebase_version"] = version
    info_path.write_text(json.dumps(info))


@pytest.mark.parametrize(
    ("value", "major"),
    [("v2.1", 2), ("v3.0", 3), ("3", 3), ("V4.2", 4)],
)
def test_codebase_version_major_accepts_lerobot_version_forms(value, major):
    assert codebase_version_major(value) == major


@pytest.mark.parametrize("value", [None, 3, "", "not-a-version"])
def test_codebase_version_major_rejects_non_versions(value):
    assert codebase_version_major(value) is None


# LeRobot reads this field through packaging.version.parse and compares only the
# major component, so every spelling below is the same version upstream.
@pytest.mark.parametrize("version", ["v3.0", "3.0", "v3", "V3.0", "3.0.1"])
def test_pep440_equivalent_v3_versions_accepted(v3root, version):
    _rewrite_codebase_version(v3root, version)
    assert load_meta(LocalStorage(str(v3root))).fps > 0


@pytest.mark.parametrize("version", ["v2.1", "v4.0", "", "not-a-version", 3.0, None])
def test_non_v3_codebase_rejected(v3root, version):
    _rewrite_codebase_version(v3root, version)
    with pytest.raises(ValueError, match="codebase_version"):
        load_meta(LocalStorage(str(v3root)))


@pytest.mark.parametrize("fps", [True, "30", float("nan"), 0, -1.0])
def test_fps_must_be_finite_positive_number(v3root, fps):
    info_path = v3root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["fps"] = fps
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="fps must be a finite number > 0"):
        load_meta(LocalStorage(str(v3root)))


@pytest.mark.parametrize(
    ("field", "bad", "match"),
    [
        ("episode_index", 1.5, "episode_index must be an integer"),
        ("episode_index", True, "episode_index must be an integer"),
        ("episode_index", -1, "episode_index must be >= 0"),
        ("data/chunk_index", -1, "data/chunk_index must be >= 0"),
        ("data/file_index", -1, "data/file_index must be >= 0"),
        ("dataset_from_index", -1, "dataset_from_index must be >= 0"),
        ("length", 0, "length must be >= 1"),
    ],
)
def test_episode_metadata_integer_fields_are_strict(v3root, field, bad, match):
    import pyarrow.parquet as pq
    import pyarrow as pa

    path = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data = pq.read_table(path).to_pydict()
    data[field] = [bad] * len(data[field])
    pq.write_table(pa.table(data), path)
    with pytest.raises(ValueError, match=match):
        load_meta(LocalStorage(str(v3root)))


def test_episode_metadata_to_must_be_greater_than_from(v3root):
    import pyarrow.parquet as pq
    import pyarrow as pa

    path = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data = pq.read_table(path).to_pydict()
    data["dataset_to_index"] = list(data["dataset_from_index"])
    pq.write_table(pa.table(data), path)
    with pytest.raises(ValueError, match="must be greater"):
        load_meta(LocalStorage(str(v3root)))


def test_episode_metadata_column_lengths_must_match(v3root, monkeypatch):
    store = LocalStorage(str(v3root))
    original = store.read_parquet

    class BadTable:
        def to_pydict(self):
            return {
                "episode_index": [0, 1],
                "data/chunk_index": [0],
                "data/file_index": [0, 0],
                "dataset_from_index": [0, 60],
                "dataset_to_index": [60, 100],
                "length": [60, 40],
            }

    def malformed(relpath, *args, **kwargs):
        if relpath.startswith("meta/episodes/"):
            return BadTable()
        return original(relpath, *args, **kwargs)

    monkeypatch.setattr(store, "read_parquet", malformed)
    with pytest.raises(ValueError, match="inconsistent lengths"):
        load_meta(store)


def test_length_invariant_enforced(v3root):
    # Corrupt the declared length without changing the dataset bounds.
    import pyarrow.parquet as pq
    import pyarrow as pa

    p = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(p).to_pydict()
    t["length"][0] += 1
    pq.write_table(pa.table(t), p)
    with pytest.raises(ValueError, match="length"):
        load_meta(LocalStorage(str(v3root)))


def test_duplicate_episode_policies(v3root):
    import pyarrow.parquet as pq
    import pyarrow as pa

    p = v3root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(p).to_pydict()
    for k in t:
        t[k].append(t[k][0])  # Duplicate the first episode index.
    pq.write_table(pa.table(t), p)
    store = LocalStorage(str(v3root))
    with pytest.raises(ValueError, match="duplicate"):
        load_meta(store, duplicate_episode_policy="error")
    first = load_meta(store, duplicate_episode_policy="first")
    last = load_meta(store, duplicate_episode_policy="last")
    assert len(first.episodes) == len(last.episodes) == 2


def test_flatten_names_three_forms():
    assert flatten_feature_names({"shape": [2]}, 2) == ["col0", "col1"]
    assert flatten_feature_names({"names": ["a", "b"]}, 2) == ["a", "b"]
    nested = {"names": {"arm": ["j0", "j1"], "hand": ["grip"]}}
    assert flatten_feature_names(nested, 3) == ["arm.j0", "arm.j1", "hand.grip"]


def test_duplicate_listing_rejected(v3root, monkeypatch):
    # Duplicate object listings must be rejected while building the snapshot.
    store = LocalStorage(str(v3root))
    orig = store.list_objects
    monkeypatch.setattr(
        store, "list_objects", lambda prefix, suffix=None: orig(prefix, suffix) * 2
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_meta(store)


def test_render_data_path_safety():
    assert (
        render_data_path(
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", 0, 2
        )
        == "data/chunk-000/file-002.parquet"
    )
    with pytest.raises(ValueError):
        render_data_path("../{chunk_index}/{file_index}", 0, 0)


@pytest.mark.parametrize(
    "template",
    [
        "data/{unknown}.parquet",
        "data/{chunk_index.__class__}.parquet",
        "data/{chunk_index!r}.parquet",
        "data/{chunk_index:{file_index}d}.parquet",
        "data/{chunk_index:03x}.parquet",
    ],
)
def test_render_data_path_rejects_unsafe_or_noninteger_fields(template):
    with pytest.raises(ValueError, match="data_path template"):
        render_data_path(template, 0, 0)
