import numpy as np
import pytest

from dfp.lerobot.meta import load_meta
from dfp.lerobot.reader import EpisodeReadError, read_file_episodes
from dfp.lerobot.signals import SignalSpec, derive_layout
from dfp.storage.local import LocalStorage

from tests.support.v3fixture import build_v3_dataset, simple_episode


def _setup(tmp_path, **kw):
    build_v3_dataset(tmp_path, [simple_episode(0, T=60), simple_episode(1, T=40)], **kw)
    store = LocalStorage(str(tmp_path))
    meta = load_meta(store)
    specs = {
        "state": SignalSpec(source_key="observation.state"),
        "action": SignalSpec(source_key="action"),
    }
    from dfp.lerobot.meta import flatten_feature_names

    layouts = {
        name: derive_layout(spec, flatten_feature_names(meta.features[spec.source_key]))
        for name, spec in specs.items()
    }
    return store, meta, specs, layouts


def test_read_single_file_two_episodes(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    out = read_file_episodes(store, meta, specs, layouts, meta.episodes)
    ep0, ep1 = out[0], out[1]
    assert ep0.length == 60 and ep1.length == 40
    assert ep0.signals["state"].shape == (60, 7)
    assert ep0.signals["state"].dtype == np.float64
    assert ep0.fps == 30.0
    assert ep0.roles["state"][-1] == "gripper"
    with pytest.raises(ValueError, match="read-only"):
        ep0.signals["state"][0, 0] = 1.0
    with pytest.raises(TypeError):
        ep0.signals["new"] = np.zeros((1, 1))


def test_reader_exposes_precanonical_raw_as_read_only(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    episode = read_file_episodes(store, meta, specs, layouts, meta.episodes)[0]
    assert set(episode.raw) == {"action", "state"}
    assert episode.raw["state"].shape == (60, 7)
    assert episode.raw["state"].dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        episode.raw["state"][0, 0] = 4.0
    with pytest.raises(TypeError):
        episode.raw["new"] = np.zeros((1, 1))


def test_reader_raw_precedes_include_scale_and_canonicalization(tmp_path):
    store, meta, _, _ = _setup(tmp_path)
    from dfp.lerobot.meta import flatten_feature_names
    from dfp.lerobot.signals import OrientationGroupSpec

    specs = {
        "state": SignalSpec(
            source_key="observation.state",
            include_dims=[0, 1, 2],
            scale=[2.0, 2.0, 2.0],
            orientation=[OrientationGroupSpec([0, 1, 2], "rpy")],
        )
    }
    layouts = {
        "state": derive_layout(
            specs["state"],
            flatten_feature_names(meta.features["observation.state"]),
        )
    }
    episode = read_file_episodes(store, meta, specs, layouts, [meta.episodes[0]])[0]
    assert episode.raw["state"].shape == (60, 7)
    assert episode.signals["state"].shape == (60, 3)


def test_reader_pushes_down_required_and_optional_columns(tmp_path, monkeypatch):
    store, meta, specs, layouts = _setup(tmp_path)
    calls = []
    original = store.read_parquet

    def recording(relpath, columns=None, **kwargs):
        calls.append((relpath, columns, kwargs.get("optional_columns")))
        return original(relpath, columns=columns, **kwargs)

    monkeypatch.setattr(store, "read_parquet", recording)
    read_file_episodes(store, meta, specs, layouts, meta.episodes)
    assert calls == [
        (
            "data/chunk-000/file-000.parquet",
            ["frame_index", "action", "observation.state"],
            ["index", "episode_index"],
        )
    ]


def test_optional_global_index_column_may_be_absent(tmp_path):
    build_v3_dataset(tmp_path, [simple_episode(0, T=20)])
    import pyarrow.parquet as pq

    path = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path).drop(["index"])
    pq.write_table(table, path)
    store = LocalStorage(str(tmp_path))
    meta = load_meta(store)
    specs = {"state": SignalSpec(source_key="observation.state")}
    from dfp.lerobot.meta import flatten_feature_names

    layouts = {
        "state": derive_layout(
            specs["state"], flatten_feature_names(meta.features["observation.state"])
        )
    }
    out = read_file_episodes(store, meta, specs, layouts, meta.episodes)
    assert out[0].length == 20


def test_optional_episode_index_column_may_be_absent(tmp_path):
    build_v3_dataset(tmp_path, [simple_episode(0, T=20)])
    import pyarrow.parquet as pq

    path = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path).drop(["episode_index"])
    pq.write_table(table, path)
    store = LocalStorage(str(tmp_path))
    meta = load_meta(store)
    specs = {"state": SignalSpec(source_key="observation.state")}
    from dfp.lerobot.meta import flatten_feature_names

    layouts = {
        "state": derive_layout(
            specs["state"], flatten_feature_names(meta.features["observation.state"])
        )
    }
    out = read_file_episodes(store, meta, specs, layouts, meta.episodes)
    assert out[0].length == 20


def test_missing_both_episode_locator_columns_is_file_error(tmp_path):
    build_v3_dataset(tmp_path, [simple_episode(0, T=20)])
    import pyarrow.parquet as pq

    path = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path).drop(["index", "episode_index"])
    pq.write_table(table, path)
    store = LocalStorage(str(tmp_path))
    meta = load_meta(store)
    specs = {"state": SignalSpec(source_key="observation.state")}
    from dfp.lerobot.meta import flatten_feature_names

    layouts = {
        "state": derive_layout(
            specs["state"], flatten_feature_names(meta.features["observation.state"])
        )
    }
    out = read_file_episodes(store, meta, specs, layouts, meta.episodes)
    assert isinstance(out[0], EpisodeReadError)
    assert "neither index nor episode_index" in str(out[0])


def test_global_index_filtering_multi_file(tmp_path):
    # Episode 1 starts at global index 60 in its own file.
    store, meta, specs, layouts = _setup(tmp_path, files=[[0], [1]])
    out = read_file_episodes(store, meta, specs, layouts, [meta.episodes[1]])
    assert out[1].length == 40


def test_row_count_mismatch_is_error(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    import dataclasses

    bad = dataclasses.replace(meta.episodes[0], length=61, dataset_to_index=121)
    out = read_file_episodes(store, meta, specs, layouts, [bad])
    assert isinstance(out[0], EpisodeReadError)


def test_file_level_failure_maps_all_episodes(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    (tmp_path / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"garbage")
    store2 = LocalStorage(str(tmp_path))
    meta2 = load_meta(store2)
    out = read_file_episodes(store2, meta2, specs, layouts, meta2.episodes)
    assert all(isinstance(v, EpisodeReadError) for v in out.values())


def test_dataset_changed_propagates_not_swallowed(tmp_path):
    # Replacing a snapshotted inode is a dataset-level change.
    store, meta, specs, layouts = _setup(tmp_path)
    p = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    content = p.read_bytes()
    p.unlink()
    p.write_bytes(content)
    from dfp.storage.base import DatasetChangedError

    with pytest.raises(DatasetChangedError):
        read_file_episodes(store, meta, specs, layouts, meta.episodes)


def test_disappeared_snapshot_file_propagates_dataset_changed(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    (tmp_path / "data" / "chunk-000" / "file-000.parquet").unlink()
    from dfp.storage.base import DatasetChangedError

    with pytest.raises(DatasetChangedError, match="disappeared"):
        read_file_episodes(store, meta, specs, layouts, meta.episodes)


def test_rendered_path_missing_from_snapshot_rejected(tmp_path):
    store, meta, specs, layouts = _setup(tmp_path)
    del meta.snapshot["data/chunk-000/file-000.parquet"]
    from dfp.storage.base import DatasetChangedError

    with pytest.raises(DatasetChangedError, match="snapshot"):
        read_file_episodes(store, meta, specs, layouts, meta.episodes)
