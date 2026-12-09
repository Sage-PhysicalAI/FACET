import json
from copy import deepcopy

import pytest

from dfp.collection.discovery import discover_collection, discover_to_worklist
from dfp.collection.worklist import load_worklist
from dfp.storage import ObjectMissingError

ROOT_URI = "mys3:s3://your-bucket/public/real/collection"


def v3_info(episodes, frames):
    return {
        "codebase_version": "v3.0",
        "total_episodes": episodes,
        "total_frames": frames,
    }


class FakeStorage:
    def __init__(self):
        self.dirs = {
            "": ["z_group", "train", "v2_leaf"],
            "train": ["task_b", "task_a"],
            "train/task_a": ["schema=x"],
            "train/task_a/schema=x": ["videos", "meta", "data"],
            "train/task_b": ["deep"],
            "train/task_b/deep": ["dataset_y"],
            "train/task_b/deep/dataset_y": ["meta", "data"],
            "v2_leaf": ["meta", "data"],
            "z_group": [],
        }
        self.info = {
            "train/task_a/schema=x/meta/info.json": v3_info(2, 60),
            "train/task_b/deep/dataset_y/meta/info.json": v3_info(3, 90),
            "v2_leaf/meta/info.json": {"codebase_version": "v2.1"},
        }
        self.listed = []

    def list_dirs(self, relprefix):
        self.listed.append(relprefix)
        if relprefix.endswith("/data") or relprefix.endswith("/videos"):
            raise AssertionError("dataset internals must not be traversed")
        return list(self.dirs.get(relprefix, []))

    def get_json(self, relpath):
        if relpath not in self.info:
            raise ObjectMissingError(relpath)
        return deepcopy(self.info[relpath])


def one_leaf_storage(info):
    storage = FakeStorage()
    storage.dirs = {"": ["leaf"], "leaf": ["meta", "data"]}
    storage.info = {"leaf/meta/info.json": info}
    return storage


def no_skips(**overrides):
    counts = {
        "skipped_v2": 0,
        "skipped_other_versions": 0,
        "skipped_missing_info": 0,
        "skipped_invalid_info": 0,
        "skipped_unportable_names": 0,
    }
    counts.update(overrides)
    return counts


def test_discovers_nested_v3_datasets_deterministically_without_dataset_internals():
    storage = FakeStorage()

    assert discover_collection(ROOT_URI, storage=storage) == {
        "format_version": 1,
        "root_uri": ROOT_URI,
        "discovery": {"discovered_v3": 2, **no_skips(skipped_v2=1)},
        "datasets": [
            {
                "index": 0,
                "relative_path": "train/task_a/schema=x",
                "root_uri": f"{ROOT_URI}/train/task_a/schema=x",
                "dataset_name": "schema=x",
                "total_episodes": 2,
                "total_frames": 60,
            },
            {
                "index": 1,
                "relative_path": "train/task_b/deep/dataset_y",
                "root_uri": f"{ROOT_URI}/train/task_b/deep/dataset_y",
                "dataset_name": "dataset_y",
                "total_episodes": 3,
                "total_frames": 90,
            },
        ],
    }
    assert "" in storage.listed
    assert all(not path.endswith(("/data", "/videos")) for path in storage.listed)
    # A dataset is settled by its metadata read alone. Listing it too would cost
    # one extra round trip per dataset across the whole collection.
    assert "train/task_a/schema=x" not in storage.listed
    assert "train/task_b/deep/dataset_y" not in storage.listed


def test_skips_other_recognized_major_versions_without_reading_v3_metrics():
    storage = FakeStorage()
    storage.dirs["z_group"] = ["v4_leaf"]
    storage.dirs["z_group/v4_leaf"] = ["meta", "data"]
    storage.info["z_group/v4_leaf/meta/info.json"] = {"codebase_version": "v4.2"}

    payload = discover_collection(ROOT_URI, storage=storage)

    assert payload["discovery"] == {
        "discovered_v3": 2,
        **no_skips(skipped_v2=1, skipped_other_versions=1),
    }
    assert [item["relative_path"] for item in payload["datasets"]] == [
        "train/task_a/schema=x",
        "train/task_b/deep/dataset_y",
    ]


def test_discovers_local_root_and_canonicalizes_dataset_roots(tmp_path):
    root = tmp_path / "collection"
    info = root / "nested" / "dataset" / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps(v3_info(4, 120)), encoding="utf-8")

    payload = discover_collection(str(root / "."))

    assert payload["root_uri"] == str(root.resolve())
    assert payload["datasets"] == [
        {
            "index": 0,
            "relative_path": "nested/dataset",
            "root_uri": str(root / "nested" / "dataset"),
            "dataset_name": "dataset",
            "total_episodes": 4,
            "total_frames": 120,
        }
    ]


def test_discovers_local_root_containing_a_directory_symlink_outside_it(tmp_path):
    """Breaks if one escaping symlink costs the operator every sibling dataset."""
    root = tmp_path / "collection"
    info = root / "dataset" / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps(v3_info(4, 120)), encoding="utf-8")
    outside = tmp_path / "elsewhere"
    (outside / "meta").mkdir(parents=True)
    (outside / "meta" / "info.json").write_text(
        json.dumps(v3_info(1, 30)), encoding="utf-8"
    )
    (root / "extra").symlink_to(outside, target_is_directory=True)

    payload = discover_collection(str(root))

    assert [item["relative_path"] for item in payload["datasets"]] == ["dataset"]


def test_discovers_v3_dataset_with_zero_total_frames():
    storage = one_leaf_storage(v3_info(2, 0))

    payload = discover_collection(ROOT_URI, storage=storage)

    assert payload["datasets"][0]["total_frames"] == 0


@pytest.mark.parametrize(
    "info",
    [
        [],
        {"codebase_version": None},
        {"codebase_version": "not-a-version"},
        v3_info(0, 60),
        v3_info(True, 60),
        v3_info(2, -1),
        v3_info(2, True),
    ],
)
def test_skips_invalid_dataset_info_without_losing_siblings(info, capsys):
    """Breaks if one empty or malformed dataset aborts the whole collection."""
    storage = FakeStorage()
    storage.dirs[""] = ["train", "broken"]
    storage.dirs["broken"] = ["meta", "data"]
    storage.info["broken/meta/info.json"] = info

    payload = discover_collection(ROOT_URI, storage=storage)

    assert payload["discovery"] == {
        "discovered_v3": 2,
        **no_skips(skipped_invalid_info=1),
    }
    assert [item["relative_path"] for item in payload["datasets"]] == [
        "train/task_a/schema=x",
        "train/task_b/deep/dataset_y",
    ]
    assert "broken/meta/info.json" in capsys.readouterr().err


def test_reports_a_collection_whose_only_dataset_is_invalid():
    """Breaks if an unusable lone dataset is published as an empty worklist."""
    storage = one_leaf_storage(v3_info(0, 60))

    with pytest.raises(ValueError, match="no LeRobot V3 datasets"):
        discover_collection(ROOT_URI, storage=storage)


def test_surfaces_invalid_json_from_info_file():
    storage = one_leaf_storage("invalid")

    def invalid_json(_relpath):
        raise json.JSONDecodeError("Expecting value", "invalid", 0)

    storage.get_json = invalid_json

    with pytest.raises(json.JSONDecodeError):
        discover_collection(ROOT_URI, storage=storage)


@pytest.mark.parametrize("component", ["bad name", "..", "slash/inside"])
def test_skips_unsafe_directory_components_without_losing_siblings(component, capsys):
    """Breaks if one foreign sibling directory costs the whole collection."""
    storage = FakeStorage()
    storage.dirs[""] = ["train", component]

    payload = discover_collection(ROOT_URI, storage=storage)

    assert payload["discovery"] == {
        "discovered_v3": 2,
        **no_skips(skipped_unportable_names=1),
    }
    assert [item["relative_path"] for item in payload["datasets"]] == [
        "train/task_a/schema=x",
        "train/task_b/deep/dataset_y",
    ]
    assert component in capsys.readouterr().err


def test_skips_dataset_without_readable_info_json_instead_of_descending(capsys):
    """Breaks if a half-uploaded dataset silently vanishes from the worklist."""
    storage = FakeStorage()
    storage.dirs["z_group"] = ["partial"]
    storage.dirs["z_group/partial"] = ["meta", "data", "videos"]

    payload = discover_collection(ROOT_URI, storage=storage)

    assert payload["discovery"] == {
        "discovered_v3": 2,
        **no_skips(skipped_v2=1, skipped_missing_info=1),
    }
    assert "z_group/partial/data" not in storage.listed
    assert "z_group/partial" in capsys.readouterr().err


def test_rejects_directory_cycles_instead_of_exhausting_the_stack():
    """Breaks if a directory symlink back to an ancestor recurses forever."""

    class CyclicStorage(FakeStorage):
        def list_dirs(self, relprefix):
            self.listed.append(relprefix)
            return ["loop"]

        def get_json(self, relpath):
            raise ObjectMissingError(relpath)

    with pytest.raises(ValueError, match="nesting exceeds"):
        discover_collection(ROOT_URI, storage=CyclicStorage())


@pytest.mark.parametrize(
    "root_uri",
    [
        "s3://user@bucket/collection",
        "s3://bucket/collection?token=secret",
        "s3://bucket/collection#fragment",
    ],
)
def test_rejects_credential_bearing_collection_roots_before_listing(root_uri):
    storage = FakeStorage()

    with pytest.raises(ValueError):
        discover_collection(root_uri, storage=storage)

    assert storage.listed == []


def test_rejects_collections_without_v3_datasets():
    storage = one_leaf_storage({"codebase_version": "v2.1"})

    with pytest.raises(ValueError, match="V3"):
        discover_collection(ROOT_URI, storage=storage)


def test_discover_to_worklist_refuses_existing_output_before_listing(tmp_path):
    output = tmp_path / "worklist.json"
    output.write_text("old", encoding="utf-8")
    storage = FakeStorage()

    with pytest.raises(FileExistsError):
        discover_to_worklist(ROOT_URI, output, storage=storage)

    assert storage.listed == []
    assert output.read_text(encoding="utf-8") == "old"


def test_discover_to_worklist_refuses_dangling_symlink_before_listing(tmp_path):
    output = tmp_path / "worklist.json"
    output.symlink_to(tmp_path / "missing-target")
    storage = FakeStorage()

    with pytest.raises(FileExistsError):
        discover_to_worklist(ROOT_URI, output, storage=storage)

    assert storage.listed == []
    assert output.is_symlink()


def test_discover_to_worklist_force_replaces_existing_output_after_scan(tmp_path):
    output = tmp_path / "worklist.json"
    output.write_text("old", encoding="utf-8")
    storage = FakeStorage()

    payload = discover_to_worklist(ROOT_URI, output, force=True, storage=storage)

    assert storage.listed
    assert load_worklist(output) == payload
