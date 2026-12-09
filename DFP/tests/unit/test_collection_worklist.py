import json
from copy import deepcopy
from pathlib import Path

import pytest

import dfp.collection.worklist as worklist
from dfp.collection.worklist import (
    WORKLIST_FORMAT_VERSION,
    load_worklist,
    resolve_output_mapping,
    validate_collection_relative_path,
    validate_worklist,
    write_worklist,
)
from dfp.storage import canonicalize_root_uri, join_root_uri

ROOT_URI = "mys3:s3://your-bucket/public/real/collection"


def valid_worklist():
    relative_path = "train/task_a/schema=name"
    return {
        "format_version": 1,
        "root_uri": ROOT_URI,
        "discovery": {
            "discovered_v3": 1,
            "skipped_v2": 2,
            "skipped_other_versions": 1,
            "skipped_missing_info": 3,
            "skipped_invalid_info": 2,
            "skipped_unportable_names": 1,
        },
        "datasets": [
            {
                "index": 0,
                "relative_path": relative_path,
                "root_uri": f"{ROOT_URI}/{relative_path}",
                "dataset_name": "schema=name",
                "total_episodes": 4,
                "total_frames": 120,
            }
        ],
    }


def test_worklist_round_trip_and_exact_output_mapping(tmp_path):
    path = tmp_path / "worklist.json"
    payload = valid_worklist()
    write_worklist(path, payload)
    assert load_worklist(path) == payload
    parent, name = resolve_output_mapping(
        tmp_path / "mirror", payload["datasets"][0]["relative_path"]
    )
    assert parent == (tmp_path / "mirror" / "train" / "task_a").resolve()
    assert name == "schema=name"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(format_version=2),
        lambda p: p["discovery"].update(discovered_v3=2),
        lambda p: p["datasets"][0].update(index=True),
        lambda p: p["datasets"][0].update(relative_path="../escape"),
        lambda p: p["datasets"][0].update(dataset_name="wrong"),
        lambda p: p["datasets"][0].update(total_episodes=0),
        lambda p: p["datasets"][0].update(total_frames=-1),
        lambda p: p["datasets"][0].update(total_frames=True),
    ],
)
def test_worklist_rejects_tampering(tmp_path, mutation):
    payload = valid_worklist()
    mutation(payload)
    path = tmp_path / "worklist.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        load_worklist(path)


def test_worklist_rejects_unsorted_relative_paths(tmp_path):
    payload = valid_worklist()
    first = payload["datasets"][0]
    payload["datasets"] = [
        {
            **first,
            "index": 0,
            "relative_path": "val/task_b/schema=b",
            "root_uri": f"{ROOT_URI}/val/task_b/schema=b",
            "dataset_name": "schema=b",
        },
        {
            **first,
            "index": 1,
            "relative_path": "train/task_a/schema=a",
            "root_uri": f"{ROOT_URI}/train/task_a/schema=a",
            "dataset_name": "schema=a",
        },
    ]
    payload["discovery"]["discovered_v3"] = 2
    path = tmp_path / "worklist.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="sorted"):
        load_worklist(path)


def test_worklist_accepts_zero_total_frames():
    payload = valid_worklist()
    payload["datasets"][0]["total_frames"] = 0

    assert validate_worklist(payload) == payload


def test_worklist_rejects_duplicate_relative_paths():
    payload = valid_worklist()
    duplicate = deepcopy(payload["datasets"][0])
    duplicate["index"] = 1
    payload["datasets"].append(duplicate)
    payload["discovery"]["discovered_v3"] = 2

    with pytest.raises(ValueError, match="duplicate dataset relative paths"):
        validate_worklist(payload)


def test_worklist_rejects_root_uri_not_derived_from_relative_path():
    payload = valid_worklist()
    duplicate = deepcopy(payload["datasets"][0])
    duplicate["index"] = 1
    duplicate["relative_path"] = "val/task_b/schema=name"
    payload["datasets"].append(duplicate)
    payload["discovery"]["discovered_v3"] = 2

    with pytest.raises(ValueError, match="root URI mismatch at index 1"):
        validate_worklist(payload)


@pytest.mark.parametrize("payload", [[], "not-an-object", 1, None])
def test_worklist_rejects_non_object_json(tmp_path, payload):
    path = tmp_path / "worklist.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="object"):
        load_worklist(path)


def test_canonicalize_root_uri_resolves_local_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert canonicalize_root_uri("collection/../collection") == str(
        (tmp_path / "collection").resolve()
    )


@pytest.mark.parametrize(
    "uri",
    [
        "s3://user@bucket/collection",
        "s3://bucket/collection?token=secret",
        "s3://bucket/collection#fragment",
    ],
)
def test_canonicalize_root_uri_rejects_secret_bearing_s3_uris(uri):
    with pytest.raises(ValueError):
        canonicalize_root_uri(uri)


def test_canonicalize_and_join_s3_root_uri():
    assert canonicalize_root_uri("mys3:s3://bucket/collection/") == (
        "mys3:s3://bucket/collection"
    )
    assert join_root_uri("mys3:s3://bucket/collection", "a/b") == (
        "mys3:s3://bucket/collection/a/b"
    )


@pytest.mark.parametrize(
    "relative_path",
    ["../escape", "train//schema=name", "train/task/schema bad", "train/task/.."],
)
def test_collection_relative_path_requires_portable_components(relative_path):
    with pytest.raises(ValueError):
        validate_collection_relative_path(relative_path)


def test_worklist_schema_requires_exact_keys():
    payload = valid_worklist()
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="keys"):
        validate_worklist(payload)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p["discovery"].update(unexpected=0),
        lambda p: p["datasets"][0].update(unexpected=True),
    ],
)
def test_worklist_nested_schema_requires_exact_keys(mutation):
    payload = valid_worklist()
    mutation(payload)

    with pytest.raises(ValueError, match="keys must be exact"):
        validate_worklist(payload)


def test_write_worklist_refuses_existing_file_without_overwrite(tmp_path):
    path = tmp_path / "worklist.json"
    path.write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_worklist(path, valid_worklist())


def test_write_worklist_refuses_a_dangling_symlink_without_overwrite(tmp_path):
    path = tmp_path / "worklist.json"
    path.symlink_to(tmp_path / "missing-target")

    with pytest.raises(FileExistsError):
        write_worklist(path, valid_worklist())

    assert path.is_symlink()


def test_write_worklist_refusal_never_reaches_the_atomic_writer(tmp_path, monkeypatch):
    """Breaks if a refused write still replaces the existing worklist."""
    path = tmp_path / "worklist.json"
    path.write_text("old", encoding="utf-8")
    write_calls = []
    monkeypatch.setattr(
        worklist, "write_json_atomic", lambda *args: write_calls.append(args)
    )

    with pytest.raises(FileExistsError):
        write_worklist(path, valid_worklist())

    assert write_calls == []
    assert path.read_text(encoding="utf-8") == "old"


def test_write_worklist_atomically_replaces_existing_file_with_overwrite(tmp_path):
    path = tmp_path / "worklist.json"
    old_payload = valid_worklist()
    old_payload["datasets"][0]["total_frames"] = 10
    write_worklist(path, old_payload)
    new_payload = valid_worklist()

    write_worklist(path, new_payload, overwrite=True)

    assert load_worklist(path) == new_payload


def test_output_mapping_requires_absolute_mirror_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        resolve_output_mapping(Path("mirror"), "train/task/schema=name")


def test_output_mapping_rejects_final_dataset_symlink_outside_mirror(tmp_path):
    mirror = (tmp_path / "mirror").resolve()
    escaped = tmp_path / "outside"
    escaped.mkdir()
    leaf = mirror / "train" / "task" / "schema=name"
    leaf.parent.mkdir(parents=True)
    leaf.symlink_to(escaped, target_is_directory=True)

    with pytest.raises(ValueError, match="escapes"):
        resolve_output_mapping(mirror, "train/task/schema=name")


def test_worklist_format_version_is_one_through_validation():
    payload = valid_worklist()
    payload["format_version"] = WORKLIST_FORMAT_VERSION
    assert validate_worklist(payload) == payload
