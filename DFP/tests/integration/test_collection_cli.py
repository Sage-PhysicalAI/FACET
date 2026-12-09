import json

import pytest

from dfp.cli import main

from tests.support.confighelper import write_configs
from tests.support.v3fixture import build_v3_dataset, simple_episode


def _build_collection_dataset(root, *, version="v3.0", episodes=None, files=None):
    if episodes is None:
        episodes = [simple_episode(0, T=60)]
    build_v3_dataset(root, episodes, files=files)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(
        codebase_version=version,
        total_episodes=len(episodes),
        total_frames=sum(len(episode["state"]) for episode in episodes),
    )
    info_path.write_text(json.dumps(info), encoding="utf-8")


@pytest.mark.integration
def test_collection_cli_discovers_and_processes_a_local_v3_collection(tmp_path):
    """Breaks if a local collection is not mirrored at its exact source path."""
    collection_root = tmp_path / "collection"
    _build_collection_dataset(collection_root / "train" / "task_a" / "schema=x")
    _build_collection_dataset(collection_root / "val" / "deep" / "task_b" / "schema=y")
    _build_collection_dataset(collection_root / "legacy" / "dataset", version="v2.1")
    run_yaml = write_configs(tmp_path / "config")
    worklist_path = tmp_path / "worklist.json"
    mirror_root = (tmp_path / "mirror").resolve()

    assert (
        main(
            [
                "collection",
                "discover",
                "--root-uri",
                str(collection_root),
                "--output",
                str(worklist_path),
            ]
        )
        == 0
    )
    worklist = json.loads(worklist_path.read_text(encoding="utf-8"))
    assert worklist["discovery"] == {
        "discovered_v3": 2,
        "skipped_v2": 1,
        "skipped_other_versions": 0,
        "skipped_missing_info": 0,
        "skipped_invalid_info": 0,
        "skipped_unportable_names": 0,
    }
    collection_uri = str(collection_root.resolve())
    assert worklist["datasets"] == [
        {
            "index": 0,
            "relative_path": "train/task_a/schema=x",
            "root_uri": f"{collection_uri}/train/task_a/schema=x",
            "dataset_name": "schema=x",
            "total_episodes": 1,
            "total_frames": 60,
        },
        {
            "index": 1,
            "relative_path": "val/deep/task_b/schema=y",
            "root_uri": f"{collection_uri}/val/deep/task_b/schema=y",
            "dataset_name": "schema=y",
            "total_episodes": 1,
            "total_frames": 60,
        },
    ]

    assert (
        main(
            [
                "collection",
                "process",
                "--worklist",
                str(worklist_path),
                "--config",
                str(run_yaml),
                "--output",
                str(mirror_root),
                "--index",
                "0",
                "--workers",
                "1",
                "--progress",
                "off",
            ]
        )
        == 0
    )
    dataset_root = mirror_root / "train" / "task_a" / "schema=x"
    assert {path.name for path in mirror_root.iterdir()} == {"train"}
    # dataset_root is directly the final result directory; collection no longer
    # nests it under runs/<run_id>/aggregates/<aggregate_id>/.
    assert {path.name for path in dataset_root.iterdir()} == {
        "episodes.jsonl",
        "events.jsonl",
        "summary.json",
        "manifest.json",
    }


@pytest.mark.integration
def test_collection_cli_parallel_mirror_matches_sequential_nested_pool(tmp_path):
    """Exercise public CLI -> spawned supervisor -> nested episode pool end to end."""
    collection_root = tmp_path / "collection"
    dataset_paths = [
        "train/task_a/schema=x",
        "train/task_b/schema=y",
        "val/deep/task_c/schema=z",
    ]
    _build_collection_dataset(
        collection_root / dataset_paths[0],
        episodes=[simple_episode(0, T=60), simple_episode(1, T=60)],
        files=[[0], [1]],
    )
    _build_collection_dataset(
        collection_root / dataset_paths[1],
        episodes=[simple_episode(0, T=60), simple_episode(1, T=60)],
        files=[[0], [1]],
    )
    _build_collection_dataset(
        collection_root / dataset_paths[2],
        episodes=[simple_episode(0, T=60), simple_episode(1, T=60)],
        files=[[0], [1]],
    )
    run_yaml = write_configs(tmp_path / "config")
    worklist_path = tmp_path / "worklist.json"
    parallel_root = (tmp_path / "parallel-mirror").resolve()
    sequential_root = (tmp_path / "sequential-mirror").resolve()

    assert (
        main(
            [
                "collection",
                "discover",
                "--root-uri",
                str(collection_root),
                "--output",
                str(worklist_path),
            ]
        )
        == 0
    )

    assert (
        main(
            [
                "collection",
                "process",
                "--worklist",
                str(worklist_path),
                "--config",
                str(run_yaml),
                "--output",
                str(parallel_root),
                "--dataset-workers",
                "2",
                "--workers",
                "2",
                "--progress",
                "off",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "collection",
                "process",
                "--worklist",
                str(worklist_path),
                "--config",
                str(run_yaml),
                "--output",
                str(sequential_root),
                "--dataset-workers",
                "1",
                "--workers",
                "2",
                "--progress",
                "off",
            ]
        )
        == 0
    )

    for relative_path in dataset_paths:
        parallel_dataset = parallel_root / relative_path
        sequential_dataset = sequential_root / relative_path
        for name in ("episodes.jsonl", "events.jsonl", "summary.json"):
            assert (parallel_dataset / name).read_bytes() == (
                sequential_dataset / name
            ).read_bytes()
