"""Configuration boundaries, planning identity and cross-file mappings."""

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dap.config import load_yaml, resolve_run
from dap.execution.plan import build_plan
from dap.lerobot.reader import read_episode_index


def test_duplicate_yaml_is_rejected(tmp_path: Path) -> None:
    """Duplicate keys must not silently change the selected output root."""
    path = tmp_path / "bad.yaml"
    path.write_text("schema_version: 1\noutput: a\noutput: b\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_yaml(path)


@pytest.mark.parametrize("file,mutation", [
    ("run.yaml", {"unkown_option": 1}), ("flow.yaml", {"max_workers": 0}),
    ("flow.yaml", {"resources": {"num_gpus": 2}}), ("flow.yaml", {"runtime": "missing"}),
    ("flow.yaml", {"resources": {"num_gpus": 0.1}}),
    ("flow.yaml", {"resources": {"num_gpus": 0.7}}),
    ("flow.yaml", {"params": {"unknown": 1}}), ("dataset.yaml", {"format": "v2"}),
    ("run.yaml", {"execution": {"max_parallel_nodes": 0}}),
    ("run.yaml", {"execution": {"max_parallel_nodes": True}}),
    ("run.yaml", {"execution": {"continue_on_error": "true"}}),
])
def test_invalid_configuration_fails_before_planning(run_yaml: Path, file: str, mutation: dict[str, Any]) -> None:
    """Public YAML rejects unknown fields, invalid resources and missing runtimes."""
    path = run_yaml.parent / file
    value = yaml.safe_load(path.read_text())
    value.update(mutation)
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        resolve_run(run_yaml)


def test_gpu_mask_cannot_be_overridden(run_yaml: Path) -> None:
    """A model environment cannot widen Ray's assigned GPU visibility."""
    path = run_yaml.parent / "env.yaml"
    value = yaml.safe_load(path.read_text())
    value["runtimes"]["cpu_fixture"]["env"] = {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="device mask"):
        resolve_run(run_yaml)


@pytest.mark.parametrize("parallel", [None, 1, 2])
def test_parallel_node_default_and_explicit_override(run_yaml: Path, parallel: int | None) -> None:
    """New runs admit all nodes by default while preserving explicit serial mode."""
    dataset_path = run_yaml.parent / "dataset.yaml"
    dataset = load_yaml(dataset_path)
    node = load_yaml(run_yaml.parent / "flow.yaml")
    node.update(type="edge", params={"model_revision": "fixture", "sauge_root": "/fixture/sauge",
                                     "sam_ckpt": "/fixture/sam", "sauge_ckpt": "/fixture/sauge.pth",
                                     "matched_ckpt": "/fixture/matched"})
    (run_yaml.parent / "edge.yaml").write_text(yaml.safe_dump(node))
    dataset["nodes"].append({"id": "edge", "config": "edge.yaml"})
    dataset_path.write_text(yaml.safe_dump(dataset))
    run = load_yaml(run_yaml)
    if parallel is not None:
        run["execution"]["max_parallel_nodes"] = parallel
    run_yaml.write_text(yaml.safe_dump(run))

    config = resolve_run(run_yaml)

    assert config["execution"]["max_parallel_nodes"] == (2 if parallel is None else parallel)


def test_unit_identity_does_not_depend_on_worker_count(run_config: dict[str, Any]) -> None:
    """Scheduling changes do not invalidate already accepted model work."""
    first = build_plan(run_config)
    other = copy.deepcopy(run_config)
    other["nodes"][0]["max_workers"] = 9
    other["execution"]["max_parallel_nodes"] = 8
    second = build_plan(other)
    assert first["plan_id"] != second["plan_id"]
    assert first["tasks"][0]["unit_id"] == second["tasks"][0]["unit_id"]
    task = first["tasks"][0]
    assert task["video_path"].endswith("chunk-001/file-007.mp4")
    assert task["episodes"][0]["data_spans"][0]["path"] == "data/chunk-000/file-003.parquet"


def test_runtime_paths_are_relative_to_environment_yaml(run_yaml: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Portable deployments must resolve identically regardless of invocation directory."""
    path = run_yaml.parent / "env.yaml"
    value = load_yaml(path)
    value["runtimes"]["cpu_fixture"].update(python="envs/controller/bin/python", working_dir="code")
    value["scratch"]["directory"] = "scratch"
    path.write_text(yaml.safe_dump(value))
    monkeypatch.chdir(tmp_path.parent)
    config = resolve_run(run_yaml)
    runtime = config["environment"]["runtimes"]["cpu_fixture"]
    assert runtime["python"] == str(tmp_path / "envs/controller/bin/python")
    assert runtime["working_dir"] == str(tmp_path / "code")
    assert config["environment"]["scratch"]["directory"] == str(tmp_path / "scratch")
    assert config["output"]["state_uri"].startswith(str(tmp_path / "scratch/state/"))


def test_runtime_interpreter_preserves_virtual_environment_symlink(run_yaml: Path) -> None:
    """The runtime must invoke the venv path instead of its base Python target."""
    environment_path = run_yaml.parent / "env.yaml"
    environment = load_yaml(environment_path)
    target = run_yaml.parent / "base-python"
    target.touch()
    interpreter = run_yaml.parent / "model-env/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(target)
    environment["runtimes"]["cpu_fixture"]["python"] = "model-env/bin/python"
    environment_path.write_text(yaml.safe_dump(environment))

    runtime = resolve_run(run_yaml)["environment"]["runtimes"]["cpu_fixture"]

    assert runtime["python"] == str(interpreter)
    assert runtime["python"] != str(interpreter.resolve())


def test_video_selection_requires_explicit_expansion(run_config: dict[str, Any]) -> None:
    """Video nodes select whole files under both episode-selection policies."""
    run_config["selection"]["episodes"] = [1]
    selected = build_plan(run_config)
    assert [ep["episode_index"] for ep in selected["tasks"][0]["episodes"]] == [0, 1]
    assert selected["tasks"][0]["video_selection"] == "full"
    run_config["selection"]["shard_policy"] = "expand_to_full_video"
    plan = build_plan(run_config)
    assert len(plan["tasks"]) == 1
    assert all(task["video_selection"] == "full" for task in plan["tasks"])


def test_single_dataset_root_requires_stable_key(run_config: dict[str, Any]) -> None:
    """A collection-relative identity never silently collapses to an empty path."""
    run_config["source"]["root_uri"] = run_config["source"]["scan_uri"]
    with pytest.raises(ValueError, match="dataset_key"):
        build_plan(run_config)
    run_config["dataset"]["dataset_key"] = "fixture"
    assert build_plan(run_config)["tasks"][0]["dataset_key"] == "fixture"


def test_cross_parquet_episode_reads_exact_indices(lerobot_root: Path) -> None:
    """Read an episode split across two real Parquet files without losing frame IDs."""
    source = lerobot_root / "data/chunk-000/file-003.parquet"
    table = pq.ParquetFile(source).read()
    pq.write_table(table.slice(0, 1), source)
    target = lerobot_root / "data/chunk-000/file-004.parquet"
    pq.write_table(table.slice(1), target)
    episode = {"episode_index": 0, "length": 3, "data_spans": [
        {"path": "data/chunk-000/file-003.parquet", "start": 0, "stop": 1, "episode_start": 0},
        {"path": "data/chunk-000/file-004.parquet", "start": 1, "stop": 3, "episode_start": 1},
    ]}
    result = read_episode_index(lerobot_root, episode)
    assert result["index"].to_pylist() == [0, 1, 2]
    assert result["timestamp"].type == pa.float32()


def test_templates_plan_every_node_on_a_multiview_dataset(lerobot_root: Path, tmp_path: Path) -> None:
    """The shipped templates plan every node type of a four-camera dataset under its own identity."""
    configs = tmp_path / "configs"
    shutil.copytree(Path(__file__).resolve().parents[2] / "configs", configs)
    dataset_key = "collection/my_dataset/schema=one"
    source = tmp_path / "source"
    root = source / dataset_key
    shutil.copytree(lerobot_root, root)
    old_camera = "observation.images.top"
    cameras = [f"observation.images.{name}_camera" for name in ("left_wrist", "right_wrist", "top_left", "top_right")]
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    video_feature = info["features"].pop(old_camera)
    episodes_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.ParquetFile(episodes_path).read().to_pylist()
    for camera in cameras:
        info["features"][camera] = copy.deepcopy(video_feature)
        shutil.copytree(root / "videos" / old_camera, root / "videos" / camera)
        for episode in episodes:
            episode.update({key.replace(old_camera, camera): value
                            for key, value in list(episode.items()) if f"videos/{old_camera}/" in key})
    for episode in episodes:
        for key in list(episode):
            if f"videos/{old_camera}/" in key:
                del episode[key]
    info_path.write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist(episodes), episodes_path)
    pq.write_table(pa.table({"task_index": [0], "task": ["arrange flowers"]}), root / "meta/tasks.parquet")

    dataset_path = configs / "dataset.example.yaml"
    dataset = load_yaml(dataset_path)
    dataset["source"] = {"root_uri": str(source), "scan_uri": str(root)}
    dataset["selection"] = {"cameras": "all"}
    dataset["nodes"] = [{"id": node, "config": f"nodes/{node}.yaml"} for node in (
        "optical_flow", "depth", "normal", "edge", "dinov2", "clip", "instance_segmentation")]
    dataset_path.write_text(yaml.safe_dump(dataset))
    run_path = configs / "run.example.yaml"
    run = load_yaml(run_path)
    run["output"] = {"root_uri": str(tmp_path / "annotations")}
    run_path.write_text(yaml.safe_dump(run))

    plan = build_plan(resolve_run(run_path))

    expected_counts = {"optical_flow": 4, "depth": 4, "normal": 4, "edge": 4,
                       "dinov2": 8, "clip": 8, "instance_segmentation": 8}
    assert {catalog["node"] for catalog in plan["catalogs"]} == set(expected_counts)
    for node, expected_count in expected_counts.items():
        tasks = [task for task in plan["tasks"] if task["node"] == node]
        assert len(tasks) == expected_count
        assert {task["dataset_key"] for task in tasks} == {dataset_key}
        expected_cameras = set(cameras)
        is_video = node in {"optical_flow", "depth", "normal", "edge"}
        assert all(task["kind"] == ("video_file" if is_video else "episode_camera")
                   and len(task["episodes"]) == (2 if is_video else 1) for task in tasks)
        assert {task["camera"] for task in tasks} == expected_cameras
        for camera in expected_cameras:
            assert {episode["episode_index"] for task in tasks if task["camera"] == camera
                    for episode in task["episodes"]} == {0, 1}
    assert not (tmp_path / "annotations").exists()


def test_normal_cross_file_episode_has_distinct_file_tasks(run_config: dict[str, Any], lerobot_root: Path) -> None:
    """One selected episode can span files without duplicate task identities."""
    import shutil
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dap.registry import NODES

    camera = "observation.images.top"
    first = f"videos/{camera}/chunk-001/file-007.mp4"
    second = f"videos/{camera}/chunk-001/file-008.mp4"
    shutil.copyfile(lerobot_root / first, lerobot_root / second)
    metadata = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    rows[1][f"videos/{camera}/spans"] = [
        dict(path=first, start=3, stop=4, episode_start=0),
        dict(path=second, start=0, stop=2, episode_start=1),
    ]
    rows[0][f"videos/{camera}/spans"] = [dict(path=first, start=0, stop=3, episode_start=0)]
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    run_config["nodes"][0].update(type="normal", params=NODES["normal"].defaults)
    run_config["selection"]["episodes"] = [1]
    tasks = build_plan(run_config)["tasks"]
    assert len(tasks) == 2
    assert all(task["kind"] == "video_file" for task in tasks)
    assert {task["video_path"] for task in tasks} == {first, second}



@pytest.mark.parametrize("node_type", ["optical_flow", "dinov2"])
def test_plan_excludes_statistics_but_retains_source_mapping(
    run_config: dict[str, Any], lerobot_root: Path, node_type: str,
) -> None:
    """Large source statistics never inflate tasks or incremental catalogs."""
    metadata = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.ParquetFile(metadata).read().to_pylist()
    for row in rows:
        row["stats/action/mean"] = list(range(10000))
        row["tasks"] = ["fixture task"]
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    if node_type == "dinov2":
        from dap.registry import NODES

        run_config["nodes"][0].update(type=node_type, params=NODES[node_type].defaults)
        pq.write_table(pa.table({"task_index": [0], "task": ["fixture task"]}),
                       lerobot_root / "meta/tasks.parquet")
    run_config["selection"]["episodes"] = [1]

    plan = build_plan(run_config)

    assert len(json.dumps(plan)) < 50000
    catalog_episodes = plan["catalogs"][0]["layout"]["episodes"]
    expected = [0, 1] if node_type == "optical_flow" else [1]
    assert [episode["episode_index"] for episode in catalog_episodes] == expected
    task_episodes = plan["tasks"][0]["episodes"]
    assert [episode["episode_index"] for episode in task_episodes] == expected
    for episode in [*catalog_episodes, *task_episodes]:
        assert not any(key.startswith("stats/") for key in episode["metadata_row"])
        assert episode["metadata_row"]["tasks"] == rows[episode["episode_index"]]["tasks"]
        assert episode["data_spans"]
        assert episode["videos"]
        assert episode["metadata_file"] == "meta/episodes/chunk-000/file-000.parquet"
    assert pq.ParquetFile(metadata).read(columns=["stats/action/mean"]).to_pylist() == [
        {"stats/action/mean": row["stats/action/mean"]} for row in rows
    ]


def test_planning_ignores_unselected_camera_timestamps(run_yaml: Path, lerobot_root: Path) -> None:
    """Malformed metadata for unused views must not block the selected camera."""
    info_path = lerobot_root / 'meta/info.json'
    info = json.loads(info_path.read_text())
    info['features']['observation.images.unused'] = {'dtype': 'video', 'shape': [24, 32, 3]}
    info_path.write_text(json.dumps(info))
    dataset_path = run_yaml.parent / 'dataset.yaml'
    dataset = yaml.safe_load(dataset_path.read_text())
    dataset['selection'] = {'cameras': ['observation.images.top']}
    dataset_path.write_text(yaml.safe_dump(dataset))
    plan = build_plan(resolve_run(run_yaml))
    assert {task['camera'] for task in plan['tasks']} == {'observation.images.top'}
    dataset['selection']['cameras'] = ['observation.images.missing']
    dataset_path.write_text(yaml.safe_dump(dataset))
    with pytest.raises(ValueError, match='Unknown camera'):
        build_plan(resolve_run(run_yaml))


@pytest.mark.parametrize('field,value', [
    ('publication_workers', 0), ('publication_workers', 9), ('publication_workers', True),
    ('progress_timeout_seconds', 0), ('progress_timeout_seconds', -1),
])
def test_recovery_limits_reject_invalid_values(run_yaml: Path, field: str, value: int) -> None:
    """Publication capacity and no-progress deadlines must be positive and bounded."""
    run = load_yaml(run_yaml)
    section = 'output' if field == 'publication_workers' else 'execution'
    run[section][field] = value
    run_yaml.write_text(yaml.safe_dump(run))
    with pytest.raises(ValueError, match=field):
        resolve_run(run_yaml)
