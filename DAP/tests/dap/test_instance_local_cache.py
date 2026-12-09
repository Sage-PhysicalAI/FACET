"""Shared-volume publication, cleanup and interrupted-delivery recovery."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import shutil
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from dap.config import resolve_run
from dap.contracts import ObjectRef
from dap.execution.plan import build_plan, output_store
from dap.execution.progress import completed_native_units, plan_progress
from dap.outputs.assembly import assemble_catalog
from dap.storage.local_artifacts import LocalArtifactStore
from dap.storage.objects import ConflictError, ObjectStore
from tests.dap.test_instance_cameras import execute_camera
from tests.dap.test_instance_files import configure


def local_config(config: dict[str, Any], root: Path, tmp_path: Path) -> dict[str, Any]:
    """Use isolated local state with the unchanged instance output contract."""
    result = configure(config, root, is_reid=True)
    result["nodes"][0]["params"]["task_granularity"] = "episode_camera"
    result["output"]["state_uri"] = str(tmp_path / "shared-cache")
    return result


def test_interrupted_metadata_upload_keeps_fragments_and_resumes(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Data presence cannot suppress pending metadata delivery or cache cleanup."""
    config = local_config(run_config, lerobot_root, tmp_path)
    plan = build_plan(config)
    first = execute_camera(config, plan["tasks"][0])
    assert assemble_catalog(config, plan["catalogs"][0])["status"] == "computed_only"
    for task in plan["tasks"][1:]:
        execute_camera(config, task)
    original = ObjectStore.publish_file

    def publish(store: ObjectStore, key: str, path: Path, *, expected: str | None, sha256: str | None = None) -> ObjectRef:
        """Fail metadata delivery after the native data files have uploaded."""
        if "/meta/" in key:
            raise OSError("metadata upload failed")
        return original(store, key, path, expected=expected, sha256=sha256)

    with patch.object(ObjectStore, "publish_file", publish):
        with pytest.raises(OSError, match="metadata upload failed"):
            assemble_catalog(config, plan["catalogs"][0])
    state = output_store(config)
    assert all((Path(state.uri) / artifact["key"]).exists() for artifact in first["artifacts"])
    # Uploaded final files can be released before catalog metadata succeeds.
    # The inference fragments above must remain available until group delivery.
    assert list(state.list("_released"))
    assert list(Path(config["output"]["root_uri"]).glob("**/data/**/*.parquet"))
    assert completed_native_units(plan) == set()
    assert plan_progress(plan)["pending_inference"] == 0
    with patch("dap.annotations.instance_segmentation.file_output.prepare_episode", side_effect=AssertionError("reuse CPU")), \
         patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
               side_effect=AssertionError('reuse CPU processes')), \
         patch("dap.annotations.instance_segmentation.file_output.finish_files", side_effect=AssertionError("reuse files")):
        assemble_catalog(config, plan["catalogs"][0])
    assert len(completed_native_units(plan)) == len(plan["tasks"])
    assert list(state.list("_cleaned"))
    assert not any((Path(state.uri) / artifact["key"]).exists()
                   for artifact in first["artifacts"] if artifact["metadata"]["kind"] == "parquet_part")


def test_interrupted_cleanup_is_retried_without_inference(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Cleanup evidence makes partial deletion recoverable after publication."""
    config = local_config(run_config, lerobot_root, tmp_path)
    plan = build_plan(config)
    for task in plan["tasks"]:
        execute_camera(config, task)
    original = LocalArtifactStore.release
    calls = 0

    def release(store: LocalArtifactStore, artifact: dict[str, Any], published: list[ObjectRef], *,
                native: ObjectRef | None = None) -> None:
        """Delete one artifact before simulating an interrupted cleanup."""
        nonlocal calls
        if native is None:
            calls += 1
            if calls == 2:
                raise OSError("cleanup interrupted")
        original(store, artifact, published, native=native)

    with patch.object(LocalArtifactStore, "release", release):
        with pytest.raises(OSError, match="cleanup interrupted"):
            assemble_catalog(config, plan["catalogs"][0])
    assert len(completed_native_units(plan)) == len(plan["tasks"])
    with patch("dap.annotations.instance_segmentation.file_output.prepare_episode", side_effect=AssertionError("reuse CPU")), \
         patch('dap.annotations.instance_segmentation.camera_publication.ProcessPoolExecutor',
               side_effect=AssertionError('reuse CPU processes')), \
         patch("dap.annotations.instance_segmentation.file_output.finish_files", side_effect=AssertionError("reuse files")):
        assemble_catalog(config, plan["catalogs"][0])
    assert len(completed_native_units(plan)) == len(plan["tasks"])


def test_released_artifact_validates_final_identity(tmp_path: Path) -> None:
    """Removed final bytes can be restored; remote modification invalidates evidence."""
    destination = ObjectStore(str(tmp_path / "output"))
    store = LocalArtifactStore(str(tmp_path / "cache"), destination)
    path = tmp_path / "file.parquet"
    path.write_bytes(b"synthetic final bytes")
    artifact = store.upload_unique("_units/unit/attempt/file.parquet", path)
    native = destination.publish_file("data/file.parquet", path, expected=None)
    store.release(artifact, [native], native=native)
    reference = ObjectRef(**{key: artifact.get(key) for key in ("key", "etag", "size", "version_id")})
    restored = tmp_path / "restored.parquet"
    store.download(reference, restored)
    assert restored.read_bytes() == path.read_bytes()
    assert not list(destination.list("_dap_recovery"))
    destination.write("data/file.parquet", b"changed")
    fresh = LocalArtifactStore(store.uri, destination)
    with pytest.raises(ConflictError, match="changed after cache cleanup"):
        fresh.stat(reference.key)


def test_cleanup_preserves_other_unfinished_groups(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Publishing one dataset never deletes another dataset's accepted fragments."""
    config = local_config(run_config, lerobot_root, tmp_path)
    other = lerobot_root.with_name("schema=two")
    shutil.copytree(lerobot_root, other)
    config["source"]["scan_uri"] = str(lerobot_root.parent)
    plan = build_plan(config)
    first, second = plan["catalogs"]
    first_tasks = [task for task in plan["tasks"] if task["dataset_key"] == first["dataset_key"]]
    second_task = next(task for task in plan["tasks"] if task["dataset_key"] == second["dataset_key"])
    unfinished = execute_camera(config, second_task)
    for task in first_tasks:
        execute_camera(config, task)
    assemble_catalog(config, first)
    state = output_store(config)
    assert all((Path(state.uri) / artifact["key"]).exists() for artifact in unfinished["artifacts"])
    assert completed_native_units(plan) == {task["unit_id"] for task in first_tasks}


def test_bare_native_files_are_not_completed_episodes(
    run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
) -> None:
    """Paired files without readable coverage and public QC remain pending."""
    config = local_config(run_config, lerobot_root, tmp_path)
    plan = build_plan(config)
    destination = ObjectStore(config["output"]["root_uri"])
    group = plan["catalogs"][0]["file_groups"][0]
    for namespace in ("instance_segmentation", "instance_segmentation_reid"):
        for path in group["data_paths"]:
            destination.write(f"{namespace}/{plan['catalogs'][0]['dataset_key']}/{path}", b"existing")
    assert completed_native_units(plan) == set()
    assert plan_progress(plan)["pending_inference"] == len(plan["tasks"])


def test_legacy_remote_metadata_is_not_adopted(tmp_path: Path) -> None:
    """Remote journals are ignored even when they reference current native output."""
    native = ObjectStore(str(tmp_path / "native"))
    legacy = ObjectStore(native.uri + "/_dap_state/v1")
    store = LocalArtifactStore(str(tmp_path / "state"), native)
    key = "instance_segmentation/dataset/meta/info.json"
    reference = native.write_json(key, {"source_dataset": "old"})
    journal = "_catalog/instance_segmentation/dataset/delivered/info.json"
    legacy.write_json(journal, {"reference": asdict(reference), "sha256": reference.etag})
    with patch.object(legacy, "read_json", side_effect=AssertionError("remote cache read")):
        assert store.metadata_delivery(journal, key) is None


def test_changed_delivered_metadata_is_rejected(tmp_path: Path) -> None:
    """A delivery journal cannot authorize overwriting externally modified metadata."""
    native = ObjectStore(str(tmp_path / "output"))
    store = LocalArtifactStore(str(tmp_path / "cache"), native)
    key = "instance_segmentation/dataset/meta/info.json"
    reference = native.write_json(key, {"version": 1})
    journal = "_catalog/instance_segmentation/dataset/delivered/info.json"
    store.write_json(journal, {"reference": asdict(reference), "sha256": reference.etag})
    native.write_json(key, {"version": 2})
    with pytest.raises(ConflictError, match="Previously delivered metadata changed"):
        store.metadata_delivery(journal, key)


@pytest.mark.parametrize("state_uri,kind,granularity,error", [
    (None, "instance_segmentation", "episode_camera", None),
    ("s3://bucket/cache", "instance_segmentation", "episode_camera", "local/shared filesystem"),
    ("cache", "optical_flow", None, None),
    ("cache", "instance_segmentation", "data_file", "must be episode_camera"),
    ("cache", "instance_segmentation", "episode_camera", None),
])
def test_local_cache_configuration(run_yaml: Path, state_uri: str | None, kind: str,
                                 granularity: str | None, error: str | None) -> None:
    """Local cleanup is explicit and cannot silently affect other pipelines."""
    run = yaml.safe_load(run_yaml.read_text())
    if state_uri is not None:
        run["output"]["state_uri"] = state_uri
    run_yaml.write_text(yaml.safe_dump(run))
    node_path = run_yaml.parent / "flow.yaml"
    node = yaml.safe_load(node_path.read_text())
    node["type"] = kind
    if kind == "instance_segmentation":
        node["params"] = {"model_revision": "fixture", "task_granularity": granularity}
    node_path.write_text(yaml.safe_dump(node))
    if error is not None:
        with pytest.raises(ValueError, match=error):
            resolve_run(run_yaml)
    else:
        config = resolve_run(run_yaml)
        assert isinstance(output_store(config), LocalArtifactStore)
