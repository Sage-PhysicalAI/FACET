"""Regression tests for native results with no execution state in the output root."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import ANY

import boto3
from botocore.stub import Stubber
import pytest
import yaml

from dap.registry import NODES

from dap.config import resolve_run
from dap.execution.plan import output_store, result_store
from dap.outputs.publication import Publisher, accept
from dap.storage.objects import ConflictError, ObjectStore


def artifact(store: ObjectStore, root: Path, content: bytes, number: int) -> dict[str, Any]:
    """Create an immutable internal artifact with known contents."""
    path = root / f"input-{number}"
    path.write_bytes(content)
    return store.upload_unique(f"_objects/{number}", path)


def test_results_are_direct_and_state_stays_local(run_config: dict[str, Any], tmp_path: Path) -> None:
    """Readers need neither export nor CURRENT to consume the published data."""
    state, public = output_store(run_config), result_store(run_config)
    value = artifact(state, tmp_path, b"parquet fixture", 1)
    accept(state, {"unit_id": "one", "signature": "sig", "status": "accepted", "artifacts": [value]})
    path = "keyframe/task/schema=one/data/chunk-000/file-003.parquet"
    publisher = Publisher(state, "keyframe", "task/schema=one", "sig", destination=public)
    publisher.publish(["one"], lambda _: {path: value})
    assert [key for key in public.list() if not key.startswith("_dap_delivery/")] == [path]
    assert not (state.root / value["key"]).exists()
    assert public.read(path) == b"parquet fixture"
    assert state.root is not None and state.root != public.root
    assert any("CURRENT" in key for key in state.list())


def test_interrupted_delivery_retries_without_model_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A committed manifest with incomplete native delivery is repaired on retry."""
    state, public = ObjectStore(str(tmp_path / "state")), ObjectStore(str(tmp_path / "out"))
    value = artifact(state, tmp_path, b"data", 1)
    publisher = Publisher(state, "clip", "ds", "sig", destination=public)
    write = public.publish_file
    monkeypatch.setattr(public, "publish_file", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("network")))
    with pytest.raises(OSError, match="network"):
        publisher.publish(["unit"], lambda _: {"clip/ds/data/file.parquet": value})
    monkeypatch.setattr(public, "publish_file", write)
    publisher.publish(["unit"], lambda _: pytest.fail("must reuse the assembled snapshot"))
    assert public.read("clip/ds/data/file.parquet") == b"data"
    assert not any("DELIVERY_LOCK" in key for key in state.list())


def test_native_incremental_update_rejects_foreign_changes(tmp_path: Path) -> None:
    """Incremental tables update only files owned by this publication history."""
    state, public = ObjectStore(str(tmp_path / "state")), ObjectStore(str(tmp_path / "out"))
    publisher = Publisher(state, "instance_segmentation", "ds", "sig", destination=public)
    key = "instance_segmentation/ds/data/file.parquet"
    first = artifact(state, tmp_path, b"first", 1)
    publisher.publish(["one"], lambda _: {key: first})
    second = artifact(state, tmp_path, b"second", 2)
    publisher.publish(["one", "two"], lambda _: {key: second})
    assert public.read(key) == b"second"
    public._path(key).write_bytes(b"user changed")
    third = artifact(state, tmp_path, b"third", 3)
    with pytest.raises(ConflictError, match="modified native output"):
        publisher.publish(["one", "two", "three"], lambda _: {key: third})
    assert public.read(key) == b"user changed"


def test_s3_state_is_rejected(run_yaml: Path) -> None:
    """S3 may contain native results, never execution receipts or snapshots."""
    config = yaml.safe_load(run_yaml.read_text())
    config["output"].update(root_uri="s3://bucket/results", state_uri="s3://bucket/state")
    run_yaml.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="never S3"):
        resolve_run(run_yaml)
    del config["output"]["state_uri"]
    run_yaml.write_text(yaml.safe_dump(config))
    resolved = resolve_run(run_yaml)
    assert output_store(resolved).root is not None
    assert result_store(resolved).uri == "s3://bucket/results"


def test_s3_native_upload_uses_exact_business_key(tmp_path: Path) -> None:
    """Conditional SHA256 uploads do not create remote control objects."""
    store = ObjectStore("s3://bucket/results")
    store.client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    path = tmp_path / "file"
    path.write_bytes(b"native")
    with Stubber(store.client) as stub:
        stub.add_response("put_object", {"ETag": '"etag"'}, {
            "Bucket": "bucket", "Key": "results/depth/ds/videos/file.mp4", "Body": ANY,
            "IfNoneMatch": "*", "Metadata": {"sha256": ANY}, "ChecksumAlgorithm": "SHA256",
        })
        ref = store.publish_file("depth/ds/videos/file.mp4", path, expected=None)
        assert ref.key == "depth/ds/videos/file.mp4"
        stub.assert_no_pending_responses()


def test_s3_multipart_completion_is_conditional(tmp_path: Path) -> None:
    """Large native videos retain SHA256 and destination concurrency checks."""
    store = ObjectStore("s3://bucket/results")
    store.client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    path = tmp_path / "large"
    with path.open("wb") as stream:
        stream.truncate(65 * 1024**2)
    address = {"Bucket": "bucket", "Key": "results/normal/ds/videos/file.mp4"}
    with Stubber(store.client) as stub:
        stub.add_response("create_multipart_upload", {"UploadId": "upload"}, {
            **address, "Metadata": {"sha256": ANY}, "ChecksumAlgorithm": "SHA256"})
        for number in (1, 2):
            stub.add_response("upload_part", {"ETag": f'"part-{number}"'}, {
                **address, "UploadId": "upload", "PartNumber": number, "Body": ANY, "ChecksumSHA256": ANY})
        stub.add_response("complete_multipart_upload", {"ETag": '"new"'}, {
            **address, "UploadId": "upload", "IfMatch": '"old"', "MultipartUpload": {"Parts": [
                {"PartNumber": number, "ETag": f'"part-{number}"', "ChecksumSHA256": ANY} for number in (1, 2)]}})
        result = store.publish_file("normal/ds/videos/file.mp4", path, expected='"old"')
        assert result.etag == '"new"'
        stub.assert_no_pending_responses()


def test_state_visibility_fails_before_model_work(run_config: dict[str, Any]) -> None:
    """A Ray host with a private state directory receives an actionable failure."""
    from dap.execution.runner import check_state_visibility

    with pytest.raises(RuntimeError, match="shared filesystem"):
        check_state_visibility(run_config, "_plans/missing.json", "missing")
    output_store(run_config).write_json("_plans/one.json", {"plan_id": "one"})
    check_state_visibility(run_config, "_plans/one.json", "one")


def test_failed_multipart_upload_is_aborted(tmp_path: Path) -> None:
    """A rejected large upload leaves no incomplete multipart upload behind."""
    store = ObjectStore("s3://bucket/results")
    store.client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    path = tmp_path / "large"
    with path.open("wb") as stream:
        stream.truncate(65 * 1024**2)
    address = {"Bucket": "bucket", "Key": "results/depth/ds/videos/file.mp4"}
    with Stubber(store.client) as stub:
        stub.add_response("create_multipart_upload", {"UploadId": "upload"}, {
            **address, "Metadata": {"sha256": ANY}, "ChecksumAlgorithm": "SHA256"})
        stub.add_client_error("upload_part", service_error_code="AccessDenied", http_status_code=403, expected_params={
            **address, "UploadId": "upload", "PartNumber": 1, "Body": ANY, "ChecksumSHA256": ANY})
        stub.add_response("abort_multipart_upload", {}, {**address, "UploadId": "upload"})
        from botocore.exceptions import ClientError
        with pytest.raises(ClientError, match="AccessDenied"):
            store.publish_file("depth/ds/videos/file.mp4", path, expected=None)
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("pipeline,namespaces,metadata", [
    ("keyframe", ["keyframe"], False),
    ("robot_camera_calibration", ["camera_calibration", "ee_calibration"], True),
])
def test_dense_pipeline_file_inventory(run_config: dict[str, Any], lerobot_root: Path, tmp_path: Path,
                                       pipeline: str, namespaces: list[str], metadata: bool) -> None:
    """Each native table contract controls its own file inventory, not a common template."""
    import copy
    import pyarrow as pa
    from dap.contracts import ArtifactWriter
    from dap.execution.plan import build_plan
    from dap.outputs.assembly import assemble_catalog
    from dap.outputs.parquet import write_episode_part
    from tests.dap.test_parquet_assembly import accept_parts

    config = copy.deepcopy(run_config)
    config["nodes"][0].update(type="keyframe", params={"primary_camera": "observation.images.top", "model_revision": "fixture"})
    config["selection"]["episodes"] = [0]
    plan = build_plan(config)
    catalog = {**plan["catalogs"][0], "node": pipeline}
    task = {**plan["tasks"][0], "node": pipeline, "local_source": str(lerobot_root)}
    task["params"] = {**task["params"], "reid": False, **{key: NODES["robot_camera_calibration"].defaults[key] for key in ("method", "robot")}}
    writer = ArtifactWriter(tmp_path / "parts")
    artifacts = []
    for namespace in namespaces:
        kind = {"camera_calibration": "camera_pose", "ee_calibration": "ee_trace"}.get(namespace, pipeline)
        feature = f"observation.{kind}.top"
        parts = write_episode_part(task, writer, [[]] * 3, pa.list_(pa.int64()), feature, namespace=namespace)
        for part in parts:
            part["metadata"]["info"] = {"features": {feature: {"dtype": "list<int64>"}}}
            if pipeline == "robot_camera_calibration":
                part["metadata"]["quality"] = {"passed": False, "policy": "report_only"}
        artifacts.extend(parts)
    if pipeline == "robot_camera_calibration":
        from dap.annotations.robot_camera_calibration.file_output import finish_file

        task.update(kind="data_file", cameras=[task["camera"]], data_path=task["episodes"][0]["data_spans"][0]["path"])
        artifacts = finish_file(task, writer, artifacts)
    accept_parts(config, task, artifacts, writer.root)
    assemble_catalog(config, catalog)
    files = {key for key in result_store(config).list() if not key.startswith("_dap_delivery/")}
    expected = set()
    for namespace in namespaces:
        prefix = f"{namespace}/{task['dataset_key']}"
        expected.add(f"{prefix}/data/chunk-000/file-003.parquet")
        if metadata:
            expected.add(f"{prefix}/meta/info.json")
        if pipeline == "instance_segmentation":
            expected.update(f"{prefix}/{key}" for key in catalog["metadata_files"] if key != "meta/info.json")
            expected.add(f"{prefix}/meta/task.json")
        if pipeline == "robot_camera_calibration":
            expected.add(f"{prefix}/meta/qa.json")
            info = result_store(config).read_json(f"{prefix}/meta/info.json")
            assert info["annotation"]["coverage"] == {task["camera"]: [0]}
            assert info["annotation"]["usable_coverage"] == {task["camera"]: []}
    assert files == expected
