"""Real local storage plus service-boundary assertions for S3 conditions."""

import base64
import hashlib
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from dap.outputs.publication import Publisher
from dap.storage.objects import ConflictError, ObjectStore


def test_conditional_local_writes_and_pinned_reads(tmp_path: Path) -> None:
    """Conditions are checked atomically, and old references reject changed bytes."""
    store = ObjectStore(str(tmp_path))
    first = store.write("CURRENT", b"one", create=True)
    with pytest.raises(ConflictError):
        store.write("CURRENT", b"two", create=True)
    with pytest.raises(ConflictError):
        store.write("CURRENT", b"two", expected="wrong")
    store.write("CURRENT", b"two", expected=first.etag)
    with pytest.raises(ConflictError):
        store.read("CURRENT", first)


def test_download_rejects_changed_source(tmp_path: Path) -> None:
    """A plan cannot unknowingly use media overwritten since planning."""
    store = ObjectStore(str(tmp_path / "source"))
    reference = store.write("video", b"old")
    store.write("video", b"new")
    with pytest.raises(ConflictError):
        store.download(reference, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_s3_conditional_parameters_are_sent_to_server(tmp_path: Path) -> None:
    """S3 CAS cannot be implemented as a client-side HEAD then unconditional PUT."""
    calls = []

    class Client:
        """Capture the actual SDK request boundary."""

        def put_object(self, **kwargs: Any) -> dict[str, str]:
            """Return the ETag of the uploaded control object."""
            calls.append(kwargs)
            return {"ETag": "new-etag"}

    store = ObjectStore("s3://bucket/prefix")
    store.client = Client()
    store.write("CURRENT", b"first", create=True)
    store.write("CURRENT", b"second", expected="old-etag")
    assert calls[0]["IfNoneMatch"] == "*" and calls[0]["Key"] == "prefix/CURRENT"
    assert calls[1]["IfMatch"] == "old-etag"


@pytest.mark.parametrize("multipart", [False, True])
def test_s3_artifact_upload_uses_sha256_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multipart: bool,
) -> None:
    """Ceph accepts SHA256 uploads while rejecting the SDK's default CRC32."""
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.stub import ANY, Stubber

    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"annotation")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    store = ObjectStore("s3://bucket/output")
    store.client = boto3.client(
        "s3", region_name="us-east-1", aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    if multipart:
        monkeypatch.setattr(
            store.client, "upload_file",
            partial(store.client.upload_file, Config=TransferConfig(
                multipart_threshold=1, use_threads=False,
            )),
        )
    with Stubber(store.client) as stubber:
        target = {"Bucket": "bucket", "Key": "output/artifact.bin"}
        if multipart:
            checksum = base64.b64encode(bytes.fromhex(digest)).decode()
            stubber.add_response("create_multipart_upload", {"UploadId": "upload"}, {
                **target, "Metadata": {"sha256": digest}, "ChecksumAlgorithm": "SHA256",
            })
            stubber.add_response("upload_part", {
                "ETag": "part-etag", "ChecksumSHA256": checksum,
            }, {
                **target, "UploadId": "upload", "PartNumber": 1, "Body": ANY,
                "ChecksumAlgorithm": "SHA256",
            })
            stubber.add_response("complete_multipart_upload", {"ETag": "artifact-etag"}, {
                **target, "UploadId": "upload", "MultipartUpload": {"Parts": [{
                    "PartNumber": 1, "ETag": "part-etag", "ChecksumSHA256": checksum,
                }]},
            })
        else:
            stubber.add_response("put_object", {"ETag": "artifact-etag"}, {
                **target, "Body": ANY,
                "Metadata": {"sha256": digest}, "ChecksumAlgorithm": "SHA256",
            })
        stubber.add_response("head_object", {
            "ETag": "artifact-etag", "ContentLength": artifact.stat().st_size,
        }, {"Bucket": "bucket", "Key": "output/artifact.bin"})
        uploaded = store.upload_unique("artifact.bin", artifact)
        stubber.assert_no_pending_responses()
    assert uploaded["sha256"] == digest
    assert uploaded["size"] == artifact.stat().st_size


def test_concurrent_publication_rebases_without_losing_units(tmp_path: Path) -> None:
    """A stale publisher must merge the winner's state before retrying."""
    store = ObjectStore(str(tmp_path))
    first = Publisher(store, "flow", "dataset", "sig")
    second = Publisher(store, "flow", "dataset", "sig")
    calls = []

    def assemble(parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Race one completed publication inside the first assembly attempt."""
        calls.append(parent["revision"])
        if len(calls) == 1:
            second.publish(["unit-b"], lambda _: {"b": {"sha256": "b"}})
        return {"a": {"sha256": "a"}}

    final = first.publish(["unit-a"], assemble)
    assert final["units"] == ["unit-a", "unit-b"]
    assert set(final["files"]) == {"a", "b"} and len(calls) == 2
    old = store.read_json(f"{first.prefix}/revisions/{final['parent']}/manifest.json")
    assert old["units"] == ["unit-b"]


def test_failed_assembly_never_advances_current(tmp_path: Path) -> None:
    """A failing file assembler leaves the prior committed snapshot intact."""
    publisher = Publisher(ObjectStore(str(tmp_path)), "depth", "dataset", "sig")
    first = publisher.publish(["one"], lambda _: {"video": {"sha256": "one"}})

    def fail(parent: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Simulate an encoder failure after successful model work."""
        raise RuntimeError("encoder failed")

    with pytest.raises(RuntimeError, match="encoder failed"):
        publisher.publish(["two"], fail)
    assert publisher.current()[0] == first


def test_model_signature_cannot_mix_in_same_namespace(tmp_path: Path) -> None:
    """Different model semantics need an explicit output version."""
    store = ObjectStore(str(tmp_path))
    Publisher(store, "depth", "dataset", "old").publish(["one"], lambda _: {})
    with pytest.raises(ValueError, match="differs"):
        Publisher(store, "depth", "dataset", "new").current()


@pytest.mark.parametrize("override", [False, True])
def test_s3_reads_project_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool,
) -> None:
    """Real SDK profile resolution uses the project file even from another cwd."""
    from dap.storage import objects

    project = tmp_path / "project"
    credentials = project / ".aws" / "credentials"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("[writer]\naws_access_key_id = project-key\naws_secret_access_key = project-secret\n")
    home = tmp_path / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "credentials").write_text(
        "[writer]\naws_access_key_id = home-key\naws_secret_access_key = home-secret\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent-config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.delenv("AWS_SHARED_CREDENTIALS_FILE", raising=False)
    monkeypatch.setattr(objects, "__file__", str(project / "dap" / "storage" / "objects.py"))
    monkeypatch.chdir(tmp_path)
    if override:
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(home / ".aws" / "credentials"))

    client = ObjectStore("s3://bucket", {"credential_profile": "writer", "region": "us-east-1"})._s3()

    assert client._request_signer._credentials.access_key == ("home-key" if override else "project-key")
    client.close()


def test_missing_project_credentials_does_not_read_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An absent project profile fails instead of silently using a home account."""
    from botocore.exceptions import ProfileNotFound
    from dap.storage import objects

    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text(
        "[writer]\naws_access_key_id = home-key\naws_secret_access_key = home-secret\n"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent-config"))
    monkeypatch.delenv("AWS_SHARED_CREDENTIALS_FILE", raising=False)
    monkeypatch.setattr(objects, "__file__", str(tmp_path / "project" / "dap" / "storage" / "objects.py"))

    with pytest.raises(ProfileNotFound):
        ObjectStore("s3://bucket", {"credential_profile": "writer"})._s3()


def test_list_references_uses_listing_versions_without_head(tmp_path: Path) -> None:
    """Expose ETags and sizes in one S3 listing instead of one HEAD per file."""
    from unittest.mock import Mock
    from dap.contracts import ObjectRef

    store = ObjectStore('s3://bucket/output')
    store.client = Mock()
    store.client.get_paginator.return_value.paginate.return_value = [
        {'Contents': [{'Key': 'output/data/a.parquet', 'ETag': 'version', 'Size': 12}]},
    ]
    assert list(store.list_references('data')) == [ObjectRef('data/a.parquet', 'version', 12)]
    store.client.head_object.assert_not_called()
    store.client.get_paginator.return_value.paginate.assert_called_once_with(Bucket='bucket', Prefix='output/data/')


def test_pinned_range_reader_supports_seek_and_rejects_changes() -> None:
    """Read only requested S3 bytes, retaining IfMatch across random seeks."""
    import io
    from unittest.mock import Mock
    from botocore.exceptions import ClientError
    from dap.contracts import ObjectRef
    from dap.storage._reader import ObjectReader

    store = ObjectStore('s3://bucket/output')
    store.client = Mock()
    store.client.get_object.return_value = {'Body': io.BytesIO(b'cd')}
    reader = ObjectReader(store, ObjectRef('data', 'etag', 6))
    assert reader.seek(-4, io.SEEK_END) == 2
    buffer = bytearray(2)
    assert reader.readinto(buffer) == 2
    assert buffer == b'cd' and reader.tell() == 4
    store.client.get_object.assert_called_once_with(Bucket='bucket', Key='output/data', Range='bytes=2-3', IfMatch='etag')
    store.client.get_object.side_effect = ClientError({'Error': {'Code': 'PreconditionFailed'}}, 'GetObject')
    with pytest.raises(ConflictError, match='changed'):
        reader.readinto(buffer)
    with pytest.raises(ValueError, match='seek'):
        reader.seek(-1)


def test_local_reader_rejects_changed_reference(tmp_path: Path) -> None:
    """Local test artifacts obey the same immutable reader contract."""
    store = ObjectStore(str(tmp_path))
    reference = store.write('data', b'abcdef')
    with store.open_reader(reference) as reader:
        reader.seek(2)
        assert reader.read(2) == b'cd'
    store.write('data', b'changed')
    with pytest.raises(ConflictError):
        store.open_reader(reference)
