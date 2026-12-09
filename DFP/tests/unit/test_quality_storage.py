import io
import hashlib
import json
from pathlib import Path
import pytest
from dfp.storage.s3 import S3Storage
from dfp.storage.base import ObjectInfo, DatasetChangedError
from dfp.storage.artifacts import ObjectCache, read_artifact


class FakeS3:
    def __init__(self):
        self.objects = {"root/data.bin": b"12345678"}
        self.metadata = {}
        self.reads = 0

    def get_object(self, Bucket, Key, **kwargs):
        self.reads += 1
        assert kwargs.get("IfMatch") == "etag"
        return {
            "Body": io.BytesIO(self.objects[Key]),
            "ContentLength": len(self.objects[Key]),
            "ETag": '"etag"',
        }

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        if Key not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "head",
            )
        return {
            "ContentLength": len(self.objects[Key]),
            "ETag": '"etag"',
            "Metadata": self.metadata.get(Key, {}),
        }


def test_stream_cache_reuse_eviction_and_budget(tmp_path):
    fake = FakeS3()
    storage = S3Storage("s3://bucket/root", client=fake)
    cache = ObjectCache(tmp_path / "cache", 8)
    with cache.local_file(storage, "data.bin") as path:
        assert path.read_bytes() == b"12345678"
    with cache.local_file(storage, "data.bin") as path:
        assert path.read_bytes() == b"12345678"
    assert fake.reads == 1
    fake.objects["root/other.bin"] = b"87654321"
    with cache.local_file(storage, "other.bin") as path:
        assert path.read_bytes() == b"87654321"
    assert len(list((tmp_path / "cache").glob("*.object"))) == 1
    fake.objects["root/big.bin"] = b"0" * 9
    with pytest.raises(ValueError, match="exceeds"):
        with cache.local_file(storage, "big.bin"):
            pass


def test_pinned_download_rejects_changed_object():
    storage = S3Storage("s3://bucket/root", client=FakeS3())
    with pytest.raises(DatasetChangedError):
        storage.download_to(
            "data.bin",
            io.BytesIO(),
            expect=ObjectInfo("data.bin", 9, "etag", None, None),
        )


def test_artifact_pin_detects_tampering(tmp_path):
    path = tmp_path / "stats.json"
    raw = b'{"a":1}'
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    assert read_artifact(str(path), sha) == {"a": 1}
    path.write_bytes(b'{"a":2}')
    with pytest.raises(ValueError, match="SHA-256"):
        read_artifact(str(path), sha)
