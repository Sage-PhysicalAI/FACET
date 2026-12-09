import io

import pytest
from botocore.exceptions import ClientError

from dfp.storage.base import (
    DatasetChangedError,
    ObjectInfo,
    ObjectMissingError,
    StorageAuthError,
    StorageError,
)
from dfp.storage.s3 import S3Storage, load_petreloss_section, parse_storage_uri

# Sentinel for a client keyword that must be absent rather than falsy.
UNSET = object()


class FakeClient:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.etags = {k: f"etag-{k}" for k in objects}

    def _err(self, code, status):
        return ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
            "GetObject",
        )

    def get_object(self, Bucket, Key, **kw):
        if Key not in self.objects:
            raise self._err("NoSuchKey", 404)
        if "IfMatch" in kw and kw["IfMatch"] != self.etags[Key]:
            raise self._err("PreconditionFailed", 412)
        import io

        body = self.objects[Key]
        return {
            "Body": io.BytesIO(body),
            "ETag": f'"{self.etags[Key]}"',
            "ContentLength": len(body),
        }

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self._err("404", 404)
        return {
            "ContentLength": len(self.objects[Key]),
            "ETag": f'"{self.etags[Key]}"',
            "VersionId": None,
            "LastModified": __import__("datetime").datetime(2026, 1, 1),
        }

    def get_paginator(self, name):
        objects = self.objects

        class P:
            def paginate(self, Bucket, Prefix, Delimiter=None):
                keys = sorted(k for k in objects if k.startswith(Prefix))
                if Delimiter is not None:
                    prefixes = {
                        Prefix + rest.split(Delimiter, 1)[0] + Delimiter
                        for key in keys
                        if Delimiter in (rest := key[len(Prefix) :])
                    }
                    yield {
                        "CommonPrefixes": [
                            {"Prefix": prefix} for prefix in sorted(prefixes)
                        ]
                    }
                    return
                yield {
                    "Contents": [
                        {"Key": k, "Size": len(objects[k]), "ETag": f'"etag-{k}"'}
                        for k in keys
                    ]
                }

        return P()


def test_parse_storage_uri():
    assert parse_storage_uri("mysec:s3://bkt/pre/fix") == ("mysec", "bkt", "pre/fix")
    assert parse_storage_uri("s3://bkt/pre") == (None, "bkt", "pre")
    assert parse_storage_uri("s3://bkt/pre/") == (None, "bkt", "pre")
    assert parse_storage_uri("s3://bkt/pre@revision") == (None, "bkt", "pre@revision")
    with pytest.raises(ValueError):
        parse_storage_uri("/local/path")


@pytest.mark.parametrize(
    "uri",
    [
        "s3://user@bkt/prefix",
        "s3://bkt/prefix?token=secret",
        "s3://bkt/prefix#fragment",
        "s3://bkt/a//b",
        "s3://bkt//prefix",
        "s3://bkt/a/../b",
        "s3://bkt/white space",
    ],
)
def test_parse_storage_uri_rejects_noncanonical_or_secret_bearing_uri(uri):
    with pytest.raises(ValueError):
        parse_storage_uri(uri)


def test_petreloss_missing_section_or_credentials_is_auth_error(tmp_path, monkeypatch):
    conf = tmp_path / "petreloss.conf"
    conf.write_text("[incomplete]\naccess_key = key\n")
    monkeypatch.setenv("PETRELOSS_CONF", str(conf))
    with pytest.raises(StorageAuthError, match="not found"):
        load_petreloss_section("absent")
    with pytest.raises(StorageAuthError, match="secret_key"):
        load_petreloss_section("incomplete")


@pytest.mark.parametrize(
    ("configured_endpoint", "verify_ssl", "expected_endpoint", "expected_verify"),
    [
        # ``UNSET`` means ``verify`` must not reach boto3 at all: only an unset
        # ``verify`` lets botocore resolve AWS_CA_BUNDLE / REQUESTS_CA_BUNDLE /
        # the profile ca_bundle, so a verified connection must never pin True.
        (
            "objects.example.test:9000",
            None,
            "https://objects.example.test:9000",
            UNSET,
        ),
        (
            "http://objects.example.test:9000",
            "false",
            "http://objects.example.test:9000",
            False,
        ),
        (
            "https://objects.example.test:9443",
            "true",
            "https://objects.example.test:9443",
            UNSET,
        ),
    ],
)
def test_s3_client_passes_verify_only_as_an_explicit_opt_out(
    tmp_path,
    monkeypatch,
    configured_endpoint,
    verify_ssl,
    expected_endpoint,
    expected_verify,
):
    conf = tmp_path / "petreloss.conf"
    verify_line = f"verify_ssl = {verify_ssl}\n" if verify_ssl is not None else ""
    conf.write_text(
        "[mys3]\n"
        "access_key = test-key\n"
        "secret_key = test-secret\n"
        f"host_base = {configured_endpoint}\n"
        f"{verify_line}"
    )
    monkeypatch.setenv("PETRELOSS_CONF", str(conf))
    captured = {}

    def fake_boto_client(service, **kwargs):
        captured.update(service=service, **kwargs)
        return object()

    monkeypatch.setattr("boto3.client", fake_boto_client)

    S3Storage("mys3:s3://bucket/prefix")

    assert captured["service"] == "s3"
    assert captured["endpoint_url"] == expected_endpoint
    assert captured.get("verify", UNSET) is expected_verify


def test_petreloss_rejects_invalid_verify_ssl(tmp_path, monkeypatch):
    conf = tmp_path / "petreloss.conf"
    conf.write_text(
        "[mys3]\n"
        "access_key = test-key\n"
        "secret_key = test-secret\n"
        "host_base = objects.example.test\n"
        "verify_ssl = sometimes\n"
    )
    monkeypatch.setenv("PETRELOSS_CONF", str(conf))

    with pytest.raises(StorageAuthError, match="invalid verify_ssl"):
        load_petreloss_section("mys3")


@pytest.fixture()
def store():
    client = FakeClient(
        {"pre/meta/info.json": b'{"fps": 30}', "pre/data/f0.parquet": b"PQ"}
    )
    return S3Storage("s3://bkt/pre", client=client)


def test_get_bytes_and_exists(store):
    assert store.get_bytes("meta/info.json") == b'{"fps": 30}'
    assert store.exists("meta/info.json") and not store.exists("meta/x")


def test_s3_provenance_contains_section_and_endpoint_host():
    client = FakeClient({})
    client.meta = type("Meta", (), {"endpoint_url": "https://objects.example.test"})()
    store = S3Storage("petrel:s3://bkt/pre", client=client)
    assert store.provenance() == {
        "kind": "s3",
        "section": "petrel",
        "endpoint_host": "objects.example.test",
    }
    client.meta.endpoint_url = "https://user:secret@objects.example.test:9443/path"
    assert store.endpoint_host() == "objects.example.test"


def test_if_match_mismatch_raises_dataset_changed(store):
    info = store.stat("meta/info.json")
    stale = type(info)(**{**info.__dict__, "etag": "old-etag"})
    with pytest.raises(DatasetChangedError):
        store.get_bytes("meta/info.json", expect=stale)


def test_missing_raises(store):
    with pytest.raises(ObjectMissingError):
        store.get_bytes("meta/absent.json")


def test_snapshot_object_disappeared_is_dataset_changed(store):
    expect = store.stat("meta/info.json")
    del store._client.objects["pre/meta/info.json"]
    with pytest.raises(DatasetChangedError, match="disappeared"):
        store.get_bytes("meta/info.json", expect=expect)


def test_list_objects(store):
    objs = store.list_objects("data/")
    assert [o.relpath for o in objs] == ["data/f0.parquet"]
    assert objs[0].etag == "etag-pre/data/f0.parquet"


def test_list_dirs_uses_delimiter_and_returns_immediate_sorted_children():
    client = FakeClient(
        {
            "pre/train/b/meta/info.json": b"{}",
            "pre/train/a/meta/info.json": b"{}",
            "pre/train/a/videos/cam/file.mp4": b"video",
        }
    )
    calls = []
    paginator = client.get_paginator("list_objects_v2")
    original = paginator.paginate

    def paginate(**kwargs):
        calls.append(kwargs)
        yield from original(**kwargs)

    client.get_paginator = lambda name: type(
        "P", (), {"paginate": staticmethod(paginate)}
    )()
    store = S3Storage("s3://bkt/pre", client=client)

    assert store.list_dirs("train") == ["a", "b"]
    assert calls == [{"Bucket": "bkt", "Prefix": "pre/train/", "Delimiter": "/"}]


def test_list_dirs_rejects_common_prefix_outside_requested_root(store):
    class Paginator:
        def paginate(self, **kwargs):
            yield {"CommonPrefixes": [{"Prefix": "pre/other/"}]}

    store._client.get_paginator = lambda name: Paginator()
    with pytest.raises(StorageError, match="outside the requested prefix"):
        store.list_dirs("train")


def test_list_dirs_rejects_slash_only_prefix_like_local_storage(store):
    # LocalStorage.list_dirs("/") raises through _abspath, so the S3 backend
    # must not silently fall back to listing the whole dataset root.
    with pytest.raises(ValueError, match="empty relpath"):
        store.list_dirs("/")


def test_list_objects_skips_directory_markers_and_rejects_bad_keys(store):
    class Paginator:
        def __init__(self, entries):
            self.entries = entries

        def paginate(self, **kwargs):
            yield {"Contents": self.entries}

    store._client.get_paginator = lambda name: Paginator(
        [
            {"Key": "pre/data/", "Size": 0},
            {"Key": "pre/data/f0", "Size": 1},
        ]
    )
    assert [obj.relpath for obj in store.list_objects("data/")] == ["data/f0"]

    store._client.get_paginator = lambda name: Paginator(
        [
            {"Key": "pre/other/file", "Size": 1},
        ]
    )
    with pytest.raises(StorageError, match="outside the requested prefix"):
        store.list_objects("data/")

    store._client.get_paginator = lambda name: Paginator(
        [
            {"Key": "pre/data/../escape", "Size": 1},
        ]
    )
    with pytest.raises(StorageError, match="non-canonical"):
        store.list_objects("data/")


def test_auth_error(store):
    def deny(**kw):
        raise ClientError(
            {
                "Error": {"Code": "AccessDenied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "GetObject",
        )

    store._client.get_object = deny
    with pytest.raises(StorageAuthError):
        store.get_bytes("meta/info.json")


@pytest.mark.parametrize(
    "code",
    [
        "InvalidToken",
        "ExpiredToken",
        "SignatureDoesNotMatch",
        "AuthFailure",
    ],
)
def test_auth_error_codes_are_classified(store, code):
    def deny(**kw):
        raise ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": 400}},
            "GetObject",
        )

    store._client.get_object = deny
    with pytest.raises(StorageAuthError):
        store.get_bytes("meta/info.json")


def test_known_oversize_rejected_before_get():
    client = FakeClient({"pre/data/big": b"x"})
    calls = 0
    original = client.get_object

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    client.get_object = counted
    store = S3Storage("s3://bkt/pre", client=client, max_object_bytes=10)
    expect = ObjectInfo("data/big", 11, "etag-pre/data/big", None, None)
    with pytest.raises(StorageError, match="max_object_bytes"):
        store.get_bytes("data/big", expect=expect)
    assert calls == 0


def test_oversize_response_body_is_closed():
    class TrackingBody(io.BytesIO):
        close_called = False

        def close(self):
            self.close_called = True
            super().close()

    client = FakeClient({})
    body = TrackingBody(b"x")
    client.get_object = lambda **kwargs: {"Body": body, "ContentLength": 11}
    store = S3Storage("s3://bkt/pre", client=client, max_object_bytes=10)
    with pytest.raises(StorageError, match="max_object_bytes"):
        store.get_bytes("data/big")
    assert body.close_called


def test_stream_failure_retries_whole_get_and_closes_body(monkeypatch):
    class FailingBody(io.BytesIO):
        close_called = False

        def read(self, *args):
            raise OSError("connection reset")

        def close(self):
            self.close_called = True
            super().close()

    client = FakeClient({})
    failed = FailingBody(b"abc")
    calls = 0

    def get_object(**kwargs):
        nonlocal calls
        calls += 1
        body = failed if calls == 1 else io.BytesIO(b"abc")
        return {"Body": body, "ContentLength": 3}

    client.get_object = get_object
    monkeypatch.setattr("dfp.storage.s3.time.sleep", lambda _: None)
    store = S3Storage("s3://bkt/pre", client=client)
    assert store.get_bytes("data/file") == b"abc"
    assert calls == 2 and failed.close_called


def test_expect_size_checked_when_response_omits_content_length():
    client = FakeClient({})
    client.get_object = lambda **kwargs: {
        "Body": io.BytesIO(b"changed"),
        "ETag": '"same"',
    }
    store = S3Storage("s3://bkt/pre", client=client)
    expect = ObjectInfo("data/file", 3, None, None, None)
    with pytest.raises(DatasetChangedError, match="size changed"):
        store.get_bytes("data/file", expect=expect)


def test_paginated_listing_retries_from_scratch(monkeypatch):
    client = FakeClient({"pre/data/f0": b"0"})
    paginator_calls = 0

    def get_paginator(name):
        nonlocal paginator_calls
        paginator_calls += 1
        attempt = paginator_calls

        class Paginator:
            def paginate(self, **kwargs):
                if attempt == 1:
                    raise ClientError(
                        {
                            "Error": {"Code": "InternalError"},
                            "ResponseMetadata": {"HTTPStatusCode": 500},
                        },
                        "ListObjectsV2",
                    )
                yield {"Contents": [{"Key": "pre/data/f0", "Size": 1, "ETag": '"e"'}]}

        return Paginator()

    client.get_paginator = get_paginator
    monkeypatch.setattr("dfp.storage.s3.time.sleep", lambda _: None)
    store = S3Storage("s3://bkt/pre", client=client)
    assert [obj.relpath for obj in store.list_objects("data/")] == ["data/f0"]
    assert paginator_calls == 2


def test_list_dirs_retry_restarts_delimiter_listing(monkeypatch):
    client = FakeClient({})
    paginator_calls = 0

    def get_paginator(name):
        nonlocal paginator_calls
        paginator_calls += 1
        attempt = paginator_calls

        class Paginator:
            def paginate(self, **kwargs):
                if attempt == 1:
                    raise ClientError(
                        {
                            "Error": {"Code": "InternalError"},
                            "ResponseMetadata": {"HTTPStatusCode": 500},
                        },
                        "ListObjectsV2",
                    )
                yield {
                    "CommonPrefixes": [
                        {"Prefix": "pre/train/b/"},
                        {"Prefix": "pre/train/a/"},
                        {"Prefix": "pre/train/a/"},
                    ]
                }

        return Paginator()

    client.get_paginator = get_paginator
    monkeypatch.setattr("dfp.storage.s3.time.sleep", lambda _: None)
    store = S3Storage("s3://bkt/pre", client=client)

    assert store.list_dirs("train") == ["a", "b"]
    assert paginator_calls == 2


@pytest.mark.parametrize("section", [None, "mys3"])
def test_petrel_sections_ignore_legacy_environment(tmp_path, monkeypatch, section):
    for name in ("deep_infer_access_key", "deep_infer_secret_key", "deep_infer_host"):
        monkeypatch.setenv(name, "ignored-env-value")
    conf = tmp_path / "petrel.conf"
    conf.write_text(
        "[DEFAULT]\naccess_key = default-ak\nsecret_key = default-sk\nhost_base = default.test\n[mys3]\naccess_key = named-ak\nsecret_key = named-sk\nhost_base = named.test\n"
    )
    monkeypatch.setenv("PETRELOSS_CONF", str(conf))
    captured = {}

    def client(service, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("boto3.client", client)
    S3Storage(("mys3:" if section else "") + "s3://bucket/prefix")
    prefix = "named" if section else "default"
    assert captured["aws_access_key_id"] == prefix + "-ak"
    assert captured["aws_secret_access_key"] == prefix + "-sk"
    assert captured["endpoint_url"] == "https://" + prefix + ".test"
