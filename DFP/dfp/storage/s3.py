"""S3/Petrel backend that confines credentials to client construction."""

from __future__ import annotations

import configparser
import contextlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from botocore.exceptions import (
    ClientError,
    ConnectionError as BotoConnectionError,
    HTTPClientError,
    IncompleteReadError,
)

from .base import (
    MAX_OBJECT_BYTES,
    DatasetChangedError,
    ObjectInfo,
    ObjectMissingError,
    StorageAuthError,
    StorageError,
    parquet_table,
    validate_bare_uri,
    validate_relpath,
)

_URI_RE = re.compile(
    r"^(?:(?P<section>[A-Za-z0-9_.-]+):)?s3://"
    r"(?P<bucket>[A-Za-z0-9][A-Za-z0-9._-]*)(?:/(?P<prefix>.*))?$"
)
_TRANSIENT_RETRIES = 3
_TRANSIENT_CLIENT_CODES = {
    "InternalError",
    "RequestTimeout",
    "RequestTimeoutException",
    "SlowDown",
    "Throttling",
    "ThrottlingException",
}
_TRANSIENT_ERRORS = (BotoConnectionError, HTTPClientError, IncompleteReadError, OSError)
_AUTH_ERROR_CODES = {
    "AccessDenied",
    "AuthFailure",
    "AuthorizationHeaderMalformed",
    "ExpiredToken",
    "InvalidAccessKeyId",
    "InvalidToken",
    "MissingAuthenticationToken",
    "SignatureDoesNotMatch",
    "TokenRefreshRequired",
    "UnrecognizedClientException",
}


def parse_storage_uri(uri: str) -> tuple[str | None, str, str]:
    m = _URI_RE.fullmatch(uri)
    if not m:
        raise ValueError(f"not an s3 uri: {uri!r}")
    section, bucket = m.group("section"), m.group("bucket")
    if section in (".", "..") or bucket in (".", ".."):
        raise ValueError(f"non-canonical s3 uri: {uri!r}")
    raw_prefix = m.group("prefix") or ""
    validate_bare_uri(uri)
    if raw_prefix.startswith("/") or "//" in raw_prefix:
        raise ValueError(f"non-canonical s3 prefix in uri: {uri!r}")
    prefix = raw_prefix.rstrip("/")
    if prefix:
        validate_relpath(prefix)
    return section, bucket, prefix


def format_storage_uri(section: str | None, bucket: str, prefix: str) -> str:
    """Render the canonical S3 URI for parsed components.

    Kept beside ``parse_storage_uri`` because it is that parser's inverse: the
    URI grammar has exactly one reader and one writer, so widening it stays a
    change to this module rather than to every caller that rebuilds a URI.
    """
    section_prefix = f"{section}:" if section else ""
    suffix = f"/{prefix}" if prefix else ""
    return f"{section_prefix}s3://{bucket}{suffix}"


def load_petreloss_section(section: str | None) -> dict:
    conf_path = os.environ.get("PETRELOSS_CONF") or str(Path.home() / ".petreloss.conf")
    parser = configparser.ConfigParser()
    label = section or "DEFAULT"
    try:
        if not parser.read(conf_path):
            raise StorageAuthError(f"petreloss conf not found: {conf_path}")
        if section and not parser.has_section(section):
            raise StorageAuthError(
                f"petreloss section {section!r} not found in {conf_path}"
            )
        sec = parser[section] if section else parser["DEFAULT"]
        access_key = sec.get("access_key")
        secret_key = sec.get("secret_key")
        endpoint = sec.get("host_base") or sec.get("endpoint")
        try:
            verify_ssl = sec.getboolean("verify_ssl", fallback=True)
        except ValueError as err:
            raise StorageAuthError(
                f"petreloss section {label!r} has invalid verify_ssl"
            ) from err
    except configparser.Error as err:
        raise StorageAuthError(f"invalid petreloss conf {conf_path}: {err}") from err
    missing = [
        name
        for name, value in (("access_key", access_key), ("secret_key", secret_key))
        if not value
    ]
    if missing:
        raise StorageAuthError(
            f"petreloss section {label!r} missing required fields: {missing}"
        )
    return {
        "access_key": access_key,
        "secret_key": secret_key,
        "endpoint": endpoint,
        "verify_ssl": verify_ssl,
    }


def _make_client(section: str | None):
    import boto3

    creds = load_petreloss_section(section)
    endpoint = creds["endpoint"]
    if endpoint and "://" not in endpoint:
        # A scheme-less host_base must not silently downgrade the connection to
        # plaintext: default to TLS and make http:// an explicit operator
        # choice in the petreloss conf.
        endpoint = f"https://{endpoint}"
    client_kwargs: dict[str, Any] = {
        "endpoint_url": endpoint,
        "aws_access_key_id": creds["access_key"],
        "aws_secret_access_key": creds["secret_key"],
    }
    if not creds["verify_ssl"]:
        # Only an explicit opt-out is passed through. botocore resolves
        # AWS_CA_BUNDLE / REQUESTS_CA_BUNDLE / the profile ca_bundle only while
        # ``verify`` is unset, so passing True would silently pin every
        # connection to the default certifi bundle instead.
        client_kwargs["verify"] = False
    return boto3.client("s3", **client_kwargs)


def _classify(err: ClientError, relpath: str) -> Exception:
    code = err.response.get("Error", {}).get("Code", "")
    status = err.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
    if status == 412 or code == "PreconditionFailed":
        return DatasetChangedError(f"{relpath}: If-Match failed")
    if status == 404 or code in ("NoSuchKey", "404"):
        return ObjectMissingError(relpath)
    if status in (401, 403) or code in _AUTH_ERROR_CODES:
        return StorageAuthError(f"{relpath}: access denied")
    return StorageError(f"{relpath}: {code} (HTTP {status})")


class S3Storage:
    def __init__(
        self, uri: str, client: Any = None, max_object_bytes: int = MAX_OBJECT_BYTES
    ) -> None:
        self._section, self._bucket, self._prefix = parse_storage_uri(uri)
        self._client = client if client is not None else _make_client(self._section)
        self._max_bytes = max_object_bytes

    def endpoint_host(self) -> str:
        endpoint = (
            getattr(self._client.meta, "endpoint_url", "")
            if hasattr(self._client, "meta")
            else ""
        )
        parsed = urlsplit(endpoint if "://" in endpoint else f"//{endpoint}")
        # ``hostname`` deliberately strips URL userinfo.  Provenance must
        # never persist credentials even if a custom client exposes a malformed
        # endpoint URL containing them.
        return parsed.hostname or ""

    def provenance(self) -> dict[str, str]:
        return {
            "kind": "s3",
            "section": self._section or "DEFAULT",
            "endpoint_host": self.endpoint_host(),
        }

    def _key(self, relpath: str) -> str:
        validate_relpath(relpath)
        return f"{self._prefix}/{relpath}" if self._prefix else relpath

    def _listing_prefix(self, relprefix: str) -> str:
        """Build the bucket-level prefix a listing under ``relprefix`` scans.

        Only a genuinely empty ``relprefix`` means "the dataset root". A
        non-empty prefix goes through ``_key``, so one that strips to nothing
        (e.g. ``"/"``) raises ``empty relpath`` instead of silently widening the
        listing to unrelated roots.
        """
        if relprefix:
            return self._key(relprefix.rstrip("/")) + "/"
        return f"{self._prefix}/" if self._prefix else ""

    def _retrying(self, fn, relpath: str):
        for attempt in range(_TRANSIENT_RETRIES + 1):
            try:
                return fn()
            except ClientError as err:
                code = err.response.get("Error", {}).get("Code", "")
                status = err.response.get("ResponseMetadata", {}).get(
                    "HTTPStatusCode", 0
                )
                transient = (
                    status == 429
                    or 500 <= status < 600
                    or code in _TRANSIENT_CLIENT_CODES
                )
                if transient and attempt < _TRANSIENT_RETRIES:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise _classify(err, relpath) from err
            except _TRANSIENT_ERRORS as err:
                if attempt < _TRANSIENT_RETRIES:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise StorageError(
                    f"{relpath}: transient S3 failure after "
                    f"{_TRANSIENT_RETRIES + 1} attempts ({type(err).__name__})"
                ) from None

    def put_bytes_if_absent(self, relpath: str, data: bytes) -> None:
        """Create one complete object without overwriting an existing version."""
        import hashlib

        self._retrying(
            lambda: self._client.put_object(
                Bucket=self._bucket,
                Key=self._key(relpath),
                Body=data,
                ContentType="application/json",
                IfNoneMatch="*",
                Metadata={"sha256": hashlib.sha256(data).hexdigest()},
            ),
            relpath,
        )

    def exists(self, relpath: str) -> bool:
        try:
            self.stat(relpath)
            return True
        except ObjectMissingError:
            return False

    def stat(self, relpath: str) -> ObjectInfo:
        head = self._retrying(
            lambda: self._client.head_object(
                Bucket=self._bucket, Key=self._key(relpath)
            ),
            relpath,
        )
        mtime = head.get("LastModified")
        return ObjectInfo(
            relpath=relpath,
            size=head["ContentLength"],
            etag=(head.get("ETag") or "").strip('"') or None,
            version_id=head.get("VersionId"),
            mtime_ns=int(mtime.timestamp() * 1e9) if mtime else None,
        )

    def list_objects(self, prefix: str, suffix: str | None = None) -> list[ObjectInfo]:
        full = self._listing_prefix(prefix)

        def list_once() -> list[ObjectInfo]:
            # The iterator performs network calls lazily.  Keep its complete
            # consumption inside the retry boundary; a retry starts a fresh
            # paginator and therefore cannot duplicate already collected rows.
            out: list[ObjectInfo] = []
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self._bucket, Prefix=full):
                for entry in page.get("Contents", []):
                    key = entry.get("Key")
                    size = entry.get("Size")
                    if not isinstance(key, str) or not key.startswith(full):
                        raise StorageError(
                            f"{prefix or '<dataset-root>'}: S3 listing returned "
                            f"an object outside the requested prefix"
                        )
                    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                        raise StorageError(
                            f"{key}: S3 listing returned an invalid size"
                        )
                    rel = key
                    if self._prefix:
                        rel = rel[len(self._prefix) + 1 :]
                    # Object stores often materialize directory marker keys.
                    # They are not readable dataset objects and must not enter
                    # fingerprints, while every other returned key must obey
                    # the same canonical relpath boundary as direct reads.
                    if rel.endswith("/"):
                        continue
                    try:
                        validate_relpath(rel)
                    except ValueError as error:
                        raise StorageError(
                            f"{key}: S3 listing returned a non-canonical key"
                        ) from error
                    if suffix and not rel.endswith(suffix):
                        continue
                    mtime = entry.get("LastModified")
                    out.append(
                        ObjectInfo(
                            relpath=rel,
                            size=size,
                            etag=(entry.get("ETag") or "").strip('"') or None,
                            version_id=entry.get("VersionId"),
                            mtime_ns=int(mtime.timestamp() * 1e9) if mtime else None,
                        )
                    )
            return out

        out = self._retrying(list_once, prefix or "<dataset-root>")
        out.sort(key=lambda o: o.relpath)
        return out

    def list_dirs(self, relprefix: str) -> list[str]:
        full = self._listing_prefix(relprefix)
        # Only used to label errors; the prefix itself is already validated.
        relative = relprefix.rstrip("/")

        def list_once() -> list[str]:
            seen: set[str] = set()
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(
                Bucket=self._bucket,
                Prefix=full,
                Delimiter="/",
            ):
                for entry in page.get("CommonPrefixes", []):
                    prefix = entry.get("Prefix")
                    if (
                        not isinstance(prefix, str)
                        or not prefix.startswith(full)
                        or not prefix.endswith("/")
                    ):
                        raise StorageError(
                            f"{relative or '<dataset-root>'}: S3 listing returned "
                            "a directory outside the requested prefix"
                        )
                    child = prefix[len(full) : -1]
                    if not child or "/" in child:
                        raise StorageError(
                            f"{prefix}: S3 listing returned a non-immediate directory"
                        )
                    try:
                        validate_relpath(child)
                    except ValueError as error:
                        raise StorageError(
                            f"{prefix}: S3 listing returned a non-canonical directory"
                        ) from error
                    seen.add(child)
            return sorted(seen)

        return self._retrying(list_once, relative or "<dataset-root>")

    def download_to(self, relpath, destination, *, expect=None):
        """Stream a pinned object to a seekable file, including objects >2 GiB."""
        info = expect or self.stat(relpath)
        kwargs = {}
        if info.etag:
            kwargs["IfMatch"] = info.etag
        if info.version_id:
            kwargs["VersionId"] = info.version_id

        def transfer():
            destination.seek(0)
            destination.truncate()
            response = self._client.get_object(
                Bucket=self._bucket, Key=self._key(relpath), **kwargs
            )
            body = response["Body"]
            count = 0
            try:
                if response.get("ContentLength", info.size) != info.size:
                    raise DatasetChangedError(f"{relpath}: size changed")
                if info.etag and (response.get("ETag") or "").strip('"') != info.etag:
                    raise DatasetChangedError(f"{relpath}: ETag changed")
                while True:
                    block = body.read(1024 * 1024)
                    if not block:
                        break
                    count += len(block)
                    if count > info.size:
                        raise DatasetChangedError(f"{relpath}: object grew")
                    destination.write(block)
            finally:
                body.close()
            if count != info.size:
                raise IncompleteReadError(actual_bytes=count, expected_bytes=info.size)

        self._retrying(transfer, relpath)

    def get_bytes(self, relpath: str, *, expect: ObjectInfo | None = None) -> bytes:
        key = self._key(relpath)
        if expect is not None and expect.size > self._max_bytes:
            raise StorageError(
                f"{relpath}: size {expect.size} exceeds "
                f"max_object_bytes {self._max_bytes}"
            )
        kwargs: dict[str, Any] = {}
        if expect is not None and expect.etag:
            kwargs["IfMatch"] = expect.etag

        def get_once() -> bytes:
            resp = self._client.get_object(Bucket=self._bucket, Key=key, **kwargs)
            body = resp["Body"]
            declared_size = resp.get("ContentLength")
            response_etag = (resp.get("ETag") or "").strip('"') or None
            try:
                if declared_size is not None and declared_size > self._max_bytes:
                    raise StorageError(
                        f"{relpath}: size {declared_size} exceeds "
                        f"max_object_bytes {self._max_bytes}"
                    )
                if expect is not None:
                    if declared_size is not None and declared_size != expect.size:
                        raise DatasetChangedError(
                            f"{relpath}: ContentLength changed "
                            f"({declared_size} != {expect.size})"
                        )
                    if expect.etag and response_etag and response_etag != expect.etag:
                        raise DatasetChangedError(
                            f"{relpath}: ETag changed during read"
                        )
                data = body.read(self._max_bytes + 1)
            finally:
                with contextlib.suppress(Exception):
                    body.close()
            if len(data) > self._max_bytes:
                raise StorageError(f"{relpath}: body exceeds max_object_bytes")
            if declared_size is not None and len(data) != declared_size:
                raise IncompleteReadError(
                    actual_bytes=len(data), expected_bytes=declared_size
                )
            if expect is not None and len(data) != expect.size:
                raise DatasetChangedError(
                    f"{relpath}: object size changed ({len(data)} != {expect.size})"
                )
            return data

        try:
            return self._retrying(get_once, relpath)
        except ObjectMissingError:
            if expect is not None:
                raise DatasetChangedError(
                    f"{relpath}: snapshot object disappeared before read"
                ) from None
            raise

    def get_json(self, relpath: str, *, expect: ObjectInfo | None = None) -> Any:
        return json.loads(self.get_bytes(relpath, expect=expect).decode("utf-8"))

    def read_parquet(
        self,
        relpath: str,
        columns: list[str] | None = None,
        *,
        optional_columns: list[str] | None = None,
        expect: ObjectInfo | None = None,
    ):
        data = self.get_bytes(relpath, expect=expect)
        return parquet_table(data, columns, optional_columns)
