"""Object reads and conditional writes with matching local/S3 semantics."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import urlsplit
from uuid import uuid4

from dap.contracts import ObjectRef, canonical_json, relative_key


class ConflictError(RuntimeError):
    """The object changed since it was read, or an exclusive create lost."""


def file_hash(path: Path) -> str:
    """Hash a file in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ObjectStore:
    """Root-scoped object access; credentials remain in the SDK provider chain.

    Example:
        store = ObjectStore("s3://annotations/release", {"credential_profile": "writer"})
        store.write_json("plan.json", {"version": 1}, create=True)
    """

    def __init__(self, uri: str, options: dict[str, Any] | None = None) -> None:
        """Select a local directory or lazy S3 client for one root."""
        self.options = options or {}
        self.client: Any = None
        self.root: Path | None = None
        parsed = urlsplit(uri)
        if parsed.scheme == "s3":
            if not parsed.netloc or parsed.query or parsed.fragment or parsed.username or parsed.password:
                raise ValueError("S3 root must have a bucket and no query/fragment")
            self.bucket = parsed.netloc
            self.prefix = parsed.path.strip("/")
            if self.prefix:
                relative_key(self.prefix)
            self.uri = f"s3://{self.bucket}" + (f"/{self.prefix}" if self.prefix else "")
        elif parsed.scheme in {"", "file"}:
            if parsed.scheme == "file" and parsed.netloc:
                raise ValueError("Remote file:// hosts are not supported")
            self.root = Path(parsed.path if parsed.scheme else uri).expanduser().resolve()
            self.uri = str(self.root)
        else:
            raise ValueError(f"Unsupported storage scheme: {parsed.scheme}")

    def _s3(self) -> Any:
        """Construct a configured client only for actual S3 operations."""
        if self.client is None:
            import boto3
            from botocore.config import Config
            from botocore import UNSIGNED
            from botocore.session import Session

            sdk_session = Session()
            credentials_file = os.environ.get(
                "AWS_SHARED_CREDENTIALS_FILE",
                str(Path(__file__).resolve().parents[2] / ".aws" / "credentials"),
            )
            sdk_session.set_config_variable("credentials_file", credentials_file)
            session = boto3.Session(
                botocore_session=sdk_session,
                profile_name=self.options.get("credential_profile"),
            )
            config = {"s3": {"addressing_style": self.options.get("addressing_style", "auto")}}
            if self.options.get("anonymous", False):
                config["signature_version"] = UNSIGNED
            self.client = session.client("s3", endpoint_url=self.options.get("endpoint_url"),
                                         region_name=self.options.get("region"), config=Config(**config))
        return self.client

    def _key(self, key: str) -> str:
        """Join a validated relative key to the S3 prefix."""
        relative_key(key)
        return f"{self.prefix}/{key}" if self.prefix else key

    def _path(self, key: str) -> Path:
        """Resolve a local key without following symlinks outside the root."""
        assert self.root is not None
        path = self.root / relative_key(key)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError(f"Object path escapes root: {key}")
        return path

    def stat(self, key: str) -> ObjectRef:
        """Get a pinned object reference; permission errors remain errors."""
        if self.root is not None:
            path = self._path(key)
            if self.options.get("immutable_videos") and path.suffix.lower() == '.mp4':
                info = path.stat()
                return ObjectRef(key, f'local-video:{info.st_size}:{info.st_mtime_ns}', info.st_size)
            return ObjectRef(key, file_hash(path), path.stat().st_size)
        from botocore.exceptions import ClientError
        try:
            result = self._s3().head_object(Bucket=self.bucket, Key=self._key(key))
        except ClientError as exc:
            if str(exc.response["Error"]["Code"]) in {"404", "NoSuchKey", "NotFound"}:
                raise FileNotFoundError(key) from exc
            raise
        return ObjectRef(key, result["ETag"], result["ContentLength"], result.get("VersionId"))

    def read(self, key: str, expected: ObjectRef | None = None) -> bytes:
        """Read control data, optionally enforcing a planned source identity."""
        if self.root is not None:
            data = self._path(key).read_bytes()
            if expected and (hashlib.sha256(data).hexdigest() != expected.etag or len(data) != expected.size):
                raise ConflictError(f"Source changed: {key}")
            return data
        from botocore.exceptions import ClientError
        request = {"Bucket": self.bucket, "Key": self._key(key)}
        if expected:
            request.update({"VersionId": expected.version_id} if expected.version_id else {"IfMatch": expected.etag})
        try:
            result = self._s3().get_object(**request)
            with result["Body"] as stream:
                data = stream.read()
        except ClientError as exc:
            code = str(exc.response["Error"]["Code"])
            if code in {"404", "NoSuchKey", "NoSuchVersion"}:
                raise FileNotFoundError(key) from exc
            if code in {"412", "PreconditionFailed"}:
                raise ConflictError(f"Source changed: {key}") from exc
            raise
        if expected and len(data) != expected.size:
            raise ConflictError(f"Source size changed: {key}")
        return data

    def read_json(self, key: str) -> dict[str, Any]:
        """Read a JSON control object and reject non-object payloads."""
        value = json.loads(self.read(key))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {key}")
        return value

    def write_json(self, key: str, value: dict[str, Any], *, expected: str | None = None, create: bool = False) -> ObjectRef:
        """Atomically create or compare-and-swap a small JSON control object."""
        return self.write(key, canonical_json(value), expected=expected, create=create)

    def write(self, key: str, data: bytes, *, expected: str | None = None, create: bool = False) -> ObjectRef:
        """Write bytes, enforcing conditions at the server or under a local lock."""
        if expected is not None and create:
            raise ValueError("Choose expected revision or exclusive creation")
        if self.root is not None:
            from filelock import FileLock
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = self.root / ".locks" / hashlib.sha256(key.encode()).hexdigest()
            lock.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(lock)):
                exists = path.is_file()
                if (create and exists) or (expected is not None and (not exists or file_hash(path) != expected)):
                    raise ConflictError(f"Conditional write failed: {key}")
                temporary = path.with_name(f".{path.name}.{uuid4().hex}.partial")
                try:
                    with temporary.open("wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            return ObjectRef(key, hashlib.sha256(data).hexdigest(), len(data))
        from botocore.exceptions import ClientError
        request = {"Bucket": self.bucket, "Key": self._key(key), "Body": data}
        if create:
            request["IfNoneMatch"] = "*"
        if expected is not None:
            request["IfMatch"] = expected
        try:
            response = self._s3().put_object(**request)
        except ClientError as exc:
            if str(exc.response["Error"]["Code"]) in {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}:
                raise ConflictError(f"Conditional write failed: {key}") from exc
            raise
        return ObjectRef(key, response["ETag"], len(data), response.get("VersionId"))

    def list(self, prefix: str = "") -> Iterator[str]:
        """List files below a directory prefix deterministically without model imports."""
        if prefix:
            relative_key(prefix.rstrip("/"))
        if self.root is not None:
            start = self._path(prefix.rstrip("/")) if prefix else self.root
            if start.exists():
                for directory, folders, files in os.walk(start):
                    folders[:] = sorted(name for name in folders if not name.startswith('.'))
                    for name in sorted(files):
                        if not name.startswith('.'):
                            yield (Path(directory) / name).relative_to(self.root).as_posix()
            return
        full_prefix = "/".join(part for part in [self.prefix, prefix.rstrip("/")] if part)
        if full_prefix:
            full_prefix += "/"
        for page in self._s3().get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=full_prefix):
            for item in page.get("Contents", []):
                key = item["Key"][len(self.prefix) + 1:] if self.prefix else item["Key"]
                if not key.endswith("/"):
                    yield relative_key(key)

    def open_reader(self, reference: ObjectRef) -> BinaryIO:
        """Open pinned bytes for random reads without a local download cache."""
        import io
        from dap.storage._reader import ObjectReader

        if self.root is not None:
            if self.stat(reference.key) != reference:
                raise ConflictError(f"Pinned object changed: {reference.key}")
            return self._path(reference.key).open("rb")
        return io.BufferedReader(ObjectReader(self, reference))

    def list_references(self, prefix: str = "") -> Iterator[ObjectRef]:
        """List current object ETags and sizes without one S3 HEAD per object.

        S3 listings do not expose version IDs. Callers requiring a pinned
        version ID must additionally stat that object before accepting it.
        """
        if self.root is not None:
            for key in self.list(prefix):
                yield self.stat(key)
            return
        if prefix:
            relative_key(prefix.rstrip("/"))
        full_prefix = "/".join(part for part in [self.prefix, prefix.rstrip("/")] if part)
        if full_prefix:
            full_prefix += "/"
        for page in self._s3().get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=full_prefix):
            for item in page.get("Contents", []):
                key = item["Key"][len(self.prefix) + 1:] if self.prefix else item["Key"]
                if not key.endswith("/"):
                    yield ObjectRef(relative_key(key), item["ETag"], item["Size"])

    def directories(self, prefix: str = "") -> list[str]:
        """List immediate directories, allowing discovery to stop at dataset roots."""
        if self.root is not None:
            start = self._path(prefix) if prefix else self.root
            return sorted(path.relative_to(self.root).as_posix() for path in start.iterdir()
                          if path.is_dir() and not path.is_symlink() and not path.name.startswith("."))
        full_prefix = "/".join(part for part in [self.prefix, prefix] if part)
        if full_prefix:
            full_prefix += "/"
        result = []
        for page in self._s3().get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=full_prefix, Delimiter="/"):
            for item in page.get("CommonPrefixes", []):
                key = item["Prefix"].rstrip("/")
                result.append(key[len(self.prefix) + 1:] if self.prefix else key)
        return sorted(result)

    def download(self, reference: ObjectRef, destination: Path) -> None:
        """Stream a pinned object to a local file, rejecting source mutation."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.partial")
        try:
            if self.root is not None:
                is_video_reference = reference.etag.startswith('local-video:')
                if is_video_reference and self.stat(reference.key) != reference:
                    raise ConflictError(f"Source changed: {reference.key}")
                shutil.copyfile(self._path(reference.key), temporary)
                if (self.stat(reference.key) != reference if is_video_reference
                        else file_hash(temporary) != reference.etag):
                    raise ConflictError(f"Source changed: {reference.key}")
            else:
                from botocore.exceptions import ClientError
                request = {"Bucket": self.bucket, "Key": self._key(reference.key)}
                request.update({"VersionId": reference.version_id} if reference.version_id else {"IfMatch": reference.etag})
                try:
                    response = self._s3().get_object(**request)
                    with response["Body"] as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                except ClientError as exc:
                    if str(exc.response["Error"]["Code"]) in {"412", "PreconditionFailed"}:
                        raise ConflictError(f"Source changed: {reference.key}") from exc
                    raise
            if temporary.stat().st_size != reference.size:
                raise ConflictError(f"Source size changed: {reference.key}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def upload_unique(self, key: str, path: Path) -> dict[str, Any]:
        """Upload an attempt-unique artifact in bounded memory, recording its hash."""
        digest = file_hash(path)
        if self.root is not None:
            target = self._path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Attempt keys are unique. Exclusive creation also catches caller mistakes.
            temporary = target.with_name(f'.{target.name}.{uuid4().hex}.partial')
            try:
                with temporary.open("xb") as output, path.open("rb") as source:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                os.link(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            info = target.stat()
            if info.st_size != path.stat().st_size:
                raise RuntimeError(f"Uploaded size mismatch: {key}")
            return {**asdict(ObjectRef(key, digest, info.st_size)), "sha256": digest,
                    "local_identity": [info.st_size, info.st_mtime_ns, info.st_ino]}
        else:
            # Ceph deployments may reject the SDK's default CRC32 checksum.
            # Explicit SHA256 also applies to every part of multipart uploads.
            self._s3().upload_file(
                str(path), self.bucket, self._key(key),
                ExtraArgs={"Metadata": {"sha256": digest}, "ChecksumAlgorithm": "SHA256"},
            )
        reference = self.stat(key)
        if reference.size != path.stat().st_size:
            raise RuntimeError(f"Uploaded size mismatch: {key}")
        return {**asdict(reference), "sha256": digest}

    def delete(self, key: str, *, expected: str) -> None:
        """Remove a control object only while its ownership token still matches."""
        if self.root is not None:
            from filelock import FileLock
            lock = self.root / ".locks" / hashlib.sha256(key.encode()).hexdigest()
            lock.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(lock)):
                path = self._path(key)
                if file_hash(path) != expected:
                    raise ConflictError(f"Conditional delete failed: {key}")
                path.unlink()
            return
        from botocore.exceptions import ClientError
        try:
            self._s3().delete_object(Bucket=self.bucket, Key=self._key(key), IfMatch=expected)
        except ClientError as exc:
            if str(exc.response["Error"]["Code"]) in {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}:
                raise ConflictError(f"Conditional delete failed: {key}") from exc
            raise

    def publish_file(self, key: str, path: Path, *, expected: str | None,
                     sha256: str | None = None) -> ObjectRef:
        """Conditionally publish a file with bounded memory, including multipart S3.

        The caller holds the dataset publication lock. A missing expected token
        means exclusive creation; existing user files are never blindly replaced.

        Args:
            key: Native output path relative to this store.
            path: Validated local payload.
            expected: Previous native ETag, or None for exclusive creation.
            sha256: Already verified payload checksum, avoiding a second scan.

        Returns:
            The native object identity returned by the successful write.
        """
        digest = sha256 if sha256 is not None else file_hash(path)
        if self.root is not None:
            target = self._path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if expected is None or file_hash(target) != expected:
                    raise ConflictError(f"Output was modified: {key}")
            elif expected is not None:
                raise ConflictError(f"Output was removed: {key}")
            temporary = target.with_name(f".{target.name}.{uuid4().hex}.partial")
            try:
                shutil.copyfile(path, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            return ObjectRef(key, digest, path.stat().st_size)
        import base64
        from botocore.exceptions import ClientError
        client = self._s3()
        address = {"Bucket": self.bucket, "Key": self._key(key)}
        condition = {"IfMatch": expected} if expected is not None else {"IfNoneMatch": "*"}
        upload_id = None
        try:
            if path.stat().st_size <= 64 * 1024**2:
                with path.open("rb") as stream:
                    response = client.put_object(**address, **condition, Body=stream,
                                                 Metadata={"sha256": digest}, ChecksumAlgorithm="SHA256")
            else:
                upload_id = client.create_multipart_upload(**address, Metadata={"sha256": digest},
                                                           ChecksumAlgorithm="SHA256")["UploadId"]
                parts = []
                with path.open("rb") as stream:
                    for number, block in enumerate(iter(lambda: stream.read(64 * 1024**2), b""), 1):
                        checksum = base64.b64encode(hashlib.sha256(block).digest()).decode()
                        part = client.upload_part(**address, UploadId=upload_id, PartNumber=number,
                                                  Body=block, ChecksumSHA256=checksum)
                        parts.append({"PartNumber": number, "ETag": part["ETag"], "ChecksumSHA256": checksum})
                response = client.complete_multipart_upload(**address, **condition, UploadId=upload_id,
                                                            MultipartUpload={"Parts": parts})
                upload_id = None
        except ClientError as exc:
            if str(exc.response["Error"]["Code"]) in {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}:
                raise ConflictError(f"Output was modified: {key}") from exc
            raise
        finally:
            if upload_id is not None:
                client.abort_multipart_upload(**address, UploadId=upload_id)
        return ObjectRef(key, response["ETag"], path.stat().st_size, response.get("VersionId"))
