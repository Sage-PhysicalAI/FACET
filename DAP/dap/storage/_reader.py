"""Seekable, conditionally pinned S3 reads for projected Parquet inspection."""
from __future__ import annotations

import io
from typing import Any

from dap.contracts import ObjectRef
from dap.storage.objects import ConflictError, ObjectStore


class ObjectReader(io.RawIOBase):
    """Fetch requested byte ranges without downloading objects to local caches."""

    def __init__(self, store: ObjectStore, reference: ObjectRef) -> None:
        """Bind the object identity used for every range request."""
        super().__init__()
        self.store = store
        self.reference = reference
        self.position = 0

    def readable(self) -> bool:
        """Support buffered binary reads."""
        return True

    def seekable(self) -> bool:
        """Support Parquet footer and column seeks."""
        return True

    def tell(self) -> int:
        """Return the absolute object cursor."""
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the cursor without fetching skipped data."""
        starts = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.reference.size}
        if whence not in starts or starts[whence] + offset < 0:
            raise ValueError('Invalid object seek')
        self.position = starts[whence] + offset
        return self.position

    def readinto(self, buffer: bytearray) -> int:
        """Read a bounded range, rejecting changed or truncated objects."""
        from botocore.exceptions import ClientError

        size = min(len(buffer), self.reference.size - self.position)
        if size <= 0:
            return 0
        request: dict[str, Any] = {'Bucket': self.store.bucket, 'Key': self.store._key(self.reference.key),
                                   'Range': f'bytes={self.position}-{self.position + size - 1}'}
        request.update({'VersionId': self.reference.version_id} if self.reference.version_id
                       else {'IfMatch': self.reference.etag})
        try:
            response = self.store._s3().get_object(**request)
        except ClientError as exc:
            code = str(exc.response['Error']['Code'])
            if code in {'412', 'PreconditionFailed', '404', 'NoSuchKey', 'NoSuchVersion'}:
                raise ConflictError(f'Pinned object changed: {self.reference.key}') from exc
            raise
        status = response.get('ResponseMetadata', {}).get('HTTPStatusCode')
        with response['Body'] as body:
            if status is not None and status != 206:
                raise ValueError(f'Object server did not honor Range: {self.reference.key}')
            # Never consume an unbounded body if a server ignores Range.
            data = body.read(size + 1)
        if len(data) != size:
            raise ValueError(f'Truncated object range: {self.reference.key}')
        buffer[:size] = data
        self.position += size
        return size
