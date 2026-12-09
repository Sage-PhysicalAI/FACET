from .base import (  # noqa: F401
    MAX_OBJECT_BYTES,
    DatasetChangedError,
    ObjectInfo,
    ObjectMissingError,
    Storage,
    StorageAuthError,
    StorageError,
    validate_bare_uri,
    validate_relpath,
)


import re
from pathlib import Path

_S3_URI_RE = re.compile(r"^(?:[^:/]+:)?s3://")


def is_s3_uri(root_uri: str) -> bool:
    """Report whether ``root_uri`` selects the S3 backend.

    Backend selection and S3-specific URI validation must agree, so every
    caller that needs to know "is this an S3 URI?" shares this one predicate.
    """
    # Match only a URI prefix so a local path containing "s3://" stays local.
    return bool(_S3_URI_RE.match(root_uri))


def open_storage(root_uri: str):
    if is_s3_uri(root_uri):
        from .s3 import S3Storage

        return S3Storage(root_uri)
    from .local import LocalStorage

    return LocalStorage(root_uri)


def canonicalize_root_uri(root_uri: str) -> str:
    """Return the canonical, credential-free form of a storage root URI.

    Backend dispatch and each backend's URI grammar live in this package, so
    "what does a canonical root look like?" stays a storage question rather
    than knowledge every consumer of root URIs re-implements.
    """
    if not isinstance(root_uri, str):
        raise ValueError("storage root URI must be a string")
    if is_s3_uri(root_uri):
        from .s3 import format_storage_uri, parse_storage_uri

        return format_storage_uri(*parse_storage_uri(root_uri))
    if not root_uri:
        raise ValueError("storage root URI must be non-empty")
    validate_bare_uri(root_uri)
    return str(Path(root_uri).resolve())


def join_root_uri(root_uri: str, relative_path: str) -> str:
    """Join an already-canonical root URI to a storage-safe relative path.

    The root must be a ``canonicalize_root_uri`` result; the join does not
    re-canonicalize, so callers that join many paths under one root do not
    re-resolve the same root once per path.
    """
    validate_relpath(relative_path)
    if is_s3_uri(root_uri):
        return f"{root_uri}/{relative_path}"
    return str(Path(root_uri) / relative_path)
