"""Local artifacts released after acknowledged native delivery."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from filelock import FileLock

from dap.contracts import ObjectRef, fingerprint
from dap.storage.objects import ConflictError, ObjectStore


class LocalArtifactStore(ObjectStore):
    """Keep intermediate bytes locally and retain small publication receipts.

    Deleted fragments are validated against their published file group. Only
    final artifacts can be downloaded again from the native output destination.
    No intermediate artifact is uploaded to a remote recovery directory.
    """

    def __init__(self, uri: str, destination: ObjectStore) -> None:
        """Bind a shared filesystem cache to the final output destination."""
        super().__init__(uri)
        if self.root is None:
            raise ValueError("Local artifact state requires a shared filesystem path")
        self.destination = destination
        self._verified_publications: set[ObjectRef] = set()

    def _released(self, key: str) -> dict[str, Any]:
        """Load cleanup evidence and verify the immutable published group."""
        record = super().read_json(f"_released/{fingerprint(key)}.json")
        for reference in record["published"]:
            pinned = ObjectRef(**reference)
            if pinned not in self._verified_publications:
                if self.destination.stat(pinned.key) != pinned:
                    raise ConflictError(f"Published file changed after cache cleanup: {pinned.key}")
                self._verified_publications.add(pinned)
        return record

    def metadata_delivery(self, journal_key: str, native_key: str) -> dict[str, Any] | None:
        """Recover ownership of existing metadata from local delivery journals.

        An absent or changed native object is never adopted.
        """
        try:
            record = self.read_json(journal_key)
        except FileNotFoundError:
            return None
        pinned = ObjectRef(**record["reference"])
        if pinned.key != native_key:
            raise ValueError("Metadata delivery journal targets a different native path")
        try:
            current = self.destination.stat(native_key)
        except FileNotFoundError:
            return None
        if current != pinned:
            raise ConflictError(f"Previously delivered metadata changed: {native_key}")
        return record

    def stat(self, key: str) -> ObjectRef:
        """Validate local bytes or the publication evidence for deleted bytes."""
        try:
            return super().stat(key)
        except FileNotFoundError:
            return ObjectRef(**self._released(key)["source"])

    def read(self, key: str, expected: ObjectRef | None = None) -> bytes:
        """Read local control data or explicitly requested, released final bytes."""
        try:
            return super().read(key, expected)
        except FileNotFoundError:
            if not key.startswith(('_units/', '_objects/', '_native/')):
                raise
            record = self._released(key)
        if expected is not None and ObjectRef(**record['source']) != expected:
            raise ConflictError(f'Released artifact identity mismatch: {key}')
        if record['native'] is None:
            raise FileNotFoundError(f'Intermediate artifact removed after publication: {key}')
        native = ObjectRef(**record['native'])
        return self.destination.read(native.key, native)

    def download(self, reference: ObjectRef, destination: Path) -> None:
        """Restore a released final file; intermediate fragments stay deleted."""
        try:
            super().download(reference, destination)
            return
        except FileNotFoundError:
            record = self._released(reference.key)
        if ObjectRef(**record["source"]) != reference:
            raise ConflictError(f"Released artifact identity mismatch: {reference.key}")
        if record["native"] is None:
            raise FileNotFoundError(f"Intermediate artifact removed after publication: {reference.key}")
        self.destination.download(ObjectRef(**record["native"]), destination)

    def release(self, artifact: dict[str, Any], published: list[ObjectRef], *,
                native: ObjectRef | None = None) -> None:
        """Save durable evidence before deleting one accepted local artifact.

        Final files require their own successful upload acknowledgement.
        Fragments require complete group delivery. Repeating cleanup is safe.
        """
        key = artifact["key"]
        if not key.startswith(("_units/", "_objects/", "_native/")) or not published:
            raise ValueError("Cleanup requires a unit artifact and published file references")
        assert self.root is not None
        lock = self.root / ".cleanup-locks" / fingerprint(key)
        lock.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock)):
            path = self._path(key)
            if not path.exists():
                self.stat(key)
                return
            # The receipt and upload response already identify the durable bytes.
            # Deleting a redundant local cache does not require reading it again.
            source = ObjectRef(key, artifact['etag'], artifact['size'], artifact.get('version_id'))
            for reference in published:
                if reference not in self._verified_publications:
                    if self.destination.stat(reference.key) != reference:
                        raise ConflictError(f"Published file changed before cleanup: {reference.key}")
                    self._verified_publications.add(reference)
            if native is not None and (native not in published or native.size != source.size):
                raise ValueError("Final artifact cleanup requires its published native reference")
            self.write_json(f"_released/{fingerprint(key)}.json", {
                "schema_version": 1, "source": asdict(source),
                "published": [asdict(reference) for reference in published],
                "native": asdict(native) if native else None,
            })
            path.unlink()

    def acknowledge_publication(self, reference: ObjectRef) -> None:
        """Reuse an upload response or verified delivery instead of another HEAD."""
        self._verified_publications.add(reference)

    def reference_native(self, key: str, native: ObjectRef, sha256: str) -> ObjectRef:
        """Reference an audited native payload without retaining a local copy."""
        source = ObjectRef(key, sha256, native.size)
        self.write_json(f'_released/{fingerprint(key)}.json', {
            'schema_version': 1, 'source': asdict(source),
            'published': [asdict(native)], 'native': asdict(native),
        })
        self.acknowledge_publication(native)
        self._path(key).unlink(missing_ok=True)
        return source
