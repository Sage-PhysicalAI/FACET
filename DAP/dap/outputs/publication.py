"""Durable accepted units and compare-and-swap publication snapshots."""

from __future__ import annotations

from typing import Any, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from dap.contracts import ObjectRef, fingerprint, relative_key
from dap.storage.objects import ConflictError, ObjectStore, file_hash
from dap.outputs.paths import catalog_prefix, native_output_key
from dap.outputs.delivery import commit_delivery, delivered_file, delivery_key, local_identity


def accepted(store: ObjectStore, unit_id: str, signature: str, *,
             should_verify_artifacts: bool = True) -> dict[str, Any] | None:
    """Read a receipt, validating reusable bytes for unpublished work.

    Already published parent units need only their coverage metadata; their
    discarded fragments must not be audited again during incremental assembly.
    """
    try:
        receipt = store.read_json(f"_accepted/{relative_key(unit_id)}.json")
    except FileNotFoundError:
        return None
    if receipt.get("unit_id") != unit_id or receipt.get("signature") != signature or receipt.get("status") != "accepted":
        raise ValueError(f"Incompatible accepted receipt: {unit_id}")
    if not receipt.get("artifacts"):
        raise ValueError(f"Empty accepted receipt: {unit_id}")
    if not should_verify_artifacts:
        return receipt
    for artifact in receipt["artifacts"]:
        if store.root is not None and artifact.get('local_identity'):
            path = store._path(artifact['key'])
            if path.exists():
                info = path.stat()
                if info.st_size != artifact['size']:
                    raise ConflictError(f"Accepted artifact changed: {artifact['key']}")
                if local_identity(info) == artifact['local_identity']:
                    continue
                # Filesystem attributes are a fast path, not content identity.
                # Verify only changed files before rejecting reusable inference.
        try:
            current = store.stat(artifact["key"])
        except FileNotFoundError:
            return None
        if (current.etag, current.size, current.version_id) != (artifact["etag"], artifact["size"], artifact.get("version_id")):
            raise ConflictError(f"Accepted artifact changed: {artifact['key']}")
    return receipt


def accept(store: ObjectStore, receipt: dict[str, Any]) -> dict[str, Any]:
    """Accept one successful attempt; concurrent duplicate attempts share a winner."""
    key = f"_accepted/{receipt['unit_id']}.json"
    for _ in range(4):
        try:
            store.write_json(key, receipt, create=True)
            return receipt
        except ConflictError:
            previous = store.stat(key)
        winner = accepted(store, receipt["unit_id"], receipt["signature"])
        if winner is not None:
            return winner
        # Both native delivery and its released local cache may have vanished.
        # Replace only the unchanged, unusable receipt after recomputation.
        try:
            store.write_json(key, receipt, expected=previous.etag)
            return receipt
        except ConflictError:
            continue
    raise ConflictError('Concurrent acceptance exceeded retry limit')


class Publisher:
    """Publish one node/dataset snapshot without mutating prior artifacts."""

    def __init__(self, store: ObjectStore, node: str, dataset_key: str, signature: str, *,
                 destination: ObjectStore | None = None, prefix_mapping: dict[str, str] | None = None,
                 delivery_workers: int = 1) -> None:
        """Bind a publisher to one logical result namespace.

        Conditional delivery prevents overwriting unmanaged files; changed output
        semantics require a new root.
        """
        self.store = store
        self.destination = destination
        self.prefix_mapping = prefix_mapping or {}
        self.prefix = catalog_prefix(node, dataset_key, self.prefix_mapping)
        self.signature = signature
        self.delivery_key = delivery_key(node, dataset_key, self.prefix_mapping)
        self.delivery_workers = delivery_workers

    def current(self) -> tuple[dict[str, Any], str | None]:
        """Read a consistent baseline manifest and its pointer comparison token."""
        key = f"{self.prefix}/CURRENT"
        try:
            reference = self.store.stat(key)
        except FileNotFoundError:
            return {"files": {}, "units": [], "signature": self.signature, "revision": None}, None
        import json
        pointer = json.loads(self.store.read(key, reference))
        manifest = self.store.read_json(pointer["manifest"])
        if fingerprint(manifest) != pointer["sha256"]:
            raise ValueError("Published manifest checksum mismatch")
        if manifest["signature"] != self.signature:
            raise ValueError("Model/configuration differs from published results; select a new output version")
        return manifest, reference.etag

    def _publish_snapshot(self, unit_ids: list[str], assemble: Callable[[dict[str, Any]], dict[str, dict[str, Any]]], *, attempts: int = 4) -> dict[str, Any]:
        """Rebase CPU assembly after concurrent updates; never rerun GPU work."""
        for _ in range(attempts):
            try:
                parent, etag = self.current()
            except ConflictError:
                continue
            if set(unit_ids).issubset(parent["units"]):
                return parent
            changed = assemble(parent)
            revision = uuid4().hex
            manifest = {"schema_version": 1, "revision": revision, "parent": parent["revision"],
                        "signature": self.signature, "units": sorted(set(parent["units"]) | set(unit_ids)),
                        "files": {**parent["files"], **changed}}
            path = f"{self.prefix}/revisions/{revision}/manifest.json"
            self.store.write_json(path, manifest, create=True)
            pointer = {"manifest": path, "sha256": fingerprint(manifest), "revision": revision}
            try:
                self.store.write_json(f"{self.prefix}/CURRENT", pointer, expected=etag, create=etag is None)
                return manifest
            except ConflictError:
                continue
        raise ConflictError("Concurrent publication exceeded retry limit; accepted results remain reusable")

    def publish(self, unit_ids: list[str], assemble: Callable[[dict[str, Any]], dict[str, dict[str, Any]]], *, attempts: int = 4) -> dict[str, Any]:
        """Commit durable state and deliver native files before reporting success.

        Shared-filesystem locks release on process death; the flock file itself is
        never removed, so only a live publisher can hold it.
        """
        if self.destination is None:
            return self._publish_snapshot(unit_ids, assemble, attempts=attempts)
        from filelock import FileLock

        if self.store.root is None:
            raise ValueError('Publication requires shared local execution state')
        with FileLock(str(self.store._path(f'{self.prefix}/.delivery.lock'))):
            parent, _ = self.current()
            try:
                delivered = self.store.read_json(f'{self.prefix}/DELIVERED')
            except FileNotFoundError:
                delivered = {}
            previous_files = {}
            if delivered.get('revision') == parent['revision']:
                previous_files = parent['files']
            elif delivered.get('revision'):
                baseline = self.store.read_json(
                    f"{self.prefix}/revisions/{delivered['revision']}/manifest.json")
                previous_files = baseline['files']
            manifest = self._publish_snapshot(unit_ids, assemble, attempts=attempts)
            self._deliver(manifest, previous_files, unit_ids)
            return manifest

    def _deliver(self, manifest: dict[str, Any], previous_files: dict[str, Any],
                 unit_ids: list[str]) -> None:
        """Deliver independent files concurrently before serial metadata and markers."""
        assert self.destination is not None
        files = sorted(manifest["files"].items(), key=lambda item: ("/meta/" in item[0], item[0]))
        payloads = [(logical, artifact) for logical, artifact in files
                    if artifact.get("metadata", {}).get("kind") != "metadata" and "/meta/" not in logical]
        metadata = [(logical, artifact) for logical, artifact in files
                    if artifact.get("metadata", {}).get("kind") == "metadata" or "/meta/" in logical]
        if self.delivery_workers == 1:
            for logical, artifact in files:
                self._deliver_file(logical, artifact, manifest["revision"],
                                   should_verify=previous_files.get(logical) != artifact)
        else:
            # Initialize lazy SDK clients before sharing stores between threads.
            for store in (self.store, self.destination):
                if store.root is None:
                    store._s3()
            with ThreadPoolExecutor(max_workers=self.delivery_workers) as pool:
                futures = [pool.submit(self._deliver_file, logical, artifact, manifest["revision"],
                                       should_verify=previous_files.get(logical) != artifact)
                           for logical, artifact in payloads]
                try:
                    for future in futures:
                        future.result()
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            for logical, artifact in metadata:
                self._deliver_file(logical, artifact, manifest["revision"])
        delivered = {}
        for logical, artifact in files:
            journal = self.store.read_json(f"{self.prefix}/delivered/{fingerprint(logical)}.json")
            delivered[logical] = {**delivered_file(ObjectRef(**journal['reference']), self.destination),
                                  'sha256': artifact['sha256'], 'metadata': artifact.get('metadata', {})}
        commit_delivery(self.destination, self.delivery_key, self.signature, manifest['units'],
                        delivered, manifest['revision'])
        self.store.write_json(f"{self.prefix}/DELIVERED", {"revision": manifest["revision"]})
        self.cleanup(manifest, unit_ids)

    def cleanup(self, manifest: dict[str, Any], unit_ids: list[str] | None = None) -> None:
        """Release local payloads after complete native delivery, without an audit."""
        from dap.outputs.cache import release_published_units
        from dap.storage.local_artifacts import LocalArtifactStore

        if isinstance(self.store, LocalArtifactStore):
            release_published_units(self.store, self.prefix, manifest, unit_ids)

    def _release_delivered(self, logical: str, artifact: dict[str, Any], reference: ObjectRef) -> None:
        """Drop the local copy of a delivered payload; remote state holds nothing to release."""
        from dap.outputs.cache import release_delivered_file
        from dap.storage.local_artifacts import LocalArtifactStore

        if isinstance(self.store, LocalArtifactStore):
            release_delivered_file(self.store, logical, artifact, reference)

    def _deliver_file(self, logical: str, artifact: dict[str, Any], revision: str, *,
                      should_verify: bool = True) -> None:
        """Recover or conditionally deliver one file using isolated temporary bytes."""
        assert self.destination is not None
        with TemporaryDirectory(prefix="dap-delivery-") as directory:
            key = native_output_key(logical, self.prefix_mapping)
            journal = f"{self.prefix}/delivered/{fingerprint(logical)}.json"
            try:
                prior = self.store.read_json(journal)
            except FileNotFoundError:
                prior = None
            if prior and not should_verify and prior['sha256'] == artifact['sha256']:
                self._release_delivered(logical, artifact, ObjectRef(**prior['reference']))
                return
            try:
                current = self.destination.stat(key)
            except FileNotFoundError:
                current = None
            if prior and current and prior["sha256"] == artifact["sha256"] and current == ObjectRef(**prior["reference"]):
                self._release_delivered(logical, artifact, current)
                return
            local = Path(directory) / "artifact"
            reference = ObjectRef(**{name: artifact.get(name) for name in ("key", "etag", "size", "version_id")})
            cached = self.store._path(reference.key) if self.store.root is not None else None
            if cached is not None and cached.exists() and artifact.get('local_identity'):
                info = cached.stat()
                if local_identity(info) != artifact['local_identity']:
                    raise ConflictError(f'Accepted artifact changed: {reference.key}')
                local = cached
            else:
                self.store.download(reference, local)
                if file_hash(local) != artifact["sha256"]:
                    raise ValueError(f"Artifact checksum mismatch: {key}")
            if current and (prior is None or current != ObjectRef(**prior["reference"])):
                # Recover a completed upload whose delivery receipt was lost.
                probe = Path(directory) / "existing"
                self.destination.download(current, probe)
                if file_hash(probe) != artifact["sha256"]:
                    raise ConflictError(f"Unmanaged or modified native output: {key}")
                published = current
            else:
                published = self.destination.publish_file(key, local, expected=current.etag if current else None,
                                                          sha256=artifact['sha256'])
            self.store.write_json(journal, {"sha256": artifact["sha256"], "reference": asdict(published),
                                            "revision": revision})
            self._release_delivered(logical, artifact, published)
