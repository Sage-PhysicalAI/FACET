"""Publish ready file groups with bounded parallelism across datasets."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from loguru import logger

from dap.outputs.assembly import assemble_catalog
from dap.registry import NodeDefinition, declared


class IncrementalPublisher:
    """Coalesce completion notifications without blocking GPU workers on uploads.

    Each catalog has at
    most one queued/running publication and one dirty flag, preventing concurrent
    publishers for the same namespace and an unbounded queue of file events.
    Existing artifact validation, conditional writes and delivery journals remain
    owned by the output publisher.
    """

    def __init__(self, config: dict[str, Any], catalogs: list[dict[str, Any]],
                 completed: set[str] | None = None) -> None:
        """Index publication dependencies and bound independent CPU assemblers."""
        self.config = config
        self.catalogs = {(item["node_id"], item["dataset_key"]): item for item in catalogs}
        self.executor = ThreadPoolExecutor(max_workers=config.get('output', {}).get('publication_workers', 4),
                                           thread_name_prefix="dap-publication")
        self.groups: dict[str, set[str]] = {}
        for catalog in catalogs:
            if (declared(catalog.get('node')) or NodeDefinition).publishes_partial_groups:
                continue  # The node publishes group members before the final group is ready.
            for members in catalog.get('publication_groups', []):
                remaining = set(members) - (completed or set())
                for unit in members:
                    self.groups[unit] = remaining
        self.seen: set[str] = set()
        self.pending: dict[tuple[str, str], Future[dict[str, Any]]] = {}
        self.dirty: set[tuple[str, str]] = set()
        self.results: dict[tuple[str, str], dict[str, Any]] = {}

    def schedule(self, task: dict[str, Any]) -> None:
        """Request delivery after acceptance or discovery of a reusable task."""
        unit = task.get('unit_id')
        if unit is not None:
            if unit in self.seen:
                return
            self.seen.add(unit)
            if unit in self.groups:
                self.groups[unit].discard(unit)
                if self.groups[unit]:
                    return
        key = (task["node_id"], task["dataset_key"])
        if key in self.pending:
            self.dirty.add(key)
        else:
            self.pending[key] = self.executor.submit(assemble_catalog, self.config, self.catalogs[key])

    def poll(self) -> None:
        """Observe upload failures promptly and resubmit catalogs changed in flight."""
        for key, future in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[key]
            result = future.result()
            self.results[key] = result
            logger.info("Incremental publication node={} dataset={} status={} published_units={}",
                        key[0], key[1], result["status"], result["published_units"])
            if key in self.dirty:
                self.dirty.remove(key)
                self.pending[key] = self.executor.submit(assemble_catalog, self.config, self.catalogs[key])

    def finish(self) -> list[dict[str, Any]]:
        """Drain accepted work even after inference fails, then release the thread.

        Publication failures propagate; local accepted artifacts and delivery
        journals remain available for a later retry without GPU recomputation.
        """
        try:
            while self.pending:
                wait(self.pending.values(), return_when=FIRST_COMPLETED)
                self.poll()
            return [self.results[key] for key in self.catalogs if key in self.results]
        finally:
            self.executor.shutdown(wait=True)
