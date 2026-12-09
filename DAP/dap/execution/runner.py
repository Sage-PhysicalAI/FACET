"""Bounded Ray Actor pools with durable task recovery and CPU-only assembly."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from loguru import logger

from dap.execution.plan import output_store
from dap.execution.progress import completed_native_units
from dap.execution.worker import Worker
from dap.execution.publication import IncrementalPublisher
from dap.outputs.publication import accepted
from dap.outputs.publication import Publisher
from dap.provenance import code_revision
from dap.storage.objects import ConflictError, ObjectStore


_RESULT_BATCH_SIZE = 128
_TIMEOUT_CHECK_BATCH_SIZE = 64
_TIMEOUT_CHECK_INTERVAL_SECONDS = 1.0


def _record_plan(destination: ObjectStore, plan: dict[str, Any]) -> None:
    """Record immutable execution identity without copying the frozen plan.

    The original CLI plan file is retained by the caller for replay. Accepted
    units and publication manifests provide the durable execution state.
    """
    summary = {"schema_version": 1, "plan_id": plan["plan_id"],
               "plan_schema_version": plan["schema_version"],
               "code_revision": plan["code_revision"],
               "task_count": len(plan["tasks"]), "catalog_count": len(plan["catalogs"])}
    key = f"_plans/{plan['plan_id']}.summary.json"
    try:
        destination.write_json(key, summary, create=True)
    except ConflictError:
        if destination.read_json(key) != summary:
            raise ValueError("Plan identity conflicts with its persisted summary")


def check_state_visibility(config: dict[str, Any], key: str, plan_id: str) -> None:
    """Reject hosts without the shared filesystem before scheduling model work."""
    store = output_store(config)
    try:
        recorded = store.read_json(key)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Execution state is not shared on this Ray host: {store.uri}; configure output.state_uri on a shared filesystem") from exc
    if recorded.get("plan_id") != plan_id:
        raise ValueError("Ray hosts observe different execution-state contents")


@dataclass
class NodePool:
    """Pending units and live Actor count for one independently scheduled node."""

    node: dict[str, Any]
    queue: deque[tuple[dict[str, Any], int]]
    active: int = 0


def execute_tasks(plan: dict[str, Any], worker_type: type[Worker],
                  publication: IncrementalPublisher | None = None,
                  native_completed: set[str] | None = None) -> tuple[int, int]:
    """Share bounded Actor capacity across all configured annotation node types.

    Admission depends on runtime capabilities and CPU/GPU requirements, never
    on the algorithm name or work kind. CPU-only nodes share the same global
    task budget and can overlap GPU nodes without reserving a GPU.
    """
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    config = plan["config"]
    execution = config["execution"]
    destination = output_store(config)
    nodes = {node["id"]: node for node in config["nodes"]}
    if native_completed is None:
        native_completed = completed_native_units(plan)
    accepted_ids = set()
    if len(native_completed) < len(plan["tasks"]):
        accepted_ids = {key.removeprefix("_accepted/").removesuffix(".json")
                        for key in destination.list("_accepted") if key.endswith(".json")}
    logger.info("Recovery selected_tasks={} accepted_receipts={}", len(plan["tasks"]), len(accepted_ids))
    pools = []
    reused = 0
    computed_ids = set(native_completed)
    for node_id in execution["node_order"]:
        node = nodes[node_id]
        queue = deque()
        recovery_worker: Worker | None = None
        for task in plan["tasks"]:
            if task["node_id"] != node_id:
                continue
            if task["unit_id"] in native_completed:
                reused += 1
                continue
            receipt = (accepted(destination, task["unit_id"], task["signature"])
                       if task["unit_id"] in accepted_ids else None)
            if receipt is None:
                queue.append((task, 1))
            else:
                if recovery_worker is None:
                    recovery_worker = Worker(config, node)
                recovery_worker._index(receipt)
                computed_ids.add(task['unit_id'])
                reused += 1
                if publication is not None:
                    publication.schedule(task)
        pools.append(NodePool(node, queue))
    hosts = {host["NodeID"]: dict(host.get("Resources", {})) for host in ray.nodes() if host["Alive"]}
    remaining = {host: dict(resources) for host, resources in hosts.items()}
    remote_worker = ray.remote(worker_type)
    pending: dict[Any, tuple[Any, dict[str, Any], int, float]] = {}
    actors: dict[Any, tuple[NodePool, str]] = {}
    completed = 0
    cursor = 0
    last_progress = 0.0
    next_timeout_check = 0.0
    timeout_refs: deque[Any] = deque()

    def matching_host(pool: NodePool, capacities: dict[str, dict[str, float]]) -> str | None:
        """Find a host with both the runtime capability and free resource budget."""
        runtime = config["environment"]["runtimes"][pool.node["runtime"]]
        capability = runtime.get("worker_capability")
        for host, resources in capacities.items():
            if capability and resources.get(capability, 0) < .001:
                continue
            requested = pool.node["resources"]
            if resources.get("CPU", 0) >= requested["num_cpus"] and resources.get("GPU", 0) >= requested["num_gpus"]:
                return host
        return None

    for pool in pools:
        if pool.queue and matching_host(pool, hosts) is None:
            raise RuntimeError(f"No cluster capacity matches node {pool.node['id']} and its runtime capability")

    def retire(actor: Any) -> None:
        """Release the process and its host budget before scheduling another model."""
        pool, host = actors.pop(actor)
        try:
            ray.get(actor.close.remote(), timeout=10)
        except (ray.exceptions.RayError, TimeoutError):
            logger.debug("Actor required forced cleanup")
        finally:
            ray.kill(actor, no_restart=True)
            pool.active -= 1
            for name, key in (("CPU", "num_cpus"), ("GPU", "num_gpus")):
                remaining[host][name] = remaining[host].get(name, 0) + pool.node["resources"][key]

    def dispatch(actor: Any, pool: NodePool) -> None:
        """Track each episode independently, including those sharing one model group."""
        task, attempt = pool.queue.popleft()
        pending[actor.execute.remote(task)] = (actor, task, attempt, time.monotonic())

    def fill_slots() -> None:
        """Allocate one Actor per eligible pipeline per round, within global limits."""
        nonlocal cursor
        # Keep existing model reservations busy before allocating more Actors.
        # A ready batch can empty several windows without retiring their models.
        for actor, (pool, _) in list(actors.items()):
            count = sum(item[0] == actor for item in pending.values())
            if not count and not pool.queue:
                retire(actor)
                continue
            while (pool.queue and count < pool.node.get('max_in_flight_per_worker', 1)
                   and len(pending) < execution['max_in_flight']):
                dispatch(actor, pool)
                count += 1
        while len(pending) < execution["max_in_flight"]:
            active_nodes = sum(pool.active > 0 for pool in pools)
            for offset in range(len(pools)):
                index = (cursor + offset) % len(pools)
                pool = pools[index]
                if not pool.queue:
                    continue
                if not pool.active and active_nodes >= execution.get("max_parallel_nodes", len(pools)):
                    continue
                # Start available model groups before filling their extra episode slots.
                host = matching_host(pool, remaining) if pool.active < pool.node["max_workers"] else None
                concurrency = pool.node.get("max_in_flight_per_worker", 1)
                if host is None:
                    eligible = [(sum(item[0] == actor for item in pending.values()), actor)
                                for actor, (owner, _) in actors.items() if owner is pool]
                    eligible = [(count, actor) for count, actor in eligible if count < concurrency]
                    if not eligible:
                        continue
                    _, actor = min(eligible, key=lambda item: item[0])
                else:
                    options = {**pool.node["resources"], "max_restarts": 0, "max_task_retries": 0,
                               "scheduling_strategy": NodeAffinitySchedulingStrategy(host, soft=False)}
                    if concurrency > 1:
                        # One spare thread lets close terminate a failed resident even
                        # when all episode threads are blocked waiting for that process.
                        options["max_concurrency"] = concurrency + 1
                    capability = config["environment"]["runtimes"][pool.node["runtime"]].get("worker_capability")
                    if capability:
                        options["resources"] = {capability: .001}
                    actor = remote_worker.options(**options).remote(config, pool.node)
                    actors[actor] = (pool, host)
                    pool.active += 1
                    for name, key in (("CPU", "num_cpus"), ("GPU", "num_gpus")):
                        remaining[host][name] = remaining[host].get(name, 0) - pool.node["resources"][key]
                dispatch(actor, pool)
                cursor = (index + 1) % len(pools)
                break
            else:
                return

    def consume_result(ref: Any, *, is_expired: bool = False) -> None:
        """Accept one result, skipping siblings removed by an earlier actor failure."""
        nonlocal completed
        if ref not in pending:
            return
        actor, task, attempt, _ = pending.pop(ref)
        pool, _ = actors[actor]
        try:
            if is_expired:
                raise TimeoutError(f"Ray work exceeded deadline: {task['unit_id']}")
            ray.get(ref)
            completed += 1
            computed_ids.add(task['unit_id'])
        except (ray.exceptions.RayError, TimeoutError) as exc:
            siblings = [(other, item) for other, item in pending.items() if item[0] == actor]
            for other, _ in siblings:
                pending.pop(other)
            from dap.runtime.failures import InterruptedModelRequest

            cause = getattr(exc, 'cause', exc)
            owner = cause.owner if isinstance(cause, InterruptedModelRequest) else None
            affected = [(task, attempt), *[(item[1], item[2]) for _, item in siblings]]
            failed_task, failed_attempt = next(
                ((member, number) for member, number in affected if owner and member['unit_id'] == owner),
                (task, attempt))
            retire(actor)
            for interrupted, interrupted_attempt in affected:
                if interrupted['unit_id'] == failed_task['unit_id']:
                    continue
                receipt = accepted(destination, interrupted["unit_id"], interrupted["signature"])
                if receipt is not None:
                    completed += 1
                    computed_ids.add(interrupted['unit_id'])
                    if publication is not None:
                        publication.schedule(interrupted)
                else:
                    # A peer failure is not this episode's failed attempt.
                    pool.queue.appendleft((interrupted, interrupted_attempt))
            task, attempt = failed_task, failed_attempt
            if attempt >= execution["max_attempts"]:
                if not execution.get("continue_on_error", False):
                    raise RuntimeError(f"Annotation failed after {attempt} attempts: {task['unit_id']}") from exc
                destination.write_json(f"_failures/{plan['plan_id']}/{task['unit_id']}.json", {
                    "status": "failed", "unit_id": task["unit_id"], "attempts": attempt,
                    "dataset_key": task.get("dataset_key"),
                    "episodes": [episode["episode_index"] for episode in task.get("episodes", [])],
                    "error": str(exc),
                })
                logger.error("Episode/task failed; continuing node={} dataset={} unit={} attempts={} error={}",
                             pool.node["id"], task.get("dataset_key"), task["unit_id"], attempt, exc)
            else:
                logger.warning("Retrying node={} unit={} attempt={}", pool.node["id"], task["unit_id"], attempt + 1)
                pool.queue.appendleft((task, attempt + 1))
        else:
            if publication is not None:
                publication.schedule(task)
            if not pool.queue and not any(item[0] == actor for item in pending.values()):
                retire(actor)

    def expired_tasks() -> list[Any]:
        """Check a bounded rotating set, reading heartbeats only after their deadline."""
        if not timeout_refs:
            timeout_refs.extend(pending)
        expired = []
        progress_timeout = execution.get('progress_timeout_seconds', 172800)
        for _ in range(min(_TIMEOUT_CHECK_BATCH_SIZE, len(timeout_refs))):
            ref = timeout_refs.popleft()
            if ref not in pending:
                continue
            _, task, _, started = pending[ref]
            elapsed = time.monotonic() - started
            if elapsed > execution['task_timeout_seconds'] + 60:
                expired.append(ref)
                continue
            if elapsed <= progress_timeout:
                continue
            idle = elapsed
            if destination.root is not None:
                try:
                    modified = destination._path(f"_activity/{task['unit_id']}.json").stat().st_mtime
                    idle = min(elapsed, time.time() - modified)
                except FileNotFoundError:
                    pass
            if idle > progress_timeout:
                expired.append(ref)
        return expired

    try:
        fill_slots()
        while pending:
            if publication is not None:
                publication.poll()
            refs = list(pending)
            ready, _ = ray.wait(refs, num_returns=min(_RESULT_BATCH_SIZE, len(refs)),
                                timeout=0, fetch_local=False)
            if not ready:
                ready, _ = ray.wait(refs, num_returns=1, timeout=1, fetch_local=False)
            for ref in ready:
                consume_result(ref)
            fill_slots()
            if pending and time.monotonic() >= next_timeout_check:
                expired = expired_tasks()
                if expired:
                    # A result may have completed while its heartbeat was inspected.
                    finished, _ = ray.wait(expired, num_returns=len(expired), timeout=0, fetch_local=False)
                    finished = set(finished)
                    for ref in expired:
                        consume_result(ref, is_expired=ref not in finished)
                    fill_slots()
                next_timeout_check = time.monotonic() + _TIMEOUT_CHECK_INTERVAL_SECONDS
            if time.monotonic() - last_progress >= 30:
                from dap.execution.progress import record_progress
                from dap.outputs.delivery import committed_units

                record_progress(plan, computed_ids, native_completed | committed_units(plan))
                last_progress = time.monotonic()
        if any(pool.queue for pool in pools):
            raise RuntimeError("Pending tasks cannot fit the cluster resource budget")
    finally:
        for actor in list(actors):
            retire(actor)
    return completed, reused


def run_plan(plan: dict[str, Any], *, worker_type: type[Worker] = Worker,
             publication_only: bool = False) -> dict[str, Any]:
    """Execute an immutable plan; repeat calls reuse accepted results.

    The optional worker class is an integration-test seam for CPU model substitutes.
    It does not alter production configuration or the annotation/output contract.
    """
    import ray

    config = plan["config"]
    if plan["code_revision"] != code_revision():
        raise ValueError("Executable code changed since planning; build a new plan")
    destination = output_store(config)
    _record_plan(destination, plan)
    native_completed = completed_native_units(plan)
    from dap.outputs.cache import release_completed_catalogs

    release_completed_catalogs(plan, native_completed)
    if len(native_completed) == len(plan['tasks']):
        return _run_result(plan, 0, len(plan['tasks']), [], native_completed)
    from dap.outputs.native_baseline import restore_native_baseline

    restore_native_baseline(plan, native_completed)
    for catalog in plan["catalogs"]:
        Publisher(destination, catalog["node"], catalog["dataset_key"], catalog["signature"], prefix_mapping=config["output"].get("prefix_mapping", {})).current()
    from dap.outputs.delivery import invalidate_missing_deliveries

    invalidate_missing_deliveries(plan, native_completed)
    cached = {key.removeprefix('_accepted/').removesuffix('.json')
              for key in destination.list('_accepted') if key.endswith('.json')}
    missing = [task for task in plan['tasks'] if task['unit_id'] not in native_completed]
    if all(task['unit_id'] in cached for task in missing):
        publication = IncrementalPublisher(config, plan['catalogs'], native_completed)
        indexers = {}
        try:
            for task in missing:
                receipt = accepted(destination, task['unit_id'], task['signature'])
                assert receipt is not None
                node = next(node for node in config['nodes'] if node['id'] == task['node_id'])
                if task['node_id'] not in indexers:
                    indexers[task['node_id']] = Worker(config, node)
                indexers[task['node_id']]._index(receipt)
                publication.schedule(task)
        finally:
            publications = publication.finish()
        completed, reused = 0, len(plan['tasks'])
        return _run_result(plan, completed, reused, publications, native_completed)
    if publication_only:
        raise ValueError('Inference cache is incomplete; run the missing tasks before publication')
    if worker_type is Worker:
        from dap.runtime.source_dependencies import check_node_sources

        pending_nodes = {task['node_id'] for task in missing if task['unit_id'] not in cached}
        for node in config['nodes']:
            if node['id'] in pending_nodes:
                check_node_sources(node, config['environment']['runtimes'][node['runtime']])
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(address=config["environment"]["ray"].get("address"), include_dashboard=False)
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    check = ray.remote(num_cpus=0)(check_state_visibility)
    # Probe a fresh small record, not a potentially multi-GB serialized plan.
    visibility_key = f"_checks/{uuid4().hex}.json"
    visibility = destination.write_json(visibility_key, {"plan_id": plan["plan_id"]}, create=True)
    try:
        ray.get([check.options(scheduling_strategy=NodeAffinitySchedulingStrategy(host["NodeID"], soft=False)).remote(config, visibility_key, plan["plan_id"])
                 for host in ray.nodes() if host["Alive"]], timeout=60)
    except (ray.exceptions.RayError, TimeoutError):
        if owns_ray:
            ray.shutdown()
        raise
    finally:
        destination.delete(visibility_key, expected=visibility.etag)
    publication = IncrementalPublisher(config, plan["catalogs"], native_completed)
    try:
        completed, reused = execute_tasks(plan, worker_type, publication, native_completed)
    finally:
        try:
            publications = publication.finish()
        finally:
            if owns_ray:
                ray.shutdown()
    return _run_result(plan, completed, reused, publications, native_completed)


def _run_result(plan: dict[str, Any], completed: int, reused: int,
                publications: list[dict[str, Any]], native_completed: set[str]) -> dict[str, Any]:
    """Finish from durable delivery acknowledgements, never a content audit."""
    from dap.outputs.delivery import committed_units

    config = plan['config']
    result = {"plan_id": plan["plan_id"], "computed": completed, "reused": reused, "publications": publications}
    from dap.execution.progress import plan_progress

    progress = plan_progress(plan, published=native_completed | committed_units(plan))
    output_store(config).write_json(f"_progress/{plan['plan_id']}.json", {
        **progress, 'updated_at': time.time(), 'progress_source': 'delivery-checkpoints',
    })
    failed = len(plan["tasks"]) - completed - reused
    result.update(failed=failed, status="partial" if failed or progress["pending_episodes"] else "complete",
                  total_episodes=progress["total_episodes"], completed_episodes=progress["completed_episodes"],
                  pending_episodes=progress["pending_episodes"])
    if config["execution"].get("continue_on_error", False):
        result["failure_report_prefix"] = f"_failures/{plan['plan_id']}"
    return result
