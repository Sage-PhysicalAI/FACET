"""Exercise multi-pipeline admission, resource bounds, retries and cleanup."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import yaml

from dap.config import resolve_run
from dap.execution.runner import execute_tasks
from dap.execution.plan import output_store
from dap.registry import NODES


@dataclass(eq=False)
class Reference:
    """One fake Ray invocation, completed only when the driver calls get."""

    actor: Any
    task: dict[str, Any] | None = None


class Method:
    """Expose the same remote-call shape as a Ray Actor method."""

    def __init__(self, actor: Any) -> None:
        """Bind a remote method to its worker."""
        self.actor = actor

    def remote(self, task: dict[str, Any] | None = None) -> Reference:
        """Create a deferred task or close reference."""
        return Reference(self.actor, task)


class Actor:
    """Track a live worker reservation without importing a model backend."""

    def __init__(self, node: dict[str, Any], options: dict[str, Any]) -> None:
        """Record model ownership and Ray resource requirements."""
        self.node = node
        self.options = options
        self.execute = Method(self)
        self.close = Method(self)


class RemoteWorker:
    """Capture resource requests and enforce host capacity on construction."""

    def __init__(self, scheduler: Any, options: dict[str, Any] | None = None) -> None:
        """Retain the scheduler and optional resource configuration."""
        self.scheduler = scheduler
        self.settings = options or {}

    def options(self, **options: Any) -> "RemoteWorker":
        """Return a worker factory with explicit Ray options."""
        return RemoteWorker(self.scheduler, options)

    def remote(self, config: dict[str, Any], node: dict[str, Any]) -> Actor:
        """Reserve capacity and reject oversubscription immediately."""
        actor = Actor(node, self.settings)
        host = self.settings["scheduling_strategy"].node_id
        self.scheduler.live.add(actor)
        residents = [item for item in self.scheduler.live if item.options["scheduling_strategy"].node_id == host]
        capacity = next(item["Resources"] for item in self.scheduler.hosts if item["NodeID"] == host)
        assert sum(item.options["num_gpus"] for item in residents) <= capacity.get("GPU", 0)
        assert sum(item.options["num_cpus"] for item in residents) <= capacity["CPU"]
        assert len([item for item in self.scheduler.live if item.node["id"] == node["id"]]) <= node["max_workers"]
        assert len(self.scheduler.live) <= config["execution"]["max_in_flight"]
        self.scheduler.created.append(actor)
        return actor


class Scheduler:
    """Complete deterministic futures while retaining snapshots of real overlap."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, gpu_count: int = 2) -> None:
        """Replace Ray operations with bounded deterministic reservations."""
        import ray

        monkeypatch.setattr("dap.execution.runner.completed_native_units", lambda plan: set())
        monkeypatch.setattr("dap.outputs.delivery.committed_units", lambda plan: set())
        monkeypatch.setattr("dap.execution.progress.record_progress", lambda *args: {})
        self.ray = ray
        self.hosts = [{"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 8, "GPU": gpu_count}}]
        self.live: set[Actor] = set()
        self.created: list[Actor] = []
        self.overlap: list[set[str]] = []
        self.reservations: list[dict[str, int]] = []
        self.failures: dict[str, int] = {}
        self.completed: list[str] = []
        monkeypatch.setattr(ray, "nodes", lambda: self.hosts)
        monkeypatch.setattr(ray, "remote", lambda _: RemoteWorker(self))
        monkeypatch.setattr(ray, "get", self.get)
        monkeypatch.setattr(ray, "wait", self.wait)
        monkeypatch.setattr(ray, "kill", self.kill)

    def get(self, ref: Reference, **kwargs: Any) -> None:
        """Complete the invocation or inject its configured failure."""
        if ref.task is None:
            return
        unit = ref.task["unit_id"]
        if self.failures.get(unit, 0):
            self.failures[unit] -= 1
            raise self.ray.exceptions.RayError("injected task failure")
        self.completed.append(unit)

    def wait(self, refs: list[Reference], num_returns: int, **kwargs: Any) -> tuple[list[Reference], list[Reference]]:
        """Record concurrent reservations before returning completed work."""
        self.overlap.append({ref.actor.node["id"] for ref in refs})
        self.reservations.append({name: sum(actor.node["id"] == name for actor in self.live)
                                  for name in self.overlap[-1]})
        return refs[:num_returns], refs[num_returns:]

    def kill(self, actor: Actor, **kwargs: Any) -> None:
        """Release a worker's reserved resources."""
        self.live.remove(actor)


def task_plan(run_config: dict[str, Any], parallel: int = 2) -> dict[str, Any]:
    """Build two independent pools with multiple units and an explicit global cap."""
    run_config["nodes"] = [
        {"id": name, "type": name, "runtime": "cpu_fixture", "resources": {"num_cpus": 4, "num_gpus": 1}, "max_workers": 2}
        for name in ("optical_flow", "depth")
    ]
    run_config["execution"].update(node_order=["optical_flow", "depth"], max_parallel_nodes=parallel, max_in_flight=2)
    return {"config": run_config, "tasks": [
        {"node_id": node["id"], "node": node["type"], "unit_id": f"{node['id']}-{index}", "signature": "fixture"}
        for node in run_config["nodes"] for index in range(3)
    ]}


def test_independent_pipelines_overlap_with_global_bounds(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The first scheduling round runs different pipelines on two available GPUs."""
    scheduler = Scheduler(monkeypatch)
    result = execute_tasks(task_plan(run_config), object)
    assert result == (6, 0)
    assert scheduler.overlap[0] == {"optical_flow", "depth"}
    assert len(set(scheduler.completed)) == 6
    assert not scheduler.live


def test_parallelism_is_the_default(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting an optional parallelism limit must not serialize independent nodes."""
    scheduler = Scheduler(monkeypatch)
    plan = task_plan(run_config)
    del run_config["execution"]["max_parallel_nodes"]

    assert execute_tasks(plan, object) == (6, 0)
    assert scheduler.overlap[0] == {"optical_flow", "depth"}
    assert not scheduler.live


@pytest.fixture
def all_nodes_config(run_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Resolve every shipped node template with the example environment."""
    root = Path(__file__).resolve().parents[2]
    dataset = {"schema_version": 1, "name": "all_nodes", "format": "lerobot_v3",
               "source": {"root_uri": run_config["source"]["root_uri"], "scan_uri": run_config["source"]["scan_uri"]},
               "nodes": [{"id": name, "config": f"{root / 'configs/nodes' / (name + '.yaml')}"} for name in NODES]}
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "dataset": "dataset.yaml", "environment": str(root / "configs/environment.example.yaml"),
        "output": {"root_uri": run_config["output"]["root_uri"], "state_uri": run_config["output"].get("state_uri", str(tmp_path / "state"))}}))
    example = resolve_run(tmp_path / "run.yaml")
    run_config["nodes"] = example["nodes"]
    run_config["execution"] = example["execution"]
    run_config["environment"]["runtimes"] = example["environment"]["runtimes"]
    assert {node["type"] for node in run_config["nodes"]} == set(NODES)
    return run_config


@pytest.mark.parametrize("slots", [3, len(NODES)])
def test_all_registered_nodes_share_parallel_scheduler(
    all_nodes_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, slots: int,
) -> None:
    """All node types overlap when provisioned and finish under bounded capacity."""
    config = all_nodes_config
    scheduler = Scheduler(monkeypatch, slots)
    resources = scheduler.hosts[0]["Resources"]
    resources["CPU"] = sum(node["resources"]["num_cpus"] for node in config["nodes"])
    resources["GPU"] = sum(node["resources"]["num_gpus"] for node in config["nodes"])
    for runtime in config["environment"]["runtimes"].values():
        resources[runtime["worker_capability"]] = 1
    for node in config["nodes"]:
        node["max_workers"] = 1
    config["execution"]["max_in_flight"] = slots
    plan = {"config": config, "tasks": [
        {"node_id": node["id"], "node": node["type"], "unit_id": f"{node['id']}-{index}", "signature": "fixture",
         "kind": NODES[node["type"]].work_kind}
        for node in config["nodes"] for index in range(2)
    ]}

    assert execute_tasks(plan, object) == (2 * len(NODES), 0)

    assert config["execution"]["max_parallel_nodes"] == len(NODES)
    assert len(scheduler.overlap[0]) == slots
    assert set().union(*scheduler.overlap) == {node["id"] for node in config["nodes"]}
    assert len(scheduler.created) == len(NODES)
    assert len(set(scheduler.completed)) == 2 * len(NODES)
    assert not scheduler.live
    if slots == len(NODES):
        assert scheduler.overlap[0] == set(NODES)
        keyframe = next(actor for actor in scheduler.created if actor.node["type"] == "keyframe")
        assert keyframe.options["num_gpus"] == keyframe.node["resources"]["num_gpus"]


@pytest.mark.parametrize("node_type", list(NODES))
def test_every_node_supports_multiple_resident_workers(
    all_nodes_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, node_type: str,
) -> None:
    """Every model can run independent work on two workers, including CPU-only APIs."""
    config = all_nodes_config
    node = next(node for node in config["nodes"] if node["type"] == node_type)
    node["max_workers"] = 2
    config["nodes"] = [node]
    config["execution"].update(node_order=[node["id"]], max_in_flight=2)
    scheduler = Scheduler(monkeypatch, gpu_count=2 * node["resources"]["num_gpus"])
    resources = scheduler.hosts[0]["Resources"]
    resources["CPU"] = 2 * node["resources"]["num_cpus"]
    runtime = config["environment"]["runtimes"][node["runtime"]]
    resources[runtime["worker_capability"]] = 1
    plan = {"config": config, "tasks": [
        {"node_id": node["id"], "node": node["type"], "unit_id": f"{node_type}-{index}", "signature": "fixture",
         "kind": NODES[node_type].work_kind}
        for index in range(4)
    ]}

    assert execute_tasks(plan, object) == (4, 0)

    assert scheduler.reservations[0] == {node["id"]: 2}
    assert len(scheduler.created) == 2
    assert not scheduler.live


@pytest.mark.parametrize("is_split_hosts", [False, True])
def test_eight_gpus_support_one_edge_and_seven_normal_workers(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, is_split_hosts: bool,
) -> None:
    """Worker limits allocate 1+7 GPUs concurrently on one or multiple hosts."""
    scheduler = Scheduler(monkeypatch, 8)
    if is_split_hosts:
        scheduler.hosts = [
            {"NodeID": name * 56, "Alive": True, "Resources": {"CPU": 16, "GPU": 4}}
            for name in ("a", "b")
        ]
    else:
        scheduler.hosts[0]["Resources"]["CPU"] = 32
    run_config["nodes"] = [
        {"id": name, "type": name, "runtime": "cpu_fixture",
         "resources": {"num_cpus": 4, "num_gpus": 1}, "max_workers": workers}
        for name, workers in (("edge", 1), ("normal", 7))
    ]
    run_config["execution"].update(node_order=["edge", "normal"], max_parallel_nodes=2, max_in_flight=8)
    plan = {"config": run_config, "tasks": [
        {"node_id": node["id"], "node": node["type"], "unit_id": f"{node['id']}-{index}", "signature": "fixture"}
        for node in run_config["nodes"] for index in range(16)
    ]}

    assert execute_tasks(plan, object) == (32, 0)

    assert scheduler.reservations[0] == {"edge": 1, "normal": 7}
    assert len(scheduler.created) == 8  # Reuse model instances across video tasks.
    assert len(set(scheduler.completed)) == 32
    assert not scheduler.live


@pytest.mark.parametrize("parallel,gpus,in_flight", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_scheduler_honors_serial_and_resource_limits(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                   parallel: int, gpus: int, in_flight: int) -> None:
    """Explicit serial mode, one GPU or a global limit of one prevents overlap."""
    scheduler = Scheduler(monkeypatch, gpus)
    plan = task_plan(run_config, parallel)
    run_config["execution"]["max_in_flight"] = in_flight
    assert execute_tasks(plan, object) == (6, 0)
    assert all(len(active) == 1 for active in scheduler.overlap)
    assert not scheduler.live


@pytest.mark.parametrize("failures", [1, 2])
def test_failure_retries_and_releases_all_pools(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    """A failed model is replaced; exhausted retries clean up every other pool."""
    scheduler = Scheduler(monkeypatch)
    scheduler.failures["optical_flow-0"] = failures
    plan = task_plan(run_config)
    if failures == 1:
        assert execute_tasks(plan, object) == (6, 0)
        assert scheduler.completed.count("optical_flow-0") == 1
    else:
        with pytest.raises(RuntimeError, match="failed after 2 attempts"):
            execute_tasks(plan, object)
    assert not scheduler.live


def test_exhausted_task_records_failure_and_continues_other_work(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An opt-in batch finishes other tasks without accepting failed work."""
    scheduler = Scheduler(monkeypatch)
    scheduler.failures["optical_flow-0"] = 2
    plan = task_plan(run_config)
    plan["plan_id"] = "continue-fixture"
    run_config["execution"]["continue_on_error"] = True

    assert execute_tasks(plan, object) == (5, 0)

    assert "optical_flow-0" not in scheduler.completed
    assert len(set(scheduler.completed)) == 5
    failure = output_store(run_config).read_json("_failures/continue-fixture/optical_flow-0.json")
    assert failure["status"] == "failed"
    assert failure["attempts"] == 2
    assert "injected task failure" in failure["error"]
    assert not scheduler.live


def test_runtime_capabilities_constrain_host_placement(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Pools reserve resources on the host carrying their provisioned runtime."""
    scheduler = Scheduler(monkeypatch)
    scheduler.hosts = [
        {"NodeID": "b" * 56, "Alive": True, "Resources": {"CPU": 8, "GPU": 8}},
        {"NodeID": "c" * 56, "Alive": True, "Resources": {"CPU": 8, "GPU": 2, "runtime_fixture": 1}},
    ]
    run_config["environment"]["runtimes"]["cpu_fixture"]["worker_capability"] = "runtime_fixture"
    assert execute_tasks(task_plan(run_config), object) == (6, 0)
    assert all(actor.options["scheduling_strategy"].node_id == "c" * 56 for actor in scheduler.created)


def test_missing_runtime_capacity_fails_before_launch(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """An impossible node configuration must not leave other models running."""
    scheduler = Scheduler(monkeypatch, 0)
    with pytest.raises(RuntimeError, match="No cluster capacity"):
        execute_tasks(task_plan(run_config), object)
    assert not scheduler.created


def test_each_completed_task_triggers_publication_before_pool_finishes(
    run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publication is scheduled per accepted task, while other work remains."""
    from types import SimpleNamespace

    scheduler = Scheduler(monkeypatch)
    notifications: list[tuple[str, int]] = []
    publisher = SimpleNamespace(
        schedule=lambda task: notifications.append((task["unit_id"], len(scheduler.completed))),
        poll=lambda: None,
    )
    assert execute_tasks(task_plan(run_config), object, publisher) == (6, 0)
    assert [count for _, count in notifications] == list(range(1, 7))
    assert [unit for unit, _ in notifications] == scheduler.completed


def test_no_progress_deadline_releases_worker(run_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A live but stalled task expires before its much longer total timeout."""
    scheduler = Scheduler(monkeypatch)
    plan = task_plan(run_config)
    plan['config']['execution'].update(progress_timeout_seconds=5, task_timeout_seconds=86400, max_attempts=1)
    clock = [0.0]
    monkeypatch.setattr('dap.execution.runner.time.monotonic', lambda: clock[0])

    def stalled_wait(refs: list[Reference], **kwargs: Any) -> tuple[list[Reference], list[Reference]]:
        """Represent an actor that remains live without checkpoint progress."""
        clock[0] = 10.0
        return [], refs

    monkeypatch.setattr(scheduler.ray, 'wait', stalled_wait)
    with pytest.raises(RuntimeError, match='failed after 1 attempts'):
        execute_tasks(plan, object)
    assert not scheduler.live
