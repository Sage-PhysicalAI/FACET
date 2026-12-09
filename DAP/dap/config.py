"""Load and merge dataset, node, run and deployment YAML files."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from dap.runtime.environment import GPU_MASKS, PYTHON_HOME_KEYS

class ConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys rather than silently discarding user configuration."""


def _mapping(loader: ConfigLoader, node: yaml.MappingNode) -> dict[str, Any]:
    """Construct a string-keyed mapping without YAML duplicate-key ambiguity."""
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


ConfigLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a versioned YAML mapping with no executable constructors."""
    with path.open(encoding="utf-8") as stream:
        result = yaml.load(stream, Loader=ConfigLoader)
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise ValueError(f"Expected mapping with schema_version: 1 in {path}")
    return result


def fields(value: object, allowed: set[str], required: set[str], context: str) -> dict[str, Any]:
    """Validate keys at an external configuration boundary."""
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a mapping")
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown or missing:
        raise ValueError(f"{context}: unknown={sorted(unknown)}, missing={sorted(missing)}")
    return value


def merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either configuration source."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def positive(value: object, name: str, *, zero: bool = False) -> int:
    """Require a strict integer resource/count, excluding YAML booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be an integer >= {0 if zero else 1}")
    return value


def resolve_run(path: str | Path) -> dict[str, Any]:
    """Resolve a run to one serializable, validated configuration snapshot.

    Example:
        config = resolve_run("configs/run.example.yaml")
    """
    from dap.registry import definition

    path = Path(path).expanduser().resolve()
    run = load_yaml(path)
    fields(run, {"schema_version", "dataset", "environment", "output", "execution", "selection", "node_overrides"},
           {"dataset", "environment", "output"}, "run")
    dataset_path = (path.parent / run["dataset"]).resolve()
    dataset = load_yaml(dataset_path)
    fields(dataset, {"schema_version", "name", "format", "source", "selection", "nodes", "node_overrides", "dataset_key",
                     "episode_tables"}, {"name", "format", "source", "nodes"}, "dataset")
    tables = dataset.get("episode_tables", [])
    if not isinstance(tables, list) or any(
            not isinstance(directory, str) or not directory.strip() or directory.strip("/") != directory
            or directory.startswith("/") for directory in tables):
        raise ValueError("episode_tables must list dataset-relative directories of per-episode Parquet shards")
    if dataset["format"] != "lerobot_v3":
        raise ValueError("Only lerobot_v3 is supported")
    source = fields(dataset["source"], {"root_uri", "scan_uri", "storage", "row_mapping", "time_policy"}, {"root_uri"}, "source")
    # Dataset-level source adapters: exact row-to-frame projection and tolerant label-time matching.
    from dap.media.row_mapping import validate_row_mapping
    from dap.media.time_policy import validate_time_policy

    if "row_mapping" in source:
        source["row_mapping"] = validate_row_mapping(source["row_mapping"])
    if "time_policy" in source:
        source["time_policy"] = validate_time_policy(source["time_policy"])
    environment_path = (path.parent / run["environment"]).resolve()
    environment = load_yaml(environment_path)
    fields(environment, {"schema_version", "ray", "scratch", "storage_profiles", "runtimes"}, {"runtimes"}, "environment")
    profiles = environment.get("storage_profiles", {})
    if not isinstance(profiles, dict) or not isinstance(environment["runtimes"], dict):
        raise ValueError("storage_profiles and runtimes must be mappings")
    for name, profile in profiles.items():
        fields(profile, {"endpoint_url", "credential_profile", "region", "anonymous", "addressing_style"}, set(), f"storage {name}")
        if "anonymous" in profile and type(profile["anonymous"]) is not bool:
            raise ValueError("storage anonymous must be a YAML boolean")
    runtimes = environment["runtimes"]
    for name, runtime in runtimes.items():
        fields(runtime, {"python", "working_dir", "env", "identity", "worker_capability"}, {"python", "working_dir", "identity"}, f"runtime {name}")
        if not all(isinstance(runtime[key], str) and runtime[key] for key in ("python", "working_dir", "identity")):
            raise ValueError(f"runtime {name} requires nonempty interpreter, directory and locked identity")
        for key in ("python", "working_dir"):
            # Resolving a venv's interpreter symlink loses its site-packages.
            runtime[key] = os.path.abspath(environment_path.parent / Path(runtime[key]).expanduser())
        for key, value in runtime.get("env", {}).items():
            if key in PYTHON_HOME_KEYS:
                raise ValueError(f"runtime cannot override Python home or user-site isolation: {key}")
            if key in GPU_MASKS:
                raise ValueError(f"runtime cannot override scheduler device mask: {key}")
            if not isinstance(value, str):
                raise ValueError(f"runtime environment value must be a string: {key}")
            secret = key.upper()
            if secret in {"TOKEN", "PASSWORD", "SECRET", "API_KEY", "ACCESS_KEY", "PRIVATE_KEY"} or secret.endswith(
                ("_TOKEN", "_SECRET", "_SECRET_KEY", "_PASSWORD", "_API_KEY", "_ACCESS_KEY", "_ACCESS_KEY_ID", "_PRIVATE_KEY", "_CREDENTIALS")
            ):
                raise ValueError(f"Inject credentials into worker host environments, not persisted YAML: {key}")
    output = fields(run["output"], {"root_uri", "state_uri", "storage", "prefix_mapping", "delivery_workers", "publication_workers"}, {"root_uri"}, "output")
    if 'publication_workers' in output:
        output['publication_workers'] = positive(output['publication_workers'], 'output.publication_workers')
        if output['publication_workers'] > 8:
            raise ValueError('output.publication_workers must be at most 8')
    if "delivery_workers" in output:
        output["delivery_workers"] = positive(output["delivery_workers"], "output.delivery_workers")
        if output["delivery_workers"] > 16:
            raise ValueError("output.delivery_workers must be at most 16")
    from dap.outputs.paths import validate_prefix_mapping

    validate_prefix_mapping(output.get("prefix_mapping", {}))
    for section, base in [(source, dataset_path.parent), (output, path.parent)]:
        for key in ("root_uri", "scan_uri", "state_uri"):
            if key in section and (not isinstance(section[key], str) or not section[key].strip()):
                raise ValueError(f"{key} must be a nonempty URI/path")
            if key in section and "://" not in section[key]:
                section[key] = str((base / section[key]).expanduser().resolve())
        if section.get("storage") and section["storage"] not in profiles:
            raise ValueError(f"Unknown storage profile: {section['storage']}")
    from dap.contracts import fingerprint

    scratch_directory = (environment_path.parent / Path(environment.get("scratch", {}).get("directory", "/tmp/dap")).expanduser()).resolve()
    state_default = str(scratch_directory / "state" / fingerprint(output["root_uri"]))
    output["state_uri"] = output.get("state_uri", state_default)
    if "://" in output["state_uri"] and not output["state_uri"].startswith("file://"):
        raise ValueError("Execution state must use a local/shared filesystem, never S3")
    from dap.storage.objects import ObjectStore

    roots = [ObjectStore(uri).uri.rstrip("/") for uri in
             [output["root_uri"], source["root_uri"], output["state_uri"]]]
    for index, left in enumerate(roots):
        for right in roots[index + 1:]:
            if left == right or left.startswith(right + "/") or right.startswith(left + "/"):
                raise ValueError("Source, result and execution-state roots must be separate")
    source["scan_uri"] = source.get("scan_uri", source["root_uri"])
    selection = merge(dataset.get("selection", {}), run.get("selection", {}))
    fields(selection, {"cameras", "episodes", "shard_policy"}, set(), "selection")
    cameras = selection.get("cameras", "all")
    if cameras != "all" and (not isinstance(cameras, list) or not cameras or not all(isinstance(x, str) for x in cameras)):
        raise ValueError("selection.cameras must be all or a nonempty string list")
    episode_selection = selection.get("episodes", [])
    if not isinstance(episode_selection, list):
        raise ValueError("selection.episodes must be an integer list")
    for episode in episode_selection:
        positive(episode, "episode", zero=True)
    if len(episode_selection) != len(set(episode_selection)) or (isinstance(cameras, list) and len(cameras) != len(set(cameras))):
        raise ValueError("Episode and camera selections cannot contain duplicates")
    if selection.get("shard_policy", "strict") not in {"strict", "expand_to_full_video"}:
        raise ValueError("Unknown shard_policy")
    overrides = merge(dataset.get("node_overrides", {}), run.get("node_overrides", {}))
    nodes = []
    ids = set()
    for entry in dataset["nodes"]:
        fields(entry, {"id", "config"}, {"id", "config"}, "node reference")
        node_id = entry["id"]
        if not isinstance(node_id, str) or not node_id.isidentifier() or node_id in ids:
            raise ValueError(f"Invalid or duplicate node id: {node_id}")
        ids.add(node_id)
        node = merge(load_yaml((dataset_path.parent / entry["config"]).resolve()), overrides.get(node_id, {}))
        fields(node, {"schema_version", "type", "runtime", "resources", "params", "max_workers", "max_in_flight_per_worker", "video_task_granularity"}, {"type", "runtime"}, f"node {node_id}")
        definition(node["type"]).validate(node.get("params", {}))
        if node["runtime"] not in runtimes:
            raise ValueError(f"Unknown runtime: {node['runtime']}")
        resources = fields(node.get("resources", {}), {"num_cpus", "num_gpus"}, set(), "resources")
        cpu = positive(resources.get("num_cpus", 1), "num_cpus")
        gpu = positive(resources.get("num_gpus", 1), "num_gpus", zero=True)
        concurrency = positive(node.get("max_in_flight_per_worker", 1), "max_in_flight_per_worker")
        is_video = definition(node['type']).work_kind == 'video_file'
        granularity = node.get('video_task_granularity', 'file')
        if 'video_task_granularity' in node and (not is_video or granularity not in ('episode', 'file')):
            raise ValueError('video_task_granularity requires a video node and episode or file')
        if is_video and granularity == 'file' and concurrency > 1:
            raise ValueError('File tasks cannot enable max_in_flight_per_worker > 1; select episode tasks')
        minimum, maximum = definition(node["type"]).gpus_per_worker
        if gpu < minimum:
            raise ValueError(f"{node['type']} requires num_gpus >= {minimum} per worker")
        if maximum is not None and gpu > maximum:
            raise ValueError(f"{node['type']} supports at most {maximum} GPUs per worker")
        node.update(id=node_id, resources={"num_cpus": cpu, "num_gpus": gpu}, params=node.get("params", {}),
                    max_workers=positive(node.get("max_workers", 1), "max_workers"),
                    max_in_flight_per_worker=concurrency)
        nodes.append(node)
    if set(overrides) - ids or not nodes:
        raise ValueError("Node overrides must reference declared nodes; at least one node is required")
    # Two instances publishing the same namespace must not race with different parameters.
    if len({node["type"] for node in nodes}) != len(nodes):
        raise ValueError("One node instance per output namespace is required")
    execution = fields(run.get("execution", {}), {"node_order", "max_parallel_nodes", "max_in_flight", "max_attempts", "task_timeout_seconds", "progress_timeout_seconds", "continue_on_error"}, set(), "execution")
    if type(execution.get("continue_on_error", False)) is not bool:
        raise ValueError("execution.continue_on_error must be bool")
    order = execution.get("node_order", [node["id"] for node in nodes])
    if len(order) != len(ids) or set(order) != ids:
        raise ValueError("node_order must contain each node exactly once")
    execution = {"node_order": order, "max_in_flight": positive(execution.get("max_in_flight", 16), "max_in_flight"),
                 "max_parallel_nodes": positive(execution.get("max_parallel_nodes", len(nodes)), "max_parallel_nodes"),
                 "max_attempts": positive(execution.get("max_attempts", 2), "max_attempts"),
                 "task_timeout_seconds": positive(execution.get("task_timeout_seconds", 172800), "task_timeout_seconds"),
                 "progress_timeout_seconds": positive(execution.get("progress_timeout_seconds", 172800), "progress_timeout_seconds"),
                 "continue_on_error": execution.get("continue_on_error", False)}
    ray = fields(environment.get("ray", {}), {"address"}, set(), "ray")
    scratch = fields(environment.get("scratch", {}), {"directory", "max_task_bytes", "cache_bytes"}, set(), "scratch")
    scratch = {"directory": scratch.get("directory", "/tmp/dap"),
               "max_task_bytes": positive(scratch.get("max_task_bytes", 100 * 1024**3), "max_task_bytes"),
               "cache_bytes": positive(scratch.get("cache_bytes", 0), "cache_bytes", zero=True)}
    scratch["directory"] = str((environment_path.parent / Path(scratch["directory"]).expanduser()).resolve())
    return {"schema_version": 1, "dataset": dataset, "selection": selection, "source": source, "output": output,
            "nodes": nodes, "execution": execution, "environment": {"ray": ray, "scratch": scratch,
                                                                       "storage_profiles": profiles, "runtimes": runtimes}}
