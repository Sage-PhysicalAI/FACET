"""Build stable work identities independently of run selection and actor count."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from dap.contracts import ObjectRef, fingerprint
from dap.execution.video_tasks import VIDEO_WORK_CONTRACT, sidecar_path, video_episode_tasks, video_file_tasks
from dap.lerobot.discovery import discover
from dap.lerobot.reader import TASKS_METADATA, pin_tasks_metadata, read_dataset, validate_spans
from dap import provenance
from dap.provenance import code_revision
from dap.registry import VIDEO_NODES, NodeDefinition, definition, load
from dap.storage.objects import ObjectStore

Pin = Callable[[str], dict[str, Any]]


def source_store(config: dict[str, Any], uri: str | None = None) -> ObjectStore:
    """Open the configured source using its deployment credential profile."""
    source = config["source"]
    profile = config["environment"]["storage_profiles"].get(source.get("storage"), {})
    return ObjectStore(uri or source["root_uri"], {**profile, "immutable_videos": True})


def output_store(config: dict[str, Any]) -> ObjectStore:
    """Open the output store without serializing credentials in task plans."""
    from dap.storage.local_artifacts import LocalArtifactStore

    output = config["output"]
    directory = Path(config["environment"]["scratch"]["directory"]) / "state" / fingerprint(output["root_uri"])
    return LocalArtifactStore(output.get("state_uri", str(directory)), result_store(config))


def result_store(config: dict[str, Any]) -> ObjectStore:
    """Open the directly readable business output, separate from execution state."""
    output = config["output"]
    profile = config["environment"]["storage_profiles"].get(output.get("storage"), {})
    return ObjectStore(output["root_uri"], profile)


def _attach_episode_metadata(task: dict[str, Any], snapshots: dict[str, Any]) -> None:
    """Attach only the schemas required by an episode and its nested camera tasks."""
    if task['kind'] not in {'episode', 'episode_camera'}:
        return
    keys = {episode['metadata_file'] for episode in task['episodes']}
    if not keys <= snapshots.keys():
        raise ValueError('Regenerate the plan to capture typed episode metadata')
    task['episode_metadata'] = {key: snapshots[key] for key in sorted(keys)}
    for camera in task.get('camera_tasks', []):
        _attach_episode_metadata(camera, snapshots)


class _DatasetPins:
    """Pin each physical source object of one dataset once while planning."""

    def __init__(self, reader: ObjectStore, references: dict[str, dict[str, Any]]) -> None:
        self.reader = reader
        self.references = references

    def pin(self, key: str) -> dict[str, Any]:
        """Return the pinned reference of one object, recording it on first use."""
        if key not in self.references:
            self.references[key] = asdict(self.reader.stat(key))
        return self.references[key]

    def read(self, key: str) -> bytes:
        """Return the bytes of a pinned source object for plan-time checks."""
        return self.reader.read(key, ObjectRef(**self.pin(key)))


def _select_episodes(selection: dict[str, Any], layout: dict[str, Any], cameras: list[str],
                     dataset_key: str) -> list[dict[str, Any]]:
    """Keep the selected episodes, optionally expanding to every episode of their videos."""
    wanted = selection.get("episodes")
    episodes = [episode for episode in layout["episodes"] if wanted is None or episode["episode_index"] in wanted]
    if wanted is not None and set(wanted) - {episode["episode_index"] for episode in layout["episodes"]}:
        raise ValueError(f"Unknown episode selection in {dataset_key}")
    if wanted is not None and selection.get("shard_policy") == "expand_to_full_video":
        selected_videos = {span["path"] for episode in episodes for camera in cameras
                           for span in episode["videos"][camera]}
        episodes = [episode for episode in layout["episodes"] if any(
            span["path"] in selected_videos for camera in cameras for span in episode["videos"][camera])]
    return episodes


def _index_episode_tables(pins: _DatasetPins, directories: list[str]) -> tuple[list[str], dict[str, dict[int, str]]]:
    """Pin the declared per-episode tables and index the shard holding each episode.

    Returns:
        The pinned table keys and, for every declared directory, the shard of each episode.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    keys: list[str] = []
    shards: dict[str, dict[int, str]] = {directory: {} for directory in directories}
    for directory in directories:
        for key in sorted(pins.reader.list(directory)):
            if not key.endswith(".parquet"):
                continue
            keys.append(key)
            table = pq.ParquetFile(pa.BufferReader(pins.read(key))).read(columns=["episode_index"])
            for index in table["episode_index"].to_pylist():
                shards[directory].setdefault(index, key)
    return keys, shards


def _table_files(shards: dict[str, dict[int, str]], members: list[dict[str, Any]]) -> list[str]:
    """List the declared-table shards holding the given episodes."""
    return sorted({tables[episode["episode_index"]] for episode in members
                   for tables in shards.values() if episode["episode_index"] in tables})


def _check_aligned_rows(spec: NodeDefinition, adapters: dict[str, Any], episodes: list[dict[str, Any]],
                        cameras: list[str]) -> None:
    """Require rows that correspond to video frames unless the dataset declares a mapping."""
    if spec.work_kind == "video_file" or any(adapters.values()):
        return
    for episode in episodes:
        for camera in cameras:
            try:
                validate_spans(episode["videos"][camera], episode["length"])
            except ValueError as exc:
                raise ValueError(
                    f"{spec.name}: physical video length differs from the data rows; "
                    f"declare source.{spec.source_adapters[0]} for unaligned datasets") from exc


def _describe(pins: _DatasetPins, config: dict[str, Any], dataset: dict[str, Any], node: dict[str, Any],
              signature: str, layout: dict[str, Any], metadata_files: list[str]) -> dict[str, Any]:
    """Collect the pinned dataset view that publication needs for one node."""
    return {"dataset_key": dataset["key"], "dataset_uri": dataset["uri"], "node_id": node["id"],
            "node": definition(node["type"]).name, "signature": signature, "layout": layout,
            "row_mapping": config["source"].get("row_mapping"),
            "metadata_files": {key: pins.pin(key) for key in metadata_files}, "index_files": {}}


def _plan_node(config: dict[str, Any], dataset: dict[str, Any], layout: dict[str, Any], episodes: list[dict[str, Any]],
               cameras: list[str], node: dict[str, Any], signature: str, revision: str, pins: _DatasetPins,
               metadata_files: list[str], table_files: Callable[[list[dict[str, Any]]], list[str]],
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Plan the tasks and catalogs one node contributes to one dataset."""
    spec = definition(node["type"])
    params = {**spec.defaults, **node["params"]}
    adapters = {name: config["source"].get(name) for name in spec.source_adapters}
    _check_aligned_rows(spec, adapters, episodes, cameras)
    if spec.needs_task_text and TASKS_METADATA not in metadata_files:
        raise ValueError(f"{spec.name} requires {TASKS_METADATA}")
    if spec.file_planner:
        planner = load(spec.file_planner)
        planned, file_groups = planner.split_file_tasks(planner.file_tasks(
            dataset, layout, episodes, cameras, node, params, signature, revision, pins.pin,
            adapters.get("row_mapping"), table_files, pins.read))
        return planned, [{**_describe(pins, config, dataset, node, signature, layout, metadata_files),
                          "file_groups": file_groups}]
    applicable = (load(spec.camera_selection)(params, cameras, dataset["key"])
                  if spec.camera_selection else list(cameras))
    if not applicable:
        raise ValueError(f"No selected camera is supported by {spec.name}")
    if spec.work_kind == "video_file":
        planner = video_episode_tasks if node.get('video_task_granularity') == 'episode' else video_file_tasks
        tasks = planner(dataset, layout, episodes, applicable, node, params, signature, revision, pins.pin,
                        adapters.get("row_mapping"))
    else:
        tasks = episode_tasks(dataset, layout, episodes, applicable, node, params, signature, revision,
                              pins.pin, adapters, table_files)
    return tasks, [_describe(pins, config, dataset, node, signature, layout, metadata_files)]


def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Pin inputs and plan physical videos or the node's episode work units."""
    store = source_store(config)
    scan_uri = ObjectStore(config["source"]["scan_uri"]).uri
    if scan_uri != store.uri and not scan_uri.startswith(store.uri + "/"):
        raise ValueError("scan_uri must be inside source.root_uri")
    scan = scan_uri[len(store.uri):].strip("/")
    destination = result_store(config).uri
    if destination == store.uri or destination.startswith(store.uri + "/") or store.uri.startswith(destination + "/"):
        raise ValueError("Source and output roots must be separate")
    datasets = discover(store, scan, dataset_key=config["dataset"].get("dataset_key"))
    revision = code_revision()
    selection = config["selection"]
    signatures = {node['id']: node_signature(
        node, {**definition(node['type']).defaults, **node['params']},
        config['environment']['runtimes'][node['runtime']]) for node in config['nodes']}
    has_video_nodes = any(node["type"] in VIDEO_NODES for node in config["nodes"])
    # Episode-indexed nodes read typed episode metadata; video files do not.
    should_capture_episode_metadata = any(definition(node['type']).work_kind != "video_file"
                                          or node.get('video_task_granularity') == 'episode' for node in config['nodes'])
    # Declared episode tables are extra per-episode Parquet shards, e.g. source provenance.
    episode_tables = config["dataset"].get("episode_tables", [])
    tasks = []
    catalogs = []
    metadata_by_dataset: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        reader = source_store(config, dataset["uri"])
        wanted = selection.get("episodes")
        is_selected_only = selection.get("shard_policy", "strict") == "strict"
        selected_cameras = selection.get("cameras", "all")
        layout = read_dataset(reader, dataset["info"], include_statistics=False,
                              episode_indices=(set(wanted) if is_selected_only and wanted is not None
                                               and not has_video_nodes else None),
                              camera_names=None if selected_cameras == "all" else selected_cameras,
                              should_capture_episode_schemas=should_capture_episode_metadata)
        metadata_by_dataset[dataset['key']] = layout.pop('episode_metadata', {})
        cameras = layout["cameras"] if selected_cameras == "all" else selected_cameras
        episodes = _select_episodes(selection, layout, cameras, dataset["key"])
        pins = _DatasetPins(reader, {"meta/info.json": {**dataset["info_ref"], "key": "meta/info.json"},
                                     **layout["metadata_refs"]})
        metadata_files = ["meta/info.json", *layout["metadata_files"]]
        table_keys, table_shards = _index_episode_tables(pins, episode_tables)
        metadata_files.extend(table_keys)
        metadata_files.extend(pin_tasks_metadata(pins.pin))
        table_files = partial(_table_files, table_shards)
        for node in config["nodes"]:
            planned, described = _plan_node(config, dataset, layout, episodes, cameras, node,
                                            signatures[node['id']], revision, pins, metadata_files, table_files)
            tasks.extend(planned)
            catalogs.extend(described)
    from dap.execution.grouping import publication_groups

    for catalog in catalogs:
        members = [task for task in tasks if task["node_id"] == catalog["node_id"]
                   and task["dataset_key"] == catalog["dataset_key"]]
        for task in members:
            _attach_episode_metadata(task, metadata_by_dataset[catalog['dataset_key']])
        snapshots = {key: value for task in members for key, value in task.get('episode_metadata', {}).items()}
        if snapshots:
            catalog['episode_metadata'] = snapshots
        catalog["publication_groups"] = publication_groups(members)
    if not tasks:
        raise ValueError("Selection produced no annotation tasks")
    plan = {"schema_version": 1, "code_revision": revision, "config": config, "tasks": tasks, "catalogs": catalogs}
    plan["plan_id"] = fingerprint(plan)
    return plan


def node_signature(node: dict[str, Any], params: dict[str, Any], runtime: dict[str, Any]) -> str:
    """Bind computation semantics without scheduling or storage transport code."""
    spec = definition(node["type"])
    return fingerprint({"identity_contract": "computation", "node": spec.name, "schema": spec.schema_version,
                        "params": params, "runtime_identity": runtime["identity"], "runtime_env": runtime.get("env", {}),
                        "computation_revision": provenance.computation_revision(spec.name),
                        "work_contract": VIDEO_WORK_CONTRACT if spec.work_kind == "video_file" else spec.work_contract})


def episode_tasks(dataset: dict[str, Any], layout: dict[str, Any], episodes: list[dict[str, Any]],
                  cameras: list[str], node: dict[str, Any], params: dict[str, Any], signature: str,
                  revision: str, pin: Pin, adapters: dict[str, Any],
                  table_files: Callable[[list[dict[str, Any]]], list[str]]) -> list[dict[str, Any]]:
    """Build one independent task per selected episode and applicable camera.

    Args:
        adapters: Values of the dataset-level source adapters the node consumes.
        table_files: Lists the declared-table shards holding the given episodes.
    """
    spec = definition(node["type"])
    tasks = []
    has_tasks = bool(pin_tasks_metadata(pin))
    groups = []
    for camera in cameras:
        if spec.one_span_per_episode and any(
            len(ep["data_spans"]) != 1 or len(ep["videos"][camera]) != 1 for ep in episodes
        ):
            raise ValueError(f"{spec.name}: the input reader requires one data/video span per episode")
        groups.extend((camera, [episode]) for episode in episodes)
    for camera, members in groups:
        keys = {span["path"] for ep in members for span in ep["data_spans"]}
        input_cameras = (params.get('camera_keys') or [camera]) if spec.multi_view else [camera]
        keys.update(span['path'] for ep in members for view in input_cameras for span in ep['videos'][view])
        if any(adapters.values()):
            # Only the annotated view's sidecar carries the declared row-to-frame clocks.
            keys.update(sidecar_path(span['path']) for ep in members for span in ep['videos'][camera])
        keys.update(table_files(members))
        dependencies = {key: pin(key) for key in sorted(keys)}
        semantic = [{**{key: value for key, value in ep.items() if key not in {"metadata_row", "metadata_file", "videos"}},
                     "videos": {view: ep["videos"][view] for view in input_cameras},
                     "tasks": ep["metadata_row"].get("tasks")} for ep in members]
        identity = {"dataset_uri": dataset["uri"], "dataset_key": dataset["key"], "signature": signature,
                    "camera": camera, "episodes": semantic, "sources": dependencies, **adapters,
                    "fps": layout["info"]["fps"], "shape": layout["info"]["features"][camera]["shape"]}
        if spec.task_text_in_identity and has_tasks:
            identity["task_metadata"] = pin(TASKS_METADATA)
        unit_metadata = {"meta/info.json", *(ep["metadata_file"] for ep in members)}
        if has_tasks:
            unit_metadata.add(TASKS_METADATA)
        files = {**dependencies, **{key: pin(key) for key in sorted(unit_metadata)}}
        identity["metadata"] = {key: files[key] for key in sorted(unit_metadata)}
        tasks.append({"unit_id": fingerprint(identity), "node_id": node["id"], "node": spec.name,
                      "signature": signature, "code_revision": revision, "kind": spec.episode_kind,
                      "dataset_key": dataset["key"], "dataset_uri": dataset["uri"],
                      "camera": camera, "episodes": members, "cameras": input_cameras, **adapters,
                      "video_path": members[0]["videos"][camera][0]["path"] if len(members[0]["videos"][camera]) == 1 else None,
                      "video_selection": "selected",
                      "info": layout["info"], "files": files, "params": params})
    return tasks
