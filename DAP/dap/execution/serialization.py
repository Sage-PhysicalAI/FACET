"""Compact frozen plans without changing worker payloads or unit identities."""

from __future__ import annotations

from typing import Any

from dap.contracts import fingerprint


def compact_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Store repeated task metadata once in checksum-protected shared tables.

    Args:
        plan: Expanded plan produced by the planner.

    Returns:
        The same schema with repeated metadata moved into shared tables. The
        ``episode_metadata`` table exists only when a record carries any.
    """
    has_episode_metadata = any('episode_metadata' in record for record in [*plan['tasks'], *plan['catalogs']])
    names = ['info', 'params', 'episodes', 'files']
    if has_episode_metadata:
        names.append('episode_metadata')
    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    indices: dict[str, dict[str, int]] = {name: {} for name in tables}
    objects: dict[str, dict[int, int]] = {name: {} for name in tables}

    def intern(name: str, value: dict[str, Any]) -> int:
        """Index equal metadata, hashing a shared Python object only once."""
        cached = objects[name].get(id(value))
        if cached is not None:
            return cached
        digest = fingerprint(value)
        index = indices[name].get(digest)
        if index is None:
            index = len(tables[name])
            indices[name][digest] = index
            tables[name].append(value)
        objects[name][id(value)] = index
        return index

    def pack(record: dict[str, Any]) -> dict[str, Any]:
        """Replace the known repeated fields with shared-table indices."""
        result = dict(record)
        for name in ("info", "params"):
            if name in result:
                result[name] = intern(name, record[name])
        for name in ("episodes", "video_episodes"):
            if name in result:
                result[name] = [intern("episodes", item) for item in record[name]]
        for name in ("files", "metadata_files", "index_files", "metadata_refs"):
            if isinstance(record.get(name), dict):
                result[name] = {key: intern("files", value) for key, value in record[name].items()}
        if has_episode_metadata:
            if 'episode_metadata' in record:
                result['episode_metadata'] = {key: intern('episode_metadata', value)
                                              for key, value in record['episode_metadata'].items()}
            if 'camera_tasks' in record:
                result['camera_tasks'] = [pack(task) for task in record['camera_tasks']]
        return result

    result = {key: value for key, value in plan.items() if key != "plan_id"}
    result["schema_version"] = 1
    result["tasks"] = [pack(task) for task in plan["tasks"]]
    result["catalogs"] = [
        {**pack(catalog), "layout": pack(catalog["layout"])}
        for catalog in plan["catalogs"]
    ]
    result["shared"] = tables
    result["plan_id"] = fingerprint(result)
    return result


def expand_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Validate a frozen checksum and restore worker payloads with shared objects.

    Compact checksums are verified before expansion, avoiding serialization of
    the repeated expanded payload.

    Raises:
        ValueError: The checksum, schema, or shared-table reference is invalid.
    """
    if not isinstance(plan, dict):
        raise ValueError("Execution plan must be a JSON object")
    if type(plan.get("schema_version")) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported execution plan schema")
    if fingerprint({key: value for key, value in plan.items() if key != "plan_id"}) != plan.get("plan_id"):
        raise ValueError("Plan checksum mismatch; regenerate it after changing configuration")
    tables = plan.get("shared")
    expected_tables = {'info', 'params', 'episodes', 'files'}
    if isinstance(tables, dict) and 'episode_metadata' in tables:
        expected_tables.add('episode_metadata')
    if (not isinstance(tables, dict)
            or set(tables) != expected_tables
            or any(not isinstance(table, list) or any(not isinstance(item, dict) for item in table)
                   for table in tables.values())):
        raise ValueError("Invalid execution plan shared tables")

    def reference(name: str, index: int) -> dict[str, Any]:
        """Reject invalid indices instead of allowing Python negative indexing."""
        if type(index) is not int or not 0 <= index < len(tables[name]):
            raise ValueError(f"Invalid plan reference: {name}/{index}")
        return tables[name][index]

    def unpack(record: dict[str, Any]) -> dict[str, Any]:
        """Restore only fields encoded by the compact writer."""
        result = dict(record)
        for name in ("info", "params"):
            if name in record:
                result[name] = reference(name, record[name])
        for name in ("episodes", "video_episodes"):
            if name in record:
                result[name] = [reference("episodes", index) for index in record[name]]
        for name in ("files", "metadata_files", "index_files", "metadata_refs"):
            if isinstance(record.get(name), dict):
                result[name] = {key: reference("files", index) for key, index in record[name].items()}
        if 'episode_metadata' in tables:
            if 'episode_metadata' in record:
                result['episode_metadata'] = {key: reference('episode_metadata', index)
                                              for key, index in record['episode_metadata'].items()}
            if 'camera_tasks' in record:
                result['camera_tasks'] = [unpack(task) for task in record['camera_tasks']]
        return result

    return {
        **{key: value for key, value in plan.items() if key != "shared"},
        "tasks": [unpack(task) for task in plan["tasks"]],
        "catalogs": [{**unpack(catalog), "layout": unpack(catalog["layout"])}
                     for catalog in plan["catalogs"]],
    }
