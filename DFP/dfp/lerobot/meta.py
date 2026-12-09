"""LeRobot V3 metadata parsing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import string
from typing import Any

from packaging.version import InvalidVersion, parse

from ..storage.base import ObjectInfo, Storage, validate_relpath
from ..utils.validation import coerce_integral_at_least

META_DIR = "meta"
INFO_PATH = f"{META_DIR}/info.json"
# The only LeRobot dataset-format series this reader understands.
V3_CODEBASE_MAJOR = 3
EPISODES_PREFIX = "meta/episodes/"
EPISODE_COLUMNS = [
    "episode_index",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
    "length",
]
_INTEGER_FORMAT_RE = re.compile(r"(?:0?\d+)?d")
DATA_PATH_FIELDS = frozenset({"chunk_index", "file_index"})
VIDEO_PATH_FIELDS = frozenset({"video_key", "chunk_index", "file_index"})


@dataclass(frozen=True)
class EpisodeRow:
    episode_index: int
    chunk_index: int
    file_index: int
    dataset_from_index: int
    dataset_to_index: int
    length: int


@dataclass
class DatasetMeta:
    info: dict
    fps: float
    data_path_template: str
    features: dict
    episodes: list[EpisodeRow]
    tasks: dict[int, str]
    snapshot: dict[str, ObjectInfo]


def codebase_version_major(version: object) -> int | None:
    """Return the major component of a parseable LeRobot codebase version.

    LeRobot writes the literal ``"v3.0"``, but it reads the field back through
    ``packaging.version.parse`` and compares only the major component, so
    ``"3.0"``, ``"v3"``, and ``"V3.0"`` are all the same version upstream.
    Values that are not strings, or that do not parse as a version at all,
    have no major component.
    """
    if not isinstance(version, str):
        return None
    try:
        return parse(version).major
    except InvalidVersion:
        return None


def is_v3_codebase_version(version: object) -> bool:
    """Report whether ``version`` names a LeRobot v3 dataset format."""

    return codebase_version_major(version) == V3_CODEBASE_MAJOR


def flatten_feature_names(feature: dict, dim: int | None = None) -> list[str]:
    names = feature.get("names")
    if names is None:
        n = dim if dim is not None else int(feature.get("shape", [0])[0])
        return [f"col{i}" for i in range(n)]
    if isinstance(names, list):
        return [str(n) for n in names]
    if isinstance(names, dict):
        out: list[str] = []

        def walk(prefix: str, node) -> None:
            if isinstance(node, dict):
                for key, child in node.items():
                    walk(f"{prefix}{key}.", child)
            elif isinstance(node, list):
                out.extend(f"{prefix}{n}" for n in node)
            else:
                out.append(f"{prefix}{node}")

        walk("", names)
        return out
    raise ValueError(f"unsupported feature names form: {type(names)}")


def render_path_template(
    template: str, allowed_fields: frozenset[str], label: str, **values: Any
) -> str:
    """Render and path-validate one relpath from an info.json path template.

    The template is dataset-supplied, so the field names, conversions and
    format specs it may use are all restricted before it reaches str.format.
    """
    if not isinstance(template, str) or not template:
        raise ValueError(
            f"{label} template must be a non-empty string, got {template!r}"
        )
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError as err:
        raise ValueError(f"invalid {label} template: {err}") from err
    for _, field_name, format_spec, conversion in fields:
        if field_name is None:
            continue
        if field_name not in allowed_fields:
            raise ValueError(
                f"{label} template field must be one of "
                f"{sorted(allowed_fields)}, got {field_name!r}"
            )
        if conversion is not None:
            raise ValueError(f"{label} template conversions are not allowed")
        if format_spec and not _INTEGER_FORMAT_RE.fullmatch(format_spec):
            raise ValueError(
                f"{label} template format for {field_name!r} must be an integer "
                f"d format, got {format_spec!r}"
            )
    try:
        rendered = template.format(**values)
    except (KeyError, ValueError) as err:
        raise ValueError(f"invalid {label} template: {err}") from err
    return validate_relpath(rendered)


def render_data_path(template: str, chunk_index: int, file_index: int) -> str:
    return render_path_template(
        template,
        DATA_PATH_FIELDS,
        "data_path",
        chunk_index=chunk_index,
        file_index=file_index,
    )


def _load_tasks(storage: Storage, snapshot: dict[str, ObjectInfo]) -> dict[int, str]:
    for relpath in ("meta/tasks.parquet", "meta/tasks.jsonl"):
        if relpath in snapshot:
            if relpath.endswith(".parquet"):
                table = storage.read_parquet(
                    relpath, expect=snapshot[relpath]
                ).to_pydict()
                # Some pandas-exported datasets retain an index-named text
                # column, so accept the sole non-index column as task text.
                task_col = (
                    "task"
                    if "task" in table
                    else next((k for k in table if k != "task_index"), None)
                )
                if task_col is None:
                    return {}
                if "task_index" in table:
                    return {
                        int(i): t.strip()
                        for i, t in zip(table["task_index"], table[task_col])
                        if isinstance(t, str) and t.strip()
                    }
                return {
                    i: t.strip()
                    for i, t in enumerate(table[task_col])
                    if isinstance(t, str) and t.strip()
                }
            rows = [
                json.loads(line)
                for line in storage.get_bytes(relpath, expect=snapshot[relpath])
                .decode("utf-8")
                .splitlines()
                if line.strip()
            ]
            return {
                int(r["task_index"]): r["task"].strip()
                for r in rows
                if isinstance(r.get("task"), str) and r["task"].strip()
            }
    return {}


def load_meta(storage: Storage, duplicate_episode_policy: str = "error") -> DatasetMeta:
    if duplicate_episode_policy not in ("error", "first", "last"):
        raise ValueError(f"bad duplicate_episode_policy {duplicate_episode_policy!r}")
    # Build the object snapshot before any conditional reads so all metadata
    # belongs to one observed dataset state.
    snapshot: dict[str, ObjectInfo] = {}
    for obj in storage.list_objects("meta/") + storage.list_objects("data/"):
        if obj.relpath in snapshot:
            raise ValueError(f"duplicate relpath in dataset listing: {obj.relpath}")
        snapshot[obj.relpath] = obj
    if INFO_PATH not in snapshot:
        raise ValueError(f"{INFO_PATH} missing: not a LeRobot V3 dataset")
    info = storage.get_json(INFO_PATH, expect=snapshot[INFO_PATH])
    if not isinstance(info, dict):
        raise ValueError("meta/info.json must contain a JSON object")
    version = info.get("codebase_version")
    if not is_v3_codebase_version(version):
        raise ValueError(
            f"unsupported codebase_version {version!r} "
            f"(need major version {V3_CODEBASE_MAJOR})"
        )
    for key in ("features", "fps", "data_path"):
        if key not in info:
            raise ValueError(f"info.json missing required key {key!r}")
    fps_value = info["fps"]
    if (
        isinstance(fps_value, bool)
        or not isinstance(fps_value, (int, float))
        or not math.isfinite(float(fps_value))
        or float(fps_value) <= 0
    ):
        raise ValueError(
            f"info.json fps must be a finite number > 0, got {fps_value!r}"
        )
    fps = float(fps_value)
    if not isinstance(info["features"], dict):
        raise ValueError("info.json features must be an object")
    if not isinstance(info["data_path"], str) or not info["data_path"]:
        raise ValueError("info.json data_path must be a non-empty string")
    # Validate field names, format specs and path safety before parsing the
    # episode table.  Per-file collision checks happen in build_work_items.
    render_data_path(info["data_path"], 0, 0)

    episode_meta_paths = sorted(
        p for p in snapshot if p.startswith(EPISODES_PREFIX) and p.endswith(".parquet")
    )
    if not episode_meta_paths:
        raise ValueError(
            f"no episode metadata found under {EPISODES_PREFIX} (*.parquet)"
        )

    rows: list[EpisodeRow] = []
    for relpath in episode_meta_paths:
        table = storage.read_parquet(
            relpath, columns=EPISODE_COLUMNS, expect=snapshot[relpath]
        ).to_pydict()
        missing_columns = [name for name in EPISODE_COLUMNS if name not in table]
        if missing_columns:
            raise ValueError(
                f"{relpath}: missing episode metadata columns {missing_columns}"
            )
        column_lengths = {name: len(table[name]) for name in EPISODE_COLUMNS}
        if len(set(column_lengths.values())) != 1:
            raise ValueError(
                f"{relpath}: episode metadata columns have inconsistent lengths "
                f"{column_lengths}"
            )
        for i in range(column_lengths["episode_index"]):
            prefix = f"{relpath} row {i}"
            episode_index = coerce_integral_at_least(
                table["episode_index"][i], f"{prefix} episode_index", minimum=0
            )
            chunk_index = coerce_integral_at_least(
                table["data/chunk_index"][i], f"{prefix} data/chunk_index", minimum=0
            )
            file_index = coerce_integral_at_least(
                table["data/file_index"][i], f"{prefix} data/file_index", minimum=0
            )
            dataset_from_index = coerce_integral_at_least(
                table["dataset_from_index"][i],
                f"{prefix} dataset_from_index",
                minimum=0,
            )
            dataset_to_index = coerce_integral_at_least(
                table["dataset_to_index"][i], f"{prefix} dataset_to_index", minimum=0
            )
            length = coerce_integral_at_least(
                table["length"][i], f"{prefix} length", minimum=1
            )
            if dataset_to_index <= dataset_from_index:
                raise ValueError(
                    f"episode {episode_index}: dataset_to_index must be greater than "
                    f"dataset_from_index ({dataset_to_index} <= {dataset_from_index})"
                )
            row = EpisodeRow(
                episode_index=episode_index,
                chunk_index=chunk_index,
                file_index=file_index,
                dataset_from_index=dataset_from_index,
                dataset_to_index=dataset_to_index,
                length=length,
            )
            if row.dataset_to_index - row.dataset_from_index != row.length:
                raise ValueError(
                    f"episode {row.episode_index}: to-from != length "
                    f"({row.dataset_to_index}-{row.dataset_from_index} != {row.length})"
                )
            rows.append(row)

    seen: dict[int, EpisodeRow] = {}
    for row in rows:
        if row.episode_index in seen:
            if duplicate_episode_policy == "error":
                raise ValueError(f"duplicate episode_index {row.episode_index}")
            if duplicate_episode_policy == "last":
                seen[row.episode_index] = row
        else:
            seen[row.episode_index] = row
    episodes = sorted(seen.values(), key=lambda r: r.episode_index)
    if not episodes:
        raise ValueError("episode metadata contains no episodes")

    return DatasetMeta(
        info=info,
        fps=fps,
        data_path_template=str(info["data_path"]),
        features=dict(info["features"]),
        episodes=episodes,
        tasks=_load_tasks(storage, snapshot),
        snapshot=snapshot,
    )
