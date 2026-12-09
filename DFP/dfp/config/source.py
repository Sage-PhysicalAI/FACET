"""Strict loading and merging for configuration source layers."""

from __future__ import annotations

import types
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from omegaconf import OmegaConf

from ..utils.validation import is_strict_int


def load_yaml(path: Path) -> dict[str, Any]:
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(value, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    _reject_interpolation(value, str(path))
    return value


def validate_layer(value: Any, schema: type[Any], path: str) -> None:
    """Validate one partial source layer without performing type coercion."""

    _validate_typed_value(value, schema, path)


def _reject_interpolation(tree: Any, path: str) -> None:
    if isinstance(tree, dict):
        for key, value in tree.items():
            _reject_interpolation(value, f"{path}.{key}")
    elif isinstance(tree, list):
        for index, value in enumerate(tree):
            _reject_interpolation(value, f"{path}[{index}]")
    elif isinstance(tree, str) and "${" in tree:
        raise ValueError(f"OmegaConf interpolation is forbidden in config: {path}")


def _validate_typed_value(value: Any, annotation: Any, path: str) -> None:
    if annotation is Any:
        return
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (types.UnionType, Union):
        for option in args:
            try:
                _validate_typed_value(value, option, path)
                return
            except (TypeError, ValueError):
                pass
        expected = " | ".join(_type_name(option) for option in args)
        raise TypeError(f"{path} must be {expected}, got {type(value).__name__}")

    if is_dataclass(annotation):
        if not isinstance(value, dict):
            raise TypeError(f"{path} must be a mapping, got {type(value).__name__}")
        hints = get_type_hints(annotation)
        known = {item.name for item in fields(annotation)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"{path} has unknown keys: {sorted(unknown)}")
        for key, item in value.items():
            _validate_typed_value(item, hints[key], f"{path}.{key}")
        return

    if origin is list:
        if not isinstance(value, list):
            raise TypeError(f"{path} must be list, got {type(value).__name__}")
        for index, item in enumerate(value):
            _validate_typed_value(item, args[0], f"{path}[{index}]")
        return

    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{path} must be a mapping, got {type(value).__name__}")
        key_type, value_type = args
        for key, item in value.items():
            _validate_typed_value(key, key_type, f"{path}.<key>")
            _validate_typed_value(item, value_type, f"{path}.{key}")
        return

    if annotation is type(None):
        if value is not None:
            raise TypeError(f"{path} must be null, got {type(value).__name__}")
        return
    if annotation is int:
        if not is_strict_int(value):
            raise TypeError(f"{path} must be int, got {type(value).__name__}")
        return
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{path} must be numeric, got {type(value).__name__}")
        return
    if annotation is bool:
        if type(value) is not bool:
            raise TypeError(f"{path} must be bool, got {type(value).__name__}")
        return
    if annotation is str:
        if type(value) is not str:
            raise TypeError(f"{path} must be str, got {type(value).__name__}")
        return
    if not isinstance(value, annotation):
        raise TypeError(
            f"{path} must be {_type_name(annotation)}, got {type(value).__name__}"
        )


def _type_name(annotation: Any) -> str:
    return getattr(annotation, "__name__", str(annotation))


def strict_merge(schema: type[Any], *layers: Any) -> dict[str, Any]:
    merged = OmegaConf.merge(OmegaConf.structured(schema), *layers)
    value = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(value, dict):
        raise TypeError(
            f"structured config {schema.__name__} did not produce a mapping"
        )
    return value


def split_dotlist(
    dotlist: list[str] | None,
    stage_names: list[str],
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    dataset_items: list[str] = []
    stage_items: dict[str, list[str]] = {name: [] for name in stage_names}
    run_items: list[str] = []
    for item in dotlist or []:
        key = item.split("=", 1)[0]
        if key.startswith("dataset."):
            dataset_items.append(item[len("dataset.") :])
            continue
        if key.startswith("pipeline."):
            rest = key[len("pipeline.") :]
            stage_name = rest.split(".", 1)[0]
            if stage_name not in stage_items:
                raise ValueError(
                    f"dotlist references unknown pipeline stage {stage_name!r}; "
                    f"available stages: {sorted(stage_names)}"
                )
            prefix = f"pipeline.{stage_name}."
            if not key.startswith(prefix) or len(key) == len(prefix):
                raise ValueError(f"dotlist must name a filter parameter after {prefix}")
            stage_items[stage_name].append(item[len(prefix) :])
            continue
        run_items.append(item)
    return dataset_items, stage_items, run_items


def dotlist_config(items: list[str]) -> Any:
    return OmegaConf.from_dotlist(items) if items else OmegaConf.create({})


def config_container(config: Any) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=False)
    if not isinstance(value, dict):
        raise TypeError("dotlist did not produce a mapping")
    _reject_interpolation(value, "dotlist")
    return value
