"""Filter definition registry and explicit built-in loading."""

from __future__ import annotations

import importlib
from typing import Any


class Registry:
    def __init__(self, name: str) -> None:
        self._name = name
        self._items: dict[str, Any] = {}

    def register(self, key: str, obj: Any) -> None:
        if key in self._items:
            if self._items[key] is obj:
                return
            raise ValueError(f"{self._name}: duplicate key {key!r}")
        self._items[key] = obj

    def get(self, key: str) -> Any:
        try:
            return self._items[key]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(
                f"{self._name}: unknown key {key!r}; known: {known}"
            ) from None

    def keys(self) -> list[str]:
        return sorted(self._items)


FILTERS = Registry("filters")

BUILTIN_FILTERS: dict[str, str] = {
    "EpisodeSimilarityFilter": "dfp.filters.episode_similarity",
    "VideoStateConsistencyFilter": "dfp.filters.video_state_consistency",
    "ExtremeValueFilter": "dfp.filters.extreme_value",
    "InstructionConsistencyFilter": "dfp.filters.instruction_consistency",
    "VideoQualityFilter": "dfp.filters.video_quality",
    "FKConsistencyFilter": "dfp.filters.fk_consistency",
    "SuddenChangeFilter": "dfp.filters.sudden_change",
    "MotionlessTrimFilter": "dfp.filters.motionless",
    "HumanMotionTrimFilter": "dfp.filters.human_motion",
    "TrendAlignmentFilter": "dfp.filters.trend_alignment",
}


def register_builtins() -> None:
    for filter_type, module_path in BUILTIN_FILTERS.items():
        module = importlib.import_module(module_path)
        definition = getattr(module, "FILTER_DEFINITION")
        if definition.filter_class.__name__ != filter_type:
            raise ValueError(
                f"filters: {module_path} definition class "
                f"{definition.filter_class.__name__!r} != key {filter_type!r}"
            )
        FILTERS.register(filter_type, definition)
