import pytest

import dfp.registry as compatibility_registry
from dfp.filters.registry import BUILTIN_FILTERS, FILTERS, Registry, register_builtins


def test_compatibility_module_reexports_canonical_objects():
    assert compatibility_registry.Registry is Registry
    assert compatibility_registry.FILTERS is FILTERS
    assert compatibility_registry.BUILTIN_FILTERS is BUILTIN_FILTERS
    assert compatibility_registry.register_builtins is register_builtins


def test_register_and_get():
    reg = Registry("demo")
    reg.register("A", int)
    assert reg.get("A") is int


def test_get_unknown_lists_known():
    reg = Registry("demo")
    reg.register("A", int)
    with pytest.raises(KeyError, match="A"):
        reg.get("B")


def test_duplicate_register_rejected():
    reg = Registry("demo")
    reg.register("A", int)
    with pytest.raises(ValueError):
        reg.register("A", float)


def test_builtin_map_covers_all_filters():
    assert set(BUILTIN_FILTERS) == {
        "EpisodeSimilarityFilter",
        "VideoStateConsistencyFilter",
        "ExtremeValueFilter",
        "InstructionConsistencyFilter",
        "VideoQualityFilter",
        "FKConsistencyFilter",
        "SuddenChangeFilter",
        "MotionlessTrimFilter",
        "HumanMotionTrimFilter",
        "TrendAlignmentFilter",
    }


def test_register_builtins_idempotent():
    register_builtins()
    register_builtins()
    for name in BUILTIN_FILTERS:
        assert FILTERS.get(name) is not None


def test_no_unregistered_filter_subclasses():
    """Every concrete BaseFilter subclass in the package must be registered."""
    import importlib
    import inspect
    import pkgutil

    import dfp.filters as pkg
    from dfp.filters.base import BaseFilter

    register_builtins()
    for mod_info in pkgutil.iter_modules(pkg.__path__):
        mod = importlib.import_module(f"{pkg.__name__}.{mod_info.name}")
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(cls, BaseFilter)
                and cls is not BaseFilter
                and not inspect.isabstract(cls)
            ):
                assert cls.__name__ in BUILTIN_FILTERS, f"unregistered: {cls.__name__}"
