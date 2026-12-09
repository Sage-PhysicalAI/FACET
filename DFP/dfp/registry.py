"""Compatibility imports for the filter registry.

New code should import these objects from :mod:`dfp.filters.registry`.
"""

from .filters.registry import BUILTIN_FILTERS, FILTERS, Registry, register_builtins

__all__ = ["BUILTIN_FILTERS", "FILTERS", "Registry", "register_builtins"]
