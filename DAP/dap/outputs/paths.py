"""Route native output prefixes while preserving source and artifact identities."""
from __future__ import annotations

from dap.contracts import fingerprint, relative_key


def native_output_key(key: str, prefix_mapping: dict[str, str]) -> str:
    """Map an exact directory prefix, leaving every other logical path unchanged."""
    relative_key(key)
    for source, destination in prefix_mapping.items():
        if key == source or key.startswith(source + '/'):
            return destination + key[len(source):]
    return key


def catalog_prefix(node: str, dataset_key: str, prefix_mapping: dict[str, str]) -> str:
    """Isolate routing-specific publication records from earlier native deliveries."""
    prefix = f'_catalog/{relative_key(node)}/{relative_key(dataset_key)}'
    if prefix_mapping:
        prefix += '/routes/' + fingerprint(prefix_mapping)
    return prefix


def validate_prefix_mapping(value: object) -> None:
    """Reject unsafe or overlapping routing prefixes at the configuration boundary."""
    if not isinstance(value, dict) or not all(isinstance(key, str) and isinstance(target, str)
                                             for key, target in value.items()):
        raise ValueError('output.prefix_mapping must map relative directory prefixes to strings')
    for key, target in value.items():
        relative_key(key)
        relative_key(target)
    for prefixes in (list(value), list(value.values())):
        for index, left in enumerate(prefixes):
            for right in prefixes[index + 1:]:
                if left == right or left.startswith(right + '/') or right.startswith(left + '/'):
                    raise ValueError('output.prefix_mapping must have distinct nonoverlapping prefixes')
