"""Accepted-receipt contract shared by camera inference, episode assembly and resume."""
from __future__ import annotations

from typing import Any

EPISODE_VERSIONS_KEY = b'dap.instance_segmentation.episode_versions'


def validate_camera_receipt(task: dict[str, Any], receipt: dict[str, Any]) -> None:
    """Reject state from another camera, input mapping or original code version."""
    if (receipt.get('code_revision') != task['code_revision']
            or receipt.get('signature') != task['signature'] or receipt.get('camera') != task['camera']
            or receipt.get('dataset_key') != task['dataset_key']
            or receipt.get('episode_mappings') != task['episodes']
            or receipt.get('params') != task['params'] or receipt.get('source_versions') != task['files']):
        raise ValueError('Episode camera receipt has incompatible code, parameters or inputs')
