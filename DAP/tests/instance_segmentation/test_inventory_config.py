"""Inventory prompts and limits are node configuration, not dataset code."""
from pathlib import Path

import pytest
import yaml

from dap.registry import NODES

ROOT = Path(__file__).resolve().parents[2]


def test_inventory_prompt_is_optional_text() -> None:
    """Omitting it keeps the built-in prompt; a domain prompt must be nonempty text."""
    definition = NODES['instance_segmentation']
    assert definition.defaults['inventory_prompt'] is None
    definition.validate({'model_revision': 'fixture'})
    definition.validate({'model_revision': 'fixture', 'inventory_prompt': 'Only visible objects.'})
    for value in ('', '   ', 1, ['objects']):
        with pytest.raises(ValueError, match='inventory_prompt'):
            definition.validate({'model_revision': 'fixture', 'inventory_prompt': value})


def test_template_needs_no_inventory_prompt() -> None:
    """The shipped template relies on the built-in prompt; domains add their own text."""
    template = yaml.safe_load((ROOT / 'configs/nodes/instance_segmentation.yaml').read_text())['params']
    assert 'inventory_prompt' not in template
    NODES['instance_segmentation'].validate(template)


@pytest.mark.parametrize('limit', [0, -1, 15, True, 4.0, '4'])
def test_invalid_inventory_limit_is_rejected(limit: object) -> None:
    """Reject out-of-range and noninteger limits at the configuration boundary."""
    with pytest.raises(ValueError, match='VLM_MAX_OBJECTS'):
        NODES['instance_segmentation'].validate({'model_revision': 'fixture', 'VLM_MAX_OBJECTS': limit})


@pytest.mark.parametrize('limit', [1, 4, 10, 14])
def test_inventory_limit_is_configurable(limit: int) -> None:
    """Default to ten while allowing an explicit budget of up to fourteen."""
    assert NODES['instance_segmentation'].defaults['VLM_MAX_OBJECTS'] == 10
    NODES['instance_segmentation'].validate({'model_revision': 'fixture', 'VLM_MAX_OBJECTS': limit})


@pytest.mark.parametrize('threshold', [-0.1, 1.1, float('nan')])
def test_invalid_new_instance_threshold(threshold: float) -> None:
    """Reject invalid new-instance thresholds before dispatch."""
    with pytest.raises(ValueError, match='SAM31_NEW_DET_THRESH'):
        NODES['instance_segmentation'].validate({'model_revision': 'fixture', 'SAM31_NEW_DET_THRESH': threshold})
