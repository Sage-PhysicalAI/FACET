import pytest

from dfp.utils.names import (
    has_portable_dataset_component_chars,
    has_portable_name_chars,
)


@pytest.mark.parametrize("value", ["dataset", "arm.joint-1", "name_2", ".", ".."])
def test_portable_name_characters_accept_supported_strings(value):
    assert has_portable_name_chars(value)


@pytest.mark.parametrize("value", ["", "has/slash", "has space", "é", None, 1])
def test_portable_name_characters_reject_other_values(value):
    assert not has_portable_name_chars(value)


@pytest.mark.parametrize("value", ["schema=name", "train", "task_a", "v3.0"])
def test_dataset_component_characters_accept_mirror_names(value):
    assert has_portable_dataset_component_chars(value)


@pytest.mark.parametrize("value", ["", ".", "..", "a/b", "a\\b", "two words"])
def test_dataset_component_characters_reject_unsafe_names(value):
    assert not has_portable_dataset_component_chars(value)
