import pytest

from dfp.security import redact_error, redact_tree, reject_credential_keys


def test_credential_keys_are_rejected_with_the_full_path():
    with pytest.raises(
        ValueError,
        match=r"credential-like key forbidden in config: dataset\.items\[0\]\.token",
    ):
        reject_credential_keys({"dataset": {"items": [{"token": "secret"}]}})


def test_tree_redaction_preserves_structure_and_redacts_nested_strings():
    tree = {
        "endpoint": "https://user:pass@example.test/data?signature=secret",
        "nested": [{"api_key": "secret", "message": "Bearer secret"}],
    }

    assert redact_tree(tree) == {
        "endpoint": "https://<redacted>@example.test/data?<redacted>",
        "nested": [{"api_key": "<redacted>", "message": "Bearer <redacted>"}],
    }


def test_error_redaction_leaves_plain_diagnostics_unchanged():
    message = "dataset metadata is missing"

    assert redact_error(message) == message
