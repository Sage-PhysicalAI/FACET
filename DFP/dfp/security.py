"""Credential rejection and defense-in-depth diagnostic redaction."""

from __future__ import annotations

import re
from typing import Any

# What every redaction substitutes for the removed text. Consumers that must
# recognize an already-redacted value (rather than produce one) match on this
# rather than respelling the literal.
REDACTION_MARKER = "<redacted>"

CREDENTIAL_KEY_RE = re.compile(
    r"access[_-]?key|api[_-]?key|secret|token|password|authorization|credential",
    re.IGNORECASE,
)


def reject_credential_keys(tree: Any, path: str = "") -> None:
    """Reject credential-shaped keys anywhere in a configuration tree."""

    if isinstance(tree, dict):
        for key, value in tree.items():
            where = f"{path}.{key}" if path else str(key)
            if CREDENTIAL_KEY_RE.search(str(key)):
                raise ValueError(f"credential-like key forbidden in config: {where}")
            reject_credential_keys(value, where)
    elif isinstance(tree, list):
        for index, item in enumerate(tree):
            reject_credential_keys(item, f"{path}[{index}]")


_URL_QUERY_RE = re.compile(r"\?[^\s'\"]+")
_URL_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/@\s]+@")
_CREDENTIAL_ASSIGNMENT_RE = re.compile(r"""(?ix)
    (?<![a-z0-9_-])
    (?P<prefix>
        (?P<key_quote>["'])?
        (?P<key>[a-z0-9_-]*(?:access[_-]?key|api[_-]?key|secret|token|password|authorization|credential)[a-z0-9_-]*)
        (?(key_quote)(?P=key_quote))
        \s*[:=]\s*
    )
    (?P<value>
        "(?:\\.|[^"\\])*"
        |
        '(?:\\.|[^'\\])*'
        |
        # An unquoted value can be a Bearer phrase or a structured repr. Its
        # safe boundary is unknowable without parsing arbitrary exception
        # text, so redact the remainder instead of risking a partial leak.
        [\s\S]+
    )
    """)
_BEARER_RE = re.compile(r"""(?ix)\b(?P<scheme>bearer)\s+(?P<token>
        "(?:\\.|[^"\\])*"
        |
        '(?:\\.|[^'\\])*'
        |
        [^\s,;}\]]+
    )""")


def redact_error(text: str) -> str:
    """Redact credential-shaped text, URL userinfo, and URL query strings."""

    def _redact_assignment(match: re.Match[str]) -> str:
        value = match.group("value")
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            replacement = f"{value[0]}{REDACTION_MARKER}{value[0]}"
        else:
            replacement = REDACTION_MARKER
        return f"{match.group('prefix')}{replacement}"

    text = _CREDENTIAL_ASSIGNMENT_RE.sub(_redact_assignment, str(text))
    text = _BEARER_RE.sub(
        lambda match: f"{match.group('scheme')} {REDACTION_MARKER}", text
    )
    text = _URL_USERINFO_RE.sub(rf"\1{REDACTION_MARKER}@", text)
    return _URL_QUERY_RE.sub(f"?{REDACTION_MARKER}", text)


def redact_tree(tree: Any) -> Any:
    """Return a copy with credential-shaped keys and string values redacted."""

    if isinstance(tree, dict):
        return {
            key: (
                REDACTION_MARKER
                if CREDENTIAL_KEY_RE.search(str(key))
                else redact_tree(value)
            )
            for key, value in tree.items()
        }
    if isinstance(tree, list):
        return [redact_tree(item) for item in tree]
    if isinstance(tree, str):
        return redact_error(tree)
    return tree
