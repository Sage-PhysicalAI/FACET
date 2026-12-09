"""Documentation site hooks: GitHub-compatible heading ids and language-switch lines.

MkDocs drops every non-ASCII character when it builds a heading id, which turns a Chinese
heading into an empty id (``_1``, ``_2``). The site therefore uses the rule GitHub applies,
so that an anchor written for the repository also works on the site.

Each page starts with a language-switch line for reading on GitHub, for example
``[English](page.md) | [简体中文](page.zh.md)``. The header's language menu does the same
job on the site, so the line is removed there.
"""
from __future__ import annotations

import re
from typing import Any

SWITCH_LINE = re.compile(
    r"^\s*\[(?:English|简体中文)\]\([^)]+\)\s*\|\s*\[(?:English|简体中文)\]\([^)]+\)[ \t]*\n",
    re.MULTILINE,
)


def slugify(title: str, separator: str = "-") -> str:
    """Build a heading id the way GitHub does: lowercase, punctuation dropped, hyphens."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", separator)


def on_config(config: dict[str, Any]) -> None:
    """Use GitHub's heading ids for the ``toc`` extension."""
    config.setdefault("mdx_configs", {}).setdefault("toc", {})["slugify"] = slugify


def on_page_markdown(markdown: str, **kwargs: Any) -> str:
    """Drop the GitHub-only language-switch line from the rendered page."""
    return SWITCH_LINE.sub("", markdown, count=1)
