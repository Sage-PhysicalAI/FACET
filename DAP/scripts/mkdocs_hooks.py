"""Generate the node pages of the documentation site from the pipeline READMEs.

MkDocs renders only files under ``docs/``. The per-node documentation lives next to
its code in ``dap/annotations/<node>/README.md`` (English) and ``README.zh.md``
(Chinese). Before a build this hook copies both into ``docs/pipelines/`` -- a
generated, git-ignored directory -- and rewrites their relative links for the site.
It also maps links from the other pages onto those generated pages and removes the
language-switch lines that are only useful when browsing the repository on GitHub.

Set ``repo_url`` in mkdocs.yml to turn links to source files and configuration
templates into links to the repository; without it they become plain file names.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mkdocs.plugins import event_priority

ROOT = Path(__file__).resolve().parents[1]
NODE_PACKAGES = ROOT / "dap" / "annotations"
SITE_DIRECTORY = "pipelines"
DOCS_PREFIX = "../../../docs/"
# "[English](README.md) | [简体中文](README.zh.md)" and the reverse order, on a line of its own.
SWITCH_LINE = re.compile(r"^\s*\[(?:English|简体中文)\]\([^)]+\)\s*\|\s*\[(?:English|简体中文)\]\([^)]+\)[ \t]*\n", re.MULTILINE)
MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
README_LINK = re.compile(r"\.\./dap/annotations/([a-z0-9_]+)/README(\.zh)?\.md")


def slugify(title: str, separator: str = "-") -> str:
    """Build heading ids the way GitHub does, so anchors valid on GitHub also work on the site.

    MkDocs drops every non-ASCII character by default, which turns a Chinese heading into an
    empty id (`_1`, `_2`); GitHub keeps letters of all scripts and removes punctuation only.
    """
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", separator)


def on_config(config: dict[str, Any]) -> None:
    """Remember where the repository is published and use GitHub's heading ids."""
    global _REPOSITORY_URL, _REPOSITORY_PATH
    _REPOSITORY_URL = str(config.get("repo_url") or "").rstrip("/")
    _REPOSITORY_PATH = str(config.get("extra", {}).get("repo_path", "")).strip("/")
    config.setdefault("mdx_configs", {}).setdefault("toc", {})["slugify"] = slugify


_REPOSITORY_URL = ""
_REPOSITORY_PATH = ""  # sub-directory of the repository that holds this project


def _source_link(text: str, target: str, package: Path) -> str:
    """Point a link to a file outside docs/ at the repository, or keep its name."""
    if not _REPOSITORY_URL:
        return f"{text} (`{Path(target).name}`)"
    source = (package / target).resolve().relative_to(ROOT).as_posix()
    prefix = f"{_REPOSITORY_PATH}/" if _REPOSITORY_PATH else ""
    return f"[{text}]({_REPOSITORY_URL}/blob/main/{prefix}{source})"


def _node_page(source: Path, package: Path) -> str:
    """Return the site version of one node README."""

    def rewrite(match: re.Match[str]) -> str:
        text, target = match.group(1), match.group(2)
        if re.match(r"[a-z]+:", target):
            return match.group(0)
        path, _, anchor = target.partition("#")
        if path.startswith(DOCS_PREFIX):
            return f"[{text}](../{path[len(DOCS_PREFIX):]}{'#' + anchor if anchor else ''})"
        return _source_link(text, path, package)

    return MARKDOWN_LINK.sub(rewrite, SWITCH_LINE.sub("", source.read_text(encoding="utf-8"), count=1))


def _write_if_changed(path: Path, content: str) -> None:
    """Write only on content changes so `mkdocs serve` does not rebuild in a loop."""
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")


def on_pre_build(config: dict[str, Any]) -> None:
    """Copy every node README into docs/pipelines before MkDocs collects pages."""
    target = Path(config["docs_dir"]) / SITE_DIRECTORY
    target.mkdir(parents=True, exist_ok=True)
    for package in sorted(NODE_PACKAGES.iterdir()):
        if not package.is_dir():
            continue
        for suffix, name in (("", "README.md"), (".zh", "README.zh.md")):
            source = package / name
            if source.is_file():
                _write_if_changed(target / f"{package.name}{suffix}.md", _node_page(source, package))


@event_priority(100)
def on_page_markdown(markdown: str, page: Any, config: dict[str, Any], **kwargs: Any) -> str:
    """Map links to node READMEs onto the generated pages and drop switch lines."""
    markdown = SWITCH_LINE.sub("", markdown, count=1)
    if str(page.file.src_uri).startswith(SITE_DIRECTORY + "/"):
        return markdown
    docs_directory = Path(config["docs_dir"])
    markdown = README_LINK.sub(lambda match: f"pipelines/{match.group(1)}{match.group(2) or ''}.md", markdown)

    def rewrite(match: re.Match[str]) -> str:
        target = match.group(2)
        if not target.startswith("../") or re.match(r"[a-z]+:", target):
            return match.group(0)
        return _source_link(match.group(1), target, docs_directory)

    return MARKDOWN_LINK.sub(rewrite, markdown)
