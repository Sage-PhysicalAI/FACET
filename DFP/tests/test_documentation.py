"""Keep the public documentation navigable, complete and bilingual."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# English pages carry no suffix; the Chinese twin carries ".zh".
ENGLISH = sorted(p for p in DOCS.rglob("*.md") if not p.stem.endswith(".zh"))
SWITCH_LINE = re.compile(r"\[(English|简体中文)\]\(\S+\) \| \[(English|简体中文)\]\(\S+\)")
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
SWITCH = re.compile(r"^\s*\[(?:English|简体中文)\]\([^)]+\)\s*\|\s*\[(?:English|简体中文)\]\([^)]+\)[ \t]*\n", re.M)


def other_language(path: Path) -> Path:
    """Return the same page in the other language."""
    stem = path.stem.removesuffix(".zh") if path.stem.endswith(".zh") else f"{path.stem}.zh"
    return path.with_name(f"{stem}.md")


CHINESE = [other_language(path) for path in ENGLISH]


def content(path: Path) -> str:
    """Return the page without front matter, switch line and code blocks."""
    text = FRONT_MATTER.sub("", path.read_text(encoding="utf-8"))
    return re.sub(r"```.*?```", "", SWITCH.sub("", text, count=1), flags=re.S)


def heading_anchors(path: Path) -> set[str]:
    """Return the anchors a reader may link to: GitHub-style heading ids and explicit ids."""
    text = content(path)
    titles = re.findall(r"^#{1,6} (.+)$", text, re.M)
    slugs = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}
    return slugs | set(re.findall(r"\{\s*#([\w-]+)\s*\}", text))


@pytest.mark.parametrize("path", [*ENGLISH, *CHINESE, ROOT / "README.md", ROOT / "README.zh.md"],
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_local_document_links_resolve(path: Path) -> None:
    """Catch moved sections and missing pages without requiring network access."""
    for url in re.findall(r"\[[^\]]*\]\(([^)\s]+)", content(path)):
        if re.match(r"[a-z]+:", url) or url.startswith("/"):
            continue
        filename, _, anchor = url.partition("#")
        target = (path.parent / unquote(filename)).resolve() if filename else path
        assert target.exists(), f"{path.relative_to(ROOT)}: {url}"
        if anchor and target.is_file() and target.suffix == ".md":
            assert unquote(anchor) in heading_anchors(target), f"{path.relative_to(ROOT)}: {url}"


def test_snippet_includes_resolve() -> None:
    """Images pulled in with pymdownx.snippets are resolved from the repository root."""
    for path in ENGLISH + CHINESE:
        for snippet in re.findall(r'--8<-- "([^"]+)"', path.read_text(encoding="utf-8")):
            assert (ROOT / snippet).is_file(), f"{path.relative_to(ROOT)}: {snippet}"


@pytest.mark.parametrize("path", ENGLISH, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_page_exists_in_both_languages(path: Path) -> None:
    """A missing twin would make the site's language menu fall back to English."""
    assert other_language(path).is_file(), f"{path.relative_to(ROOT)} has no Chinese twin"


@pytest.mark.parametrize("path", [*ENGLISH, *CHINESE], ids=lambda p: str(p.relative_to(ROOT)))
def test_pages_switch_language_with_one_click(path: Path) -> None:
    """The first line after the front matter links a page to its other language on GitHub."""
    first_line = FRONT_MATTER.sub("", path.read_text(encoding="utf-8")).split("\n", 1)[0]
    assert SWITCH_LINE.fullmatch(first_line), f"{path.relative_to(ROOT)}: {first_line!r}"
    assert f"]({other_language(path).name})" in first_line, first_line


@pytest.mark.parametrize("path", ENGLISH, ids=lambda p: str(p.relative_to(ROOT)))
def test_default_pages_are_english(path: Path) -> None:
    """Prose left in Chinese on a default page would leak into the English site."""
    prose = re.sub(r"`[^`\n]*`", "", content(path))
    chinese = [n for n, line in enumerate(prose.splitlines(), 1) if re.search(r"[\u4e00-\u9fff]", line)]
    assert not chinese, f"{path.relative_to(ROOT)}: Chinese text on lines {chinese[:10]}"


def test_navigation_lists_every_page_exactly_once() -> None:
    """An orphan page is unreachable on the site; a missing file breaks the strict build."""
    navigation = ROOT.joinpath("mkdocs.yml").read_text(encoding="utf-8").split("\nnav:", 1)[1]
    listed = re.findall(r"^\s*- (?:[^:\n]+: )?([\w/.-]+\.md)\s*$", navigation, re.M)
    pages = [p.relative_to(DOCS).as_posix() for p in ENGLISH]
    assert sorted(listed) == sorted(pages), f"only in nav: {sorted(set(listed) - set(pages))}; only on disk: {sorted(set(pages) - set(listed))}"
    assert len(listed) == len(set(listed)), "a page is listed twice in the navigation"
