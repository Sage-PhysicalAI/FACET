"""Keep the public documentation navigable, bilingual and the pipeline inventory complete."""
from pathlib import Path
import re
from urllib.parse import unquote

import pytest

from dap.registry import NODES

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / 'docs' / 'pipelines'  # written by scripts/mkdocs_hooks.py before a site build
# Pages that exist in both languages: English is the default (no suffix), Chinese carries ".zh".
ENGLISH = sorted({
    *ROOT.glob('README.md'), *ROOT.glob('scripts/README.md'), *ROOT.glob('configs/README.md'),
    *(path for path in ROOT.glob('docs/*.md') if path.parent != GENERATED and not path.stem.endswith('.zh')),
    *ROOT.glob('dap/annotations/*/README.md'),
})
SWITCH_LINE = re.compile(r'\[(English|简体中文)\]\(\S+\) \| \[(English|简体中文)\]\(\S+\)')
NODE_SECTIONS = {
    'README.md': ('Environment and assets', 'Inputs and scheduling', 'Output contract',
                  'Execution and recovery', 'Verification and related documentation'),
    'README.zh.md': ('环境与资产', '输入与调度', '输出契约', '执行与恢复', '验证与相关文档'),
}


def other_language(path: Path) -> Path:
    """Return the same page in the other language."""
    stem = path.stem.removesuffix('.zh') if path.stem.endswith('.zh') else f'{path.stem}.zh'
    return path.with_name(f'{stem}.md')


CHINESE = [other_language(path) for path in ENGLISH]
DOCUMENTS = sorted({*ENGLISH, *CHINESE, *ROOT.glob('dap/annotations/*/docs/*.md')})


def headings_with_slugs(path: Path) -> set[str]:
    content = path.read_text()
    titles = re.findall(r'^#{1,6} (.+)$', content, re.M)
    slugs = {re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-') for title in titles}
    return slugs | set(re.findall(r'id="([^"]+)"', content))


@pytest.mark.parametrize('path', DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_local_document_links_resolve(path: Path) -> None:
    """Catch moved sections and missing guides without requiring network access."""
    text = re.sub(r'```.*?```', '', path.read_text(), flags=re.S)
    for url in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
        if re.match(r'[a-z]+:', url) or url.startswith('/'):
            continue
        filename, _, anchor = url.partition('#')
        target = path.parent / unquote(filename) if filename else path
        assert target.exists(), f'{path.relative_to(ROOT)}: {url}'
        if anchor and target.is_file() and target.suffix == '.md':
            assert unquote(anchor) in headings_with_slugs(target), url


@pytest.mark.parametrize('path', ENGLISH, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_page_exists_in_both_languages(path: Path) -> None:
    """A missing twin would make the site's language menu fall back to English."""
    assert other_language(path).is_file(), f'{path.relative_to(ROOT)} has no Chinese twin'


@pytest.mark.parametrize('path', ENGLISH + CHINESE, ids=lambda p: str(p.relative_to(ROOT)))
def test_pages_switch_language_with_one_click(path: Path) -> None:
    """The first line links each page to its other language when read on GitHub."""
    first_line = path.read_text().split('\n', 1)[0]
    assert SWITCH_LINE.fullmatch(first_line), f'{path.relative_to(ROOT)}: {first_line!r}'
    assert f']({other_language(path).name})' in first_line, first_line


@pytest.mark.parametrize('path', ENGLISH, ids=lambda p: str(p.relative_to(ROOT)))
def test_default_pages_are_english(path: Path) -> None:
    """Prose left in Chinese on a default page would leak into the English site."""
    prose = re.sub(r'```.*?```', '', path.read_text().partition('\n')[2], flags=re.S)
    prose = re.sub(r'`[^`\n]*`', '', prose)  # inline code may quote Chinese anchors or switch lines
    chinese = [number for number, line in enumerate(prose.splitlines(), 2) if re.search(r'[\u4e00-\u9fff]', line)]
    assert not chinese, f'{path.relative_to(ROOT)}: Chinese text on lines {chinese[:10]}'


@pytest.mark.parametrize('overview_name, readme_name', (('pipelines.md', 'README.md'), ('pipelines.zh.md', 'README.zh.md')))
def test_inventory_covers_every_registered_pipeline(overview_name: str, readme_name: str) -> None:
    """A registered node must remain discoverable from the overview in both languages."""
    overview = (ROOT / 'docs' / overview_name).read_text()
    for name in NODES:
        assert f'../dap/annotations/{name}/{readme_name}' in overview
        readme = (ROOT / 'dap/annotations' / name / readme_name).read_text()
        for heading in NODE_SECTIONS[readme_name]:
            assert f'## {heading}' in readme
