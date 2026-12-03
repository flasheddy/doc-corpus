"""Offline contract tests for two-track extraction, frontmatter, and chunking."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from doc_corpus.extract import (
    ExtractionError,
    chunk_sections,
    extract_html,
    extract_markdown,
    parse_document,
    serialize_document,
)
from doc_corpus.models import CorpusDocument, DiscoveredPage, ExtractedDocument, IndexedSection

SOURCE = "uv"
SLUG = "page"
URL = "https://docs.astral.sh/uv/page.md"
HTML_URL = "https://docs.astral.sh/uv/page.html"
FETCHED_AT = "2026-12-02T12:00:00Z"


def _hash(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _document(body: str, *, title: str = "Document Title") -> ExtractedDocument:
    return ExtractedDocument(
        source=SOURCE,
        slug=SLUG,
        url=URL,
        title=title,
        body=body,
        content_hash=_hash(body),
    )


def _extract_html(
    html: str,
    *,
    content_selector: str = "main",
    strip_selectors: tuple[str, ...] = (),
    unwrap_selectors: tuple[str, ...] = (),
    discovered_title: str | None = None,
) -> ExtractedDocument:
    return extract_html(
        html,
        source=SOURCE,
        slug=SLUG,
        url=HTML_URL,
        discovered_title=discovered_title,
        content_selector=content_selector,
        strip_selectors=strip_selectors,
        unwrap_selectors=unwrap_selectors,
    )


def test_track_a_unwraps_link_headings_outside_fences() -> None:
    text = """# Title

## [Setting](#setting)

Text.

```python
## [Not unwrapped](#inside-fence)
```
"""
    document = extract_markdown(text, source=SOURCE, slug=SLUG, url=URL)

    assert document.title == "Title"
    assert (
        document.body
        == """# Title

## Setting

Text.

```python
## [Not unwrapped](#inside-fence)
```
"""
    )


def test_track_a_preserves_literal_html_like_tokens() -> None:
    text = """# Title

The placeholders <RULE_CODE> and <PATH> and Vec<T> must survive.

```rust
let value: Vec<T> = <RULE_CODE>;
```
"""
    document = extract_markdown(text, source=SOURCE, slug=SLUG, url=URL)

    assert "<RULE_CODE>" in document.body
    assert "<PATH>" in document.body
    assert "Vec<T>" in document.body
    assert document.body.count("<RULE_CODE>") == 2


def test_track_a_normalizes_line_endings_and_trailing_whitespace() -> None:
    text = "# Title  \r\n\r\nOutside  \r\n\r\n```\r\nInside  \r\n```\r\n"
    document = extract_markdown(text, source=SOURCE, slug=SLUG, url=URL)

    assert "\r" not in document.body
    assert document.body == "# Title\n\nOutside\n\n```\nInside  \n```\n"


def test_track_a_canonical_body_normalization_preserves_fenced_blank_lines() -> None:
    text = "\n\n# Title\n\n\n\nParagraph.\n\n\n\n```\n\n\n```\n\n\n"
    document = extract_markdown(text, source=SOURCE, slug=SLUG, url=URL)

    assert document.body == "# Title\n\nParagraph.\n\n```\n\n\n```\n"


@pytest.mark.parametrize(
    ("text", "discovered_title", "expected"),
    [
        ("# Heading\n\nA sufficiently long body.\n", None, "Heading"),
        ("## Subheading\n\nA sufficiently long body.\n", "Fallback", "Fallback"),
        ("## Subheading\n\nA sufficiently long body.\n", None, "Subheading"),
        ("### Third\n\nA sufficiently long body.\n", None, "Third"),
    ],
)
def test_track_a_title_resolution_order(
    text: str,
    discovered_title: str | None,
    expected: str,
) -> None:
    document = extract_markdown(
        text,
        source=SOURCE,
        slug=SLUG,
        url=URL,
        discovered_title=discovered_title,
    )
    assert document.title == expected


def test_track_a_fails_without_a_title() -> None:
    with pytest.raises(ExtractionError) as exc_info:
        extract_markdown(
            "A sufficiently long body without any headings.\n",
            source=SOURCE,
            slug=SLUG,
            url=URL,
        )
    assert exc_info.value.exit_code == 1


def test_extracted_document_rejects_bad_hash() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source=SOURCE,
            slug=SLUG,
            url=URL,
            title="Title",
            body="A sufficiently long body.\n",
            content_hash="0" * 64,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"body": "short\n"},
        {"body": "No trailing newline but sufficiently long."},
        {"title": "Line one\nLine two"},
        {"title": "x" * 501},
        {"slug": "-bad"},
        {"slug": "a" * 201},
        {"url": "http://docs.astral.sh/uv/page.md"},
        {"source": "-bad"},
    ],
)
def test_extracted_document_rejects_invalid_fields(overrides: dict[str, str]) -> None:
    body = overrides.get("body", "A sufficiently long body.\n")
    payload: dict[str, str] = {
        "source": SOURCE,
        "slug": SLUG,
        "url": URL,
        "title": "Title",
        "body": body,
        "content_hash": _hash(body),
    }
    payload.update(overrides)

    with pytest.raises(ValidationError):
        ExtractedDocument.model_validate(payload)


def test_discovered_page_validation() -> None:
    page = DiscoveredPage(
        url="https://docs.astral.sh/uv/page.md",
        slug="page",
        discovered_title="Page",
    )
    assert page.discovered_title == "Page"

    with pytest.raises(ValidationError):
        DiscoveredPage(url="http://docs.astral.sh/uv/page.md", slug="page")
    with pytest.raises(ValidationError):
        DiscoveredPage(url="https://docs.astral.sh/uv/page.md", slug="-bad")


@pytest.mark.parametrize(
    "fetched_at",
    [
        "",
        "2026-12-02T12:00:00",
        "2026-12-02T12:00:00+01:00",
        "not-a-timestamp",
    ],
)
def test_corpus_document_rejects_non_utc_fetched_at(fetched_at: str) -> None:
    body = "A sufficiently long body.\n"
    with pytest.raises(ValidationError):
        CorpusDocument(
            source=SOURCE,
            slug=SLUG,
            url=URL,
            title="Title",
            fetched_at=fetched_at,
            body=body,
            content_hash=_hash(body),
        )


def test_corpus_document_accepts_utc_fetched_at() -> None:
    body = "A sufficiently long body.\n"
    document = CorpusDocument(
        source=SOURCE,
        slug=SLUG,
        url=URL,
        title="Title",
        fetched_at=FETCHED_AT,
        body=body,
        content_hash=_hash(body),
    )
    assert document.fetched_at == FETCHED_AT


def test_indexed_section_validation() -> None:
    section = IndexedSection(
        section_id="uv:page:0000",
        source=SOURCE,
        slug=SLUG,
        url=URL,
        doc_title="Document Title",
        heading="Heading",
        heading_level=1,
        body="Section body.",
        local_path="uv/page.md",
        content_hash=_hash("A sufficiently long body.\n"),
    )
    assert section.heading_level == 1

    with pytest.raises(ValidationError):
        IndexedSection(
            section_id="uv:page:0000",
            source=SOURCE,
            slug=SLUG,
            url=URL,
            doc_title="Document Title",
            heading="Heading",
            heading_level=4,
            body="Section body.",
            local_path="uv/page.md",
            content_hash=_hash("A sufficiently long body.\n"),
        )
    with pytest.raises(ValidationError):
        IndexedSection(
            section_id="uv:page:0000",
            source=SOURCE,
            slug=SLUG,
            url=URL,
            doc_title="Document Title",
            heading="Heading",
            heading_level=1,
            body="",
            local_path="uv/page.md",
            content_hash=_hash("A sufficiently long body.\n"),
        )
    with pytest.raises(ValidationError):
        IndexedSection(
            section_id="uv:page:0000",
            source=SOURCE,
            slug=SLUG,
            url=URL,
            doc_title="Document Title",
            heading="Heading",
            heading_level=1,
            body="Section body.",
            local_path="uv/page.txt",
            content_hash=_hash("A sufficiently long body.\n"),
        )


def test_frontmatter_round_trip_preserves_horizontal_rule_and_hash() -> None:
    body = "# Title\n\nIntro paragraph.\n\n---\n\nAfter the rule.\n"
    document = _document(body)
    raw = serialize_document(document, fetched_at=FETCHED_AT)

    assert raw.startswith(
        '---\nsource: "uv"\n'
        'url: "https://docs.astral.sh/uv/page.md"\n'
        'title: "Document Title"\n'
        f'fetched_at: "{FETCHED_AT}"\n'
    )
    assert "\n---\n\n# Title\n\nIntro paragraph.\n\n---\n\nAfter the rule.\n" in raw

    parsed = parse_document(raw, slug=SLUG)
    assert parsed.body == body
    assert parsed.content_hash == document.content_hash
    assert parsed.fetched_at == FETCHED_AT


def _valid_frontmatter() -> str:
    return serialize_document(_document("A sufficiently long body.\n"), fetched_at=FETCHED_AT)


def _add_unknown_key(raw: str) -> str:
    return raw.replace('source: "uv"\n', 'source: "uv"\nunknown: "x"\n')


def _remove_quotes(raw: str) -> str:
    return raw.replace('source: "uv"', "source: uv")


def _duplicate_key(raw: str) -> str:
    return raw.replace('source: "uv"\n', 'source: "uv"\nsource: "uv"\n')


def _remove_fetched_at(raw: str) -> str:
    return raw.replace(f'fetched_at: "{FETCHED_AT}"\n', "")


def _reorder_keys(raw: str) -> str:
    return raw.replace(
        'source: "uv"\nurl: "https://docs.astral.sh/uv/page.md"\n',
        'url: "https://docs.astral.sh/uv/page.md"\nsource: "uv"\n',
    )


def _add_comment(raw: str) -> str:
    return raw.replace('source: "uv"\n', '# comment\nsource: "uv"\n')


def _escape_newline_in_value(raw: str) -> str:
    return raw.replace('title: "Document Title"', 'title: "Line\\nBreak"')


def _remove_leading_marker(raw: str) -> str:
    return raw.removeprefix("---\n")


def _remove_body_separator(raw: str) -> str:
    return raw.replace("\n---\n\n", "\n\n", 1)


@pytest.mark.parametrize(
    "mutator",
    [
        _add_unknown_key,
        _remove_quotes,
        _duplicate_key,
        _remove_fetched_at,
        _reorder_keys,
        _add_comment,
        _escape_newline_in_value,
        _remove_leading_marker,
        _remove_body_separator,
    ],
)
def test_frontmatter_rejects_nonconformant_input(mutator: Callable[[str], str]) -> None:
    mutated = mutator(_valid_frontmatter())
    with pytest.raises(ExtractionError) as exc_info:
        parse_document(mutated, slug=SLUG)
    assert exc_info.value.exit_code == 1


def test_track_b_ruff_rule_page(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "ruff_rule_page.html").read_text(encoding="utf-8")
    document = _extract_html(
        html,
        content_selector="article",
        strip_selectors=("a.headerlink",),
        unwrap_selectors=("a.toclink",),
    )

    assert document.title == "unused-import (F401)"
    assert document.body == (
        "# unused-import (F401)\n"
        "\n"
        "What it does\n"
        "\n"
        "Checks for unused imports.\n"
        "\n"
        "```python\n"
        "import os\n"
        "```\n"
        "\n"
        "Use `F401` in your config.\n"
    )


def test_track_b_helix_chapter(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "helix_chapter.html").read_text(encoding="utf-8")
    document = _extract_html(
        html,
        content_selector="main",
        unwrap_selectors=("a.header",),
    )

    assert document.title == "Keymap"
    assert document.body == (
        "# Keymap\n"
        "\n"
        "Keymap description.\n"
        "\n"
        "| Mode | Key | Action |\n"
        "| --- | --- | --- |\n"
        "| Normal | `h` | Move left |\n"
        "| Insert | `Esc` | Normal mode again |\n"
        "\n"
        "- First\n"
        "  - Nested\n"
        "- Second\n"
        "\n"
        "```toml\n"
        "[keys.normal]\n"
        'h = "move_char_left"\n'
        "```\n"
    )


def test_track_b_opencode_article(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "opencode_article.html").read_text(encoding="utf-8")
    document = _extract_html(
        html,
        content_selector="article",
        strip_selectors=(
            'footer[data-slot="article-footer"]',
            'div[data-slot="code-head"]',
            'button[data-slot="code-copy"]',
            'span[data-slot="heading-copied"]',
        ),
        unwrap_selectors=('button[data-slot="heading-link"]',),
    )

    assert document.title == "Getting Started"
    assert document.body == (
        "# Getting Started\n"
        "\n"
        "Intro paragraph.\n"
        "\n"
        "---\n"
        "\n"
        "## Install\n"
        "\n"
        "````\n"
        "npm install\n"
        "```\n"
        "embedded triple backticks\n"
        "```\n"
        "````\n"
    )


def test_track_b_horizontal_rule_round_trips_through_frontmatter(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "opencode_article.html").read_text(encoding="utf-8")
    document = _extract_html(
        html,
        content_selector="article",
        strip_selectors=(
            'footer[data-slot="article-footer"]',
            'div[data-slot="code-head"]',
            'button[data-slot="code-copy"]',
            'span[data-slot="heading-copied"]',
        ),
        unwrap_selectors=('button[data-slot="heading-link"]',),
    )
    raw = serialize_document(document, fetched_at=FETCHED_AT)
    parsed = parse_document(raw, slug=SLUG)

    assert "\n\n---\n\n" in parsed.body
    assert parsed.body == document.body
    assert parsed.content_hash == document.content_hash


def test_track_b_prunes_builtin_non_content_elements() -> None:
    html = """<html>
<head><title>Title</title></head>
<body><main>
<h1>Title</h1>
<script>bad script</script>
<style>bad style</style>
<noscript>bad noscript</noscript>
<template>bad template</template>
<svg><text>bad svg</text></svg>
<iframe>bad iframe</iframe>
<p>Good content for the body.</p>
</main></body>
</html>"""
    document = _extract_html(html)

    assert "bad " not in document.body
    assert "Good content for the body." in document.body


def test_track_b_strip_and_unwrap_selectors() -> None:
    html = """<main>
<h1>Title</h1>
<p><span class="drop">bad</span><a class="wrap" href="#x">good content for the body</a></p>
</main>"""
    document = _extract_html(
        html,
        strip_selectors=("span.drop",),
        unwrap_selectors=("a.wrap",),
    )

    assert "bad" not in document.body
    assert "good content for the body" in document.body
    assert "[" not in document.body


def test_track_b_inline_formatting_links_and_images() -> None:
    html = """<main>
<h1>Title</h1>
<p><strong>Bold</strong> <em>italic</em> <del>gone</del>
<a href="https://example.com/x">link</a>
<a href="javascript:void(0)">plain</a>
<a href="#frag">frag</a>
<img alt="pic" src="/img.png">
<img alt="" src="/ignored.png"></p>
</main>"""
    document = _extract_html(html)

    assert document.body == (
        "# Title\n"
        "\n"
        "**Bold** *italic* ~~gone~~ "
        "[link](https://example.com/x) plain [frag](#frag) "
        "![pic](https://docs.astral.sh/img.png)\n"
    )


def test_track_b_blockquote() -> None:
    html = "<main><h1>Title</h1><blockquote><p>One</p><p>Two</p></blockquote></main>"
    document = _extract_html(html)

    assert document.body == "# Title\n\n> One\n> \n> Two\n"


def test_track_b_definition_list_details_and_hr() -> None:
    html = """<main>
<h1>Title</h1>
<dl><dt>Term</dt><dd>Desc</dd></dl>
<details><summary>More</summary><p>Hidden</p></details>
<hr>
</main>"""
    document = _extract_html(html)

    assert document.body == "# Title\n\n**Term**\n\n: Desc\n\n**More**\n\nHidden\n\n---\n"


def test_track_b_table_escapes_pipes_and_collapses_breaks() -> None:
    html = """<main>
<h1>Title</h1>
<table>
<tr><th>A</th><th>B</th></tr>
<tr><td>a|b</td><td>line<br>two</td></tr>
</table>
</main>"""
    document = _extract_html(html)

    assert document.body == ("# Title\n\n| A | B |\n| --- | --- |\n| a\\|b | line two |\n")


def test_track_b_table_ignores_nested_table_rows() -> None:
    html = """<main>
<h1>Title</h1>
<table>
<thead><tr><th>Outer</th><th>Value</th></tr></thead>
<tbody><tr><td>row</td><td><table><tr><td>inner</td></tr></table></td></tr></tbody>
</table>
</main>"""
    document = _extract_html(html)

    assert document.body == "# Title\n\n| Outer | Value |\n| --- | --- |\n| row | inner |\n"


def test_track_b_lists_and_multi_block_items() -> None:
    html = """<main>
<h1>Title</h1>
<ul><li><p>First</p><p>Second</p></li></ul>
<ol><li>One</li><li>Two</li></ol>
</main>"""
    document = _extract_html(html)

    assert document.body == "# Title\n\n- First\n  Second\n\n1. One\n2. Two\n"


def test_track_b_inline_code_padding() -> None:
    html = "<main><h1>Title</h1><p>Use <code>a`b</code> and <code>plain</code>.</p></main>"
    document = _extract_html(html)

    assert document.body == "# Title\n\nUse `` a`b `` and `plain`.\n"


def test_track_b_inline_code_preserves_internal_spaces() -> None:
    html = "<main><h1>Title</h1><p>Use <code>a  b</code> with enough body text.</p></main>"
    document = _extract_html(html)

    assert "`a  b`" in document.body


def test_track_b_heading_newlines_collapse() -> None:
    html = """<main>
<h1>Title</h1>
<h2>Two<br>Lines</h2>
<p>Body text long enough.</p>
</main>"""
    document = _extract_html(html)

    assert document.body == "# Title\n\n## Two Lines\n\nBody text long enough.\n"


@pytest.mark.parametrize(
    ("html", "discovered_title", "expected"),
    [
        (
            "<html><head><title>Head</title></head><body><main>"
            "<h1>Heading One</h1><p>Body text long enough.</p></main></body></html>",
            None,
            "Heading One",
        ),
        (
            "<html><head><title>Head</title></head><body><main>"
            "<h2>Heading Two</h2><p>Body text long enough.</p></main></body></html>",
            None,
            "Heading Two",
        ),
        (
            "<html><head><title>Head Title</title></head><body><main>"
            "<p>Body text long enough.</p></main></body></html>",
            None,
            "Head Title",
        ),
        (
            "<html><head></head><body><main><p>Body text long enough.</p></main></body></html>",
            "Discovered Title",
            "Discovered Title",
        ),
    ],
)
def test_track_b_title_resolution_order(
    html: str,
    discovered_title: str | None,
    expected: str,
) -> None:
    document = _extract_html(html, discovered_title=discovered_title)
    assert document.title == expected


def test_track_b_fails_without_a_title() -> None:
    html = "<html><head></head><body><main><p>Body text long enough.</p></main></body></html>"
    with pytest.raises(ExtractionError) as exc_info:
        _extract_html(html)
    assert exc_info.value.exit_code == 1


def test_track_b_requires_content_selector() -> None:
    html = "<html><body><main><p>Body text long enough.</p></main></body></html>"
    with pytest.raises(ExtractionError) as exc_info:
        _extract_html(html, content_selector="article")
    assert exc_info.value.exit_code == 1


def test_chunker_preamble_and_heading_sections() -> None:
    body = (
        "Intro paragraph.\n"
        "\n"
        "# Title One\n"
        "\n"
        "Body one.\n"
        "\n"
        "#### Subdetail\n"
        "\n"
        "Detail text.\n"
        "\n"
        "## Title Two\n"
        "\n"
        "Body two.\n"
    )
    document = _document(body, title="Doc Title")
    sections = chunk_sections(document, local_path="uv/page.md")

    assert [
        (section.section_id, section.heading, section.heading_level, section.body)
        for section in sections
    ] == [
        ("uv:page:0000", "Doc Title", 1, "Intro paragraph."),
        (
            "uv:page:0001",
            "Title One",
            1,
            "Body one.\n\n#### Subdetail\n\nDetail text.",
        ),
        ("uv:page:0002", "Title Two", 2, "Body two."),
    ]
    assert all(section.local_path == "uv/page.md" for section in sections)
    assert all(section.doc_title == "Doc Title" for section in sections)
    assert all(section.url == URL for section in sections)
    assert all(section.content_hash == document.content_hash for section in sections)


def test_chunker_omits_empty_parent_stub() -> None:
    body = "# Parent\n## Child\n\nChild body text.\n"
    document = _document(body, title="Doc")
    sections = chunk_sections(document, local_path="uv/page.md")

    assert len(sections) == 1
    assert sections[0].heading == "Child"
    assert sections[0].heading_level == 2
    assert sections[0].body == "Child body text."


def test_chunker_falls_back_when_no_sections_remain() -> None:
    body = "# This title is long enough to validate\n"
    document = _document(body, title="Doc")
    sections = chunk_sections(document, local_path="uv/page.md")

    assert len(sections) == 1
    assert sections[0].heading == "Doc"
    assert sections[0].heading_level == 1
    assert sections[0].body == body.strip()


def test_chunker_ignores_headings_inside_fences() -> None:
    body = "# Title\n\n```\n# Not a heading\n```\n\nText after fence.\n"
    document = _document(body)
    sections = chunk_sections(document, local_path="uv/page.md")

    assert len(sections) == 1
    assert sections[0].heading == "Title"
    assert "# Not a heading" in sections[0].body
    assert sections[0].body.endswith("Text after fence.")


@pytest.mark.parametrize(
    "body",
    [
        "Plain preamble text long enough to validate.\n",
        "# Title\n\nBody text long enough to validate.\n",
        "## Section\n\nBody text long enough to validate.\n",
        "#### Detail\n\nBody text long enough to validate.\n",
    ],
)
def test_chunker_every_valid_document_yields_a_section(body: str) -> None:
    document = _document(body)
    sections = chunk_sections(document, local_path="uv/page.md")

    assert len(sections) >= 1
    assert all(section.body.strip() for section in sections)


def test_fixtures_have_no_trailing_whitespace_or_space_before_tab(
    fixtures_dir: Path,
) -> None:
    for path in sorted(fixtures_dir.iterdir()):
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            assert line == line.rstrip(" \t"), f"{path.name}:{line_number} trailing whitespace"
            assert " \t" not in line, f"{path.name}:{line_number} space-before-tab indentation"
