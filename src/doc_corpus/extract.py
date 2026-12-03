"""Two-track Markdown extraction, strict frontmatter, and section chunking."""

from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urljoin, urlsplit

from pydantic import ValidationError
from selectolax.lexbor import LexborHTMLParser, LexborNode

from doc_corpus.exit_codes import EXIT_SCHEMA_ERROR
from doc_corpus.models import CorpusDocument, ExtractedDocument, IndexedSection

_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})\s*$")
_LINK_HEADING_RE = re.compile(r"^(#{1,6}) \[(.+?)\]\(#[^)]+\)\s*$")
_H1_RE = re.compile(r"^# (.+)$")
_H2_H3_RE = re.compile(r"^#{2,3} (.+)$")
_SECTION_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_CLASS_LANGUAGE_RE = re.compile(r"(?:language-|lang-|highlight-)([a-zA-Z0-9_+#.-]+)")
_FRONTMATTER_LINE_RE = re.compile(r'^([a-z_]+): (".*")$')
_FRONTMATTER_KEYS = ("source", "url", "title", "fetched_at", "content_hash")
_BUILTIN_STRIP_SELECTOR = "script, style, noscript, template, svg, iframe"
_BLOCK_TAGS = frozenset(
    {
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "pre",
        "ul",
        "ol",
        "table",
        "blockquote",
        "dl",
        "details",
        "hr",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "nav",
        "aside",
        "figure",
        "figcaption",
    }
)


class ExtractionError(Exception):
    """An extraction or document-validation failure with its exit code."""

    def __init__(self, message: str, *, exit_code: int = EXIT_SCHEMA_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def extract_markdown(
    text: str,
    *,
    source: str,
    slug: str,
    url: str,
    discovered_title: str | None = None,
) -> ExtractedDocument:
    """Normalize a Markdown page without invoking an HTML parser."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    output: list[str] = []
    fence: tuple[str, int] | None = None
    for line in normalized.split("\n"):
        if fence is None:
            opened = _opening_fence(line)
            if opened is not None:
                output.append(line)
                fence = opened
                continue
            rewritten = _LINK_HEADING_RE.sub(r"\1 \2", line)
            output.append(rewritten.rstrip(" \t"))
        else:
            output.append(line)
            if _closing_fence(line, *fence):
                fence = None

    body = _normalize_body("\n".join(output))
    title = _resolve_markdown_title(body, discovered_title)
    return _build_extracted_document(source=source, slug=slug, url=url, title=title, body=body)


def extract_html(
    html: str,
    *,
    source: str,
    slug: str,
    url: str,
    content_selector: str,
    discovered_title: str | None = None,
    strip_selectors: tuple[str, ...] = (),
    unwrap_selectors: tuple[str, ...] = (),
) -> ExtractedDocument:
    """Convert an HTML page to deterministic Markdown through the Lexbor DOM."""
    parser = LexborHTMLParser(html)
    head_title = _head_title(parser)
    root = parser.css_first(content_selector)
    if root is None:
        raise ExtractionError(f"content selector {content_selector!r} matched no element")
    _prune(root, strip_selectors, unwrap_selectors)
    renderer = _MarkdownRenderer(url)
    body = renderer.render(root)
    title = _resolve_html_title(root, head_title, discovered_title)
    return _build_extracted_document(source=source, slug=slug, url=url, title=title, body=body)


def serialize_document(document: ExtractedDocument, *, fetched_at: str) -> str:
    """Serialize the strict JSON-quoted scalar frontmatter and body."""
    values = {
        "source": document.source,
        "url": document.url,
        "title": document.title,
        "fetched_at": fetched_at,
        "content_hash": document.content_hash,
    }
    header = "".join(
        f"{key}: {json.dumps(values[key], ensure_ascii=False)}\n" for key in _FRONTMATTER_KEYS
    )
    return f"---\n{header}---\n\n{document.body}"


def parse_document(raw_text: str, *, slug: str) -> CorpusDocument:
    """Parse a canonical Markdown file through the anchored frontmatter grammar."""
    if not raw_text.startswith("---\n"):
        raise ExtractionError("frontmatter must begin at byte 0 with '---\\n'")
    header_block, separator, after = raw_text[4:].partition("\n---\n")
    if separator != "\n---\n" or not after.startswith("\n"):
        raise ExtractionError("frontmatter closing marker or body separator is invalid")
    body = after[1:]
    values = _parse_frontmatter(header_block)
    try:
        return CorpusDocument(
            source=values["source"],
            slug=slug,
            url=values["url"],
            title=values["title"],
            fetched_at=values["fetched_at"],
            body=body,
            content_hash=values["content_hash"],
        )
    except ValidationError as exc:
        raise ExtractionError(str(exc)) from exc


def chunk_sections(
    document: ExtractedDocument | CorpusDocument,
    *,
    local_path: str,
) -> tuple[IndexedSection, ...]:
    """Split a normalized document into deterministic H1-H3 sections."""
    candidates = _split_sections(document)
    non_empty = [section for section in candidates if section[2].strip()]
    if not non_empty:
        non_empty = [(document.title, 1, document.body.strip())]

    sections: list[IndexedSection] = []
    for ordinal, (heading, heading_level, body) in enumerate(non_empty):
        try:
            sections.append(
                IndexedSection(
                    section_id=f"{document.source}:{document.slug}:{ordinal:04d}",
                    source=document.source,
                    slug=document.slug,
                    url=document.url,
                    doc_title=document.title,
                    heading=heading,
                    heading_level=heading_level,
                    body=body.strip(),
                    local_path=local_path,
                    content_hash=document.content_hash,
                )
            )
        except ValidationError as exc:
            raise ExtractionError(str(exc)) from exc
    return tuple(sections)


def _opening_fence(line: str) -> tuple[str, int] | None:
    match = _FENCE_RE.match(line)
    if match is None:
        return None
    fence = match.group("fence")
    if fence.startswith("`") and "`" in match.group("info"):
        return None
    return fence[0], len(fence)


def _closing_fence(line: str, character: str, length: int) -> bool:
    match = _FENCE_CLOSE_RE.match(line)
    if match is None:
        return False
    fence = match.group("fence")
    return fence[0] == character and len(fence) >= length


def _normalize_body(text: str) -> str:
    output: list[str] = []
    pending_blank = False
    fence: tuple[str, int] | None = None
    for line in text.split("\n"):
        if fence is not None:
            output.append(line)
            if _closing_fence(line, *fence):
                fence = None
            continue
        opened = _opening_fence(line)
        if opened is not None:
            _flush_blank(output, pending_blank)
            pending_blank = False
            output.append(line)
            fence = opened
            continue
        if not line.strip():
            pending_blank = True
            continue
        _flush_blank(output, pending_blank)
        pending_blank = False
        output.append(line)
    body = "\n".join(output)
    return f"{body}\n" if body else "\n"


def _flush_blank(output: list[str], pending: bool) -> None:
    if pending and output:
        output.append("")


def _resolve_markdown_title(body: str, discovered_title: str | None) -> str:
    headings = _unfenced_headings(body)
    h1 = next((text for level, text in headings if level == 1), None)
    if h1 is not None:
        return h1
    if discovered_title is not None:
        cleaned = _clean_title_text(discovered_title)
        if cleaned is not None:
            return cleaned
    fallback = next((text for level, text in headings if level in {2, 3}), None)
    if fallback is not None:
        return fallback
    raise ExtractionError("document has no usable title")


def _unfenced_headings(body: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    fence: tuple[str, int] | None = None
    for line in body.split("\n"):
        if fence is not None:
            if _closing_fence(line, *fence):
                fence = None
            continue
        opened = _opening_fence(line)
        if opened is not None:
            fence = opened
            continue
        match = _H1_RE.fullmatch(line)
        if match is not None:
            text = match.group(1).strip()
            if text:
                headings.append((1, text))
            continue
        match = _H2_H3_RE.fullmatch(line)
        if match is not None:
            text = match.group(1).strip()
            if text:
                headings.append((len(line) - len(line.lstrip("#")), text))
    return headings


def _clean_title_text(value: str) -> str | None:
    cleaned = value.replace("**", "").replace("*", "").replace("`", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def _build_extracted_document(
    *,
    source: str,
    slug: str,
    url: str,
    title: str,
    body: str,
) -> ExtractedDocument:
    content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    try:
        return ExtractedDocument(
            source=source,
            slug=slug,
            url=url,
            title=title,
            body=body,
            content_hash=content_hash,
        )
    except ValidationError as exc:
        raise ExtractionError(str(exc)) from exc


def _head_title(parser: LexborHTMLParser) -> str | None:
    node = parser.css_first("title")
    if node is None:
        return None
    cleaned = _clean_inline(node.text(), collapse_newlines=True)
    return cleaned or None


def _prune(
    root: LexborNode,
    strip_selectors: tuple[str, ...],
    unwrap_selectors: tuple[str, ...],
) -> None:
    for node in root.css(_BUILTIN_STRIP_SELECTOR):
        node.decompose()
    for selector in strip_selectors:
        for node in root.css(selector):
            node.decompose()
    for selector in unwrap_selectors:
        for node in root.css(selector):
            node.unwrap()


def _resolve_html_title(
    root: LexborNode,
    head_title: str | None,
    discovered_title: str | None,
) -> str:
    for tag in ("h1", "h2"):
        node = root.css_first(tag)
        if node is None:
            continue
        candidate = _clean_inline(node.text(separator=" "), collapse_newlines=True)
        if candidate:
            return candidate
    if head_title is not None:
        return head_title
    if discovered_title is not None:
        cleaned = _clean_title_text(discovered_title)
        if cleaned is not None:
            return cleaned
    raise ExtractionError("document has no usable title")


def _split_sections(
    document: ExtractedDocument | CorpusDocument,
) -> list[tuple[str, int, str]]:
    sections: list[tuple[str, int, str]] = []
    heading = document.title
    level = 1
    lines: list[str] = []
    fence: tuple[str, int] | None = None
    for line in document.body.split("\n"):
        if fence is not None:
            lines.append(line)
            if _closing_fence(line, *fence):
                fence = None
            continue
        opened = _opening_fence(line)
        if opened is not None:
            fence = opened
            lines.append(line)
            continue
        match = _SECTION_HEADING_RE.fullmatch(line)
        if match is not None:
            sections.append((heading, level, "\n".join(lines).strip()))
            heading = match.group(2).strip()
            level = len(match.group(1))
            lines = []
            continue
        lines.append(line)
    sections.append((heading, level, "\n".join(lines).strip()))
    return sections


def _parse_frontmatter(header_block: str) -> dict[str, str]:
    values: dict[str, str] = {}
    keys: list[str] = []
    for line in header_block.split("\n"):
        match = _FRONTMATTER_LINE_RE.fullmatch(line)
        if match is None:
            raise ExtractionError("frontmatter line is not a strict JSON-quoted scalar")
        key = match.group(1)
        raw_value = match.group(2)
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            raise ExtractionError("frontmatter value is not valid JSON") from exc
        if not isinstance(value, str):
            raise ExtractionError("frontmatter value must decode to a string")
        if "\r" in value or "\n" in value:
            raise ExtractionError("frontmatter values must not contain CR or LF")
        if key in values:
            raise ExtractionError(f"duplicate frontmatter key {key!r}")
        values[key] = value
        keys.append(key)
    if tuple(keys) != _FRONTMATTER_KEYS:
        raise ExtractionError("frontmatter keys are missing, unknown, or out of order")
    return values


class _MarkdownRenderer:
    def __init__(self, page_url: str) -> None:
        self._page_url = page_url

    def render(self, root: LexborNode) -> str:
        return _normalize_body("\n\n".join(self._render_blocks(root)))

    def _render_blocks(self, container: LexborNode) -> list[str]:
        blocks: list[str] = []
        inline: list[str] = []
        for child in container.iter(include_text=True):
            if child.is_text_node:
                inline.append(self._render_text(child))
            elif child.is_comment_node:
                continue
            elif child.tag is not None and child.tag in _BLOCK_TAGS:
                self._flush_inline(blocks, inline)
                blocks.extend(self._render_block(child))
            else:
                inline.append(self._render_inline(child))
        self._flush_inline(blocks, inline)
        return blocks

    @staticmethod
    def _flush_inline(blocks: list[str], inline: list[str]) -> None:
        text = _clean_inline("".join(inline), collapse_newlines=False)
        if text:
            blocks.append(text)
        inline.clear()

    def _render_block(self, node: LexborNode) -> list[str]:
        tag = node.tag
        if tag is None:
            return []
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            return self._render_heading(node, level=int(tag[1]))
        if tag == "p":
            text = _clean_inline(self._render_children(node), collapse_newlines=False)
            return [text] if text else []
        if tag == "pre":
            return self._render_code_block(node)
        if tag == "hr":
            return ["---"]
        return self._render_structured_block(node, tag)

    def _render_structured_block(self, node: LexborNode, tag: str) -> list[str]:
        if tag in {"ul", "ol"}:
            rendered = self._render_list(node, depth=0)
            return [rendered] if rendered else []
        if tag == "table":
            rendered = self._render_table(node)
            return [rendered] if rendered else []
        if tag == "blockquote":
            return self._render_blockquote(node)
        if tag == "dl":
            rendered = self._render_definition_list(node)
            return [rendered] if rendered else []
        if tag == "details":
            rendered = self._render_details(node)
            return [rendered] if rendered else []
        return self._render_blocks(node)

    def _render_heading(self, node: LexborNode, *, level: int) -> list[str]:
        text = _clean_inline(self._render_children(node), collapse_newlines=True)
        return [f"{'#' * level} {text}"] if text else []

    def _render_children(self, node: LexborNode) -> str:
        parts: list[str] = []
        for child in node.iter(include_text=True):
            if child.is_text_node:
                parts.append(self._render_text(child))
            elif child.is_comment_node:
                continue
            else:
                parts.append(self._render_inline(child))
        return "".join(parts)

    @staticmethod
    def _render_text(node: LexborNode) -> str:
        return re.sub(r"\s+", " ", node.text())

    def _render_inline(self, node: LexborNode) -> str:
        tag = node.tag
        if tag is None:
            return ""
        if tag in {"strong", "b"}:
            return _wrap_inline(self._render_children(node), "**")
        if tag in {"em", "i"}:
            return _wrap_inline(self._render_children(node), "*")
        if tag in {"del", "s"}:
            return _wrap_inline(self._render_children(node), "~~")
        if tag == "code":
            return _render_inline_code(node.text())
        if tag == "a":
            return self._render_link(node)
        if tag == "img":
            return self._render_image(node)
        if tag == "br":
            return "\n"
        return self._render_children(node)

    def _render_link(self, node: LexborNode) -> str:
        text = _clean_inline(self._render_children(node), collapse_newlines=True)
        href = node.attributes.get("href")
        if not text or not href:
            return text
        if href.startswith("#"):
            return f"[{text}]({href})"
        resolved = _resolve_url(self._page_url, href)
        return f"[{text}]({resolved})" if resolved is not None else text

    def _render_image(self, node: LexborNode) -> str:
        alt = (node.attributes.get("alt") or "").strip()
        src = node.attributes.get("src") or ""
        if not alt or not src or src.startswith("#"):
            return ""
        resolved = _resolve_url(self._page_url, src)
        return f"![{alt}]({resolved})" if resolved is not None else ""

    def _render_code_block(self, node: LexborNode) -> list[str]:
        code = node.css_first("code")
        content_node = code if code is not None else node
        raw = content_node.text().replace("\r\n", "\n").replace("\r", "\n")
        if not raw.strip():
            return []
        language = _language_hint(node, content_node)
        longest = max((len(match) for match in re.findall(r"`+", raw)), default=0)
        fence = "`" * max(3, longest + 1)
        header = f"{fence}{language}" if language else fence
        return [f"{header}\n{raw}\n{fence}"]

    def _render_list(self, node: LexborNode, *, depth: int) -> str:
        ordered = node.tag == "ol"
        lines: list[str] = []
        index = 0
        for child in node.iter(include_text=True):
            if child.is_text_node or child.is_comment_node or child.tag != "li":
                continue
            index += 1
            marker = f"{index}. " if ordered else "- "
            lines.extend(self._render_list_item(child, marker=marker, depth=depth))
        return "\n".join(lines)

    def _render_list_item(self, node: LexborNode, *, marker: str, depth: int) -> list[str]:
        items = self._collect_list_item_items(node, depth=depth)
        return _format_list_items(items, marker=marker, depth=depth)

    def _collect_list_item_items(
        self,
        node: LexborNode,
        *,
        depth: int,
    ) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        inline: list[str] = []

        def flush() -> None:
            text = _clean_inline("".join(inline), collapse_newlines=False)
            if text:
                items.append(("block", text))
            inline.clear()

        for child in node.iter(include_text=True):
            if child.is_text_node:
                inline.append(self._render_text(child))
            elif child.is_comment_node:
                continue
            elif child.tag in {"ul", "ol"}:
                flush()
                rendered = self._render_list(child, depth=depth + 1)
                if rendered:
                    items.append(("nested", rendered))
            elif child.tag is not None and child.tag in _BLOCK_TAGS:
                flush()
                items.extend(("block", block) for block in self._render_block(child))
            else:
                inline.append(self._render_inline(child))
        flush()
        return items

    def _render_table(self, node: LexborNode) -> str:
        rows: list[list[str]] = []
        for row in _table_rows(node):
            cells = [
                _clean_inline(self._render_children(cell), collapse_newlines=False)
                for cell in row.iter(include_text=True)
                if _is_cell(cell)
            ]
            if not cells:
                continue
            rows.append(
                [re.sub(r"\s*\n\s*", " ", cell).strip().replace("|", r"\|") for cell in cells]
            )
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        padded = [row + [""] * (width - len(row)) for row in rows]
        lines = [_format_table_row(padded[0]), _format_table_row(["---"] * width)]
        lines.extend(_format_table_row(row) for row in padded[1:])
        return "\n".join(lines)

    def _render_blockquote(self, node: LexborNode) -> list[str]:
        blocks = self._render_blocks(node)
        if not blocks:
            return []
        text = "\n\n".join(blocks)
        return ["\n".join(f"> {line}" if line else "> " for line in text.split("\n"))]

    def _render_definition_list(self, node: LexborNode) -> str:
        parts: list[str] = []
        for child in node.iter(include_text=True):
            if child.is_text_node or child.is_comment_node:
                continue
            if child.tag == "dt":
                term = _clean_inline(self._render_children(child), collapse_newlines=True)
                if term:
                    parts.append(f"**{term}**")
            elif child.tag == "dd":
                description = "\n\n".join(self._render_blocks(child)).strip()
                if description:
                    parts.append(f": {description}")
        return "\n\n".join(parts)

    def _render_details(self, node: LexborNode) -> str:
        summary: str | None = None
        blocks: list[str] = []
        for child in node.iter(include_text=True):
            if child.is_text_node or child.is_comment_node:
                continue
            if child.tag == "summary":
                summary = _clean_inline(self._render_children(child), collapse_newlines=True)
            else:
                blocks.extend(self._render_block(child))
        parts: list[str] = []
        if summary:
            parts.append(f"**{summary}**")
        if blocks:
            parts.append("\n\n".join(blocks))
        return "\n\n".join(parts)


def _table_rows(node: LexborNode) -> list[LexborNode]:
    """Direct `<tr>` rows of a table, including rows in direct section children."""
    rows: list[LexborNode] = []
    for child in node.iter(include_text=True):
        if child.is_text_node or child.is_comment_node:
            continue
        if child.tag == "tr":
            rows.append(child)
        elif child.tag in {"thead", "tbody", "tfoot"}:
            rows.extend(
                row
                for row in child.iter(include_text=True)
                if not row.is_text_node and not row.is_comment_node and row.tag == "tr"
            )
    return rows


def _is_cell(node: LexborNode) -> bool:
    return not node.is_text_node and not node.is_comment_node and node.tag in {"th", "td"}


def _format_table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _format_list_items(items: list[tuple[str, str]], *, marker: str, depth: int) -> list[str]:
    base = " " * (2 * depth)
    continuation = " " * (2 * depth + len(marker))
    lines: list[str] = []
    first = True
    for kind, value in items:
        if kind == "nested":
            if first:
                lines.append(base + marker.rstrip())
                first = False
            lines.extend(value.split("\n"))
            continue
        block_lines = value.split("\n")
        if first:
            lines.append(base + marker + block_lines[0])
            lines.extend(_indent_lines(block_lines[1:], continuation))
            first = False
        else:
            lines.extend(_indent_lines(block_lines, continuation))
    if first:
        lines.append(base + marker.rstrip())
    return lines


def _indent_lines(lines: list[str], prefix: str) -> list[str]:
    return [f"{prefix}{line}" if line else "" for line in lines]


def _wrap_inline(text: str, marker: str) -> str:
    return f"{marker}{text}{marker}" if text.strip() else ""


def _render_inline_code(text: str) -> str:
    raw = text.replace("\r\n", "\n").replace("\r", "\n")
    if not raw:
        return ""
    longest = max((len(match) for match in re.findall(r"`+", raw)), default=0)
    fence = "`" * (longest + 1)
    if "`" in raw or raw.startswith(" ") or raw.endswith(" "):
        return f"{fence} {raw} {fence}"
    return f"{fence}{raw}{fence}"


def _language_hint(pre: LexborNode, code: LexborNode) -> str | None:
    for node in (code, pre, code.parent, pre.parent):
        if node is None:
            continue
        for attribute in ("data-language", "data-lang"):
            value = node.attributes.get(attribute)
            if value and value.strip():
                return value.strip()
    for node in (code, pre):
        hint = _class_language(node)
        if hint is not None:
            return hint
    parent = pre.parent
    if parent is not None:
        classes = (parent.attributes.get("class") or "").split()
        if "highlight" in classes:
            return _class_language(parent)
    return None


def _class_language(node: LexborNode) -> str | None:
    class_value = node.attributes.get("class") or ""
    match = _CLASS_LANGUAGE_RE.search(class_value)
    return match.group(1) if match is not None else None


def _resolve_url(base: str, href: str) -> str | None:
    try:
        resolved = urljoin(base, href)
        parts = urlsplit(resolved)
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or not parts.netloc:
        return None
    return resolved


def _clean_inline(text: str, *, collapse_newlines: bool) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]*\n[ \t]*", "\n", normalized)
    if collapse_newlines:
        normalized = normalized.replace("\n", " ")
    return normalized.strip()


__all__ = [
    "ExtractionError",
    "chunk_sections",
    "extract_html",
    "extract_markdown",
    "parse_document",
    "serialize_document",
]
