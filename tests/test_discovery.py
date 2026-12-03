"""Offline contract tests for discovery engines and slug derivation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import RequestRecorder

from doc_corpus.config import SettingsConfig, SourceConfig
from doc_corpus.discovery import (
    DiscoveryError,
    _scan_markdown_links,
    derive_slug,
    discover,
)
from doc_corpus.exit_codes import EXIT_EMPTY_BATCH, EXIT_SCHEMA_ERROR, EXIT_UNAVAILABLE
from doc_corpus.http import AsyncHttpClient, HttpError

SettingsFactory = Callable[..., SettingsConfig]
SourceFactory = Callable[..., SourceConfig]

LLMS_URL = "https://docs.astral.sh/uv/llms.txt"
SITEMAP_URL = "https://opencode.ai/docs/sitemap.xml"
HELIX_TOC_URL = "https://docs.helix-editor.com/toc.html"


def _response(body: str, content_type: str) -> httpx.Response:
    return httpx.Response(
        200,
        content=body.encode("utf-8"),
        headers={"content-type": content_type},
    )


def _client(
    settings: SettingsConfig,
    handler: Callable[[httpx.Request], httpx.Response],
) -> AsyncHttpClient:
    return AsyncHttpClient(settings, transport=httpx.MockTransport(handler))


def _llms_text(*urls: str) -> str:
    lines = ["# Test documentation", ""]
    lines.extend(f"- [Page {index}]({url})" for index, url in enumerate(urls, start=1))
    return "\n".join(lines) + "\n"


@pytest.fixture
def make_source() -> SourceFactory:
    def factory(**overrides: Any) -> SourceConfig:
        payload: dict[str, Any] = {
            "name": "uv",
            "enabled": True,
            "discovery": "llms_txt",
            "entry_url": LLMS_URL,
            "include_prefixes": ["https://docs.astral.sh/uv/"],
            "format": "markdown",
            "min_pages": 1,
            "max_pages": 100,
        }
        payload.update(overrides)
        return SourceConfig.model_validate(payload)

    return factory


@pytest.mark.asyncio
async def test_llms_txt_discovers_pages_titles_and_slugs(
    fixtures_dir: Path,
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    text = (fixtures_dir / "astral_llms.txt").read_text(encoding="utf-8")
    source = make_source(
        include_prefixes=[
            "https://docs.astral.sh/uv/",
            "https://docs.astral.sh/uv/foo_(bar)/",
        ],
        exclude_prefixes=["https://docs.astral.sh/uv/rules/"],
        exclude_regex=r"/skip-me\.md$",
        min_pages=5,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == LLMS_URL
        return _response(text, "text/markdown")

    async with _client(settings, handler) as client:
        pages = await discover(source, settings, client)

    assert [(page.slug, page.discovered_title) for page in pages] == [
        ("getting-started--installation", "Getting Started"),
        ("reference--cli", "CLI Reference"),
        ("guides--style", "Bold and italic"),
        ("page", "Parenthesized"),
        ("getting-started--next-steps", "Relative"),
    ]
    assert [page.url for page in pages] == [
        "https://docs.astral.sh/uv/getting-started/installation.md",
        "https://docs.astral.sh/uv/reference/cli.md",
        "https://docs.astral.sh/uv/guides/style.md",
        "https://docs.astral.sh/uv/foo_(bar)/page.md",
        "https://docs.astral.sh/uv/getting-started/next-steps.md",
    ]


def test_llms_txt_scanner_balances_parentheses_and_rejects_whitespace() -> None:
    assert _scan_markdown_links("- [Nested](https://docs.astral.sh/uv/a_(b_(c)).md) trailing") == [
        ("Nested", "https://docs.astral.sh/uv/a_(b_(c)).md")
    ]
    assert _scan_markdown_links("- [Bad](https://docs.astral.sh/uv/a b.md)") == []
    assert _scan_markdown_links("- ![Image](https://docs.astral.sh/uv/a.png)") == []


@pytest.mark.asyncio
async def test_sitemap_urlset_filters_localized_urls(
    fixtures_dir: Path,
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    text = (fixtures_dir / "opencode_sitemap.xml").read_text(encoding="utf-8")
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        exclude_prefixes=[
            "https://opencode.ai/docs/de/",
            "https://opencode.ai/docs/zh-cn/",
        ],
        format="html",
        content_selector="article",
        min_pages=2,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == SITEMAP_URL
        return _response(text, "application/xml")

    async with _client(settings, handler) as client:
        pages = await discover(source, settings, client)

    assert [(page.url, page.slug) for page in pages] == [
        ("https://opencode.ai/docs/", "index"),
        ("https://opencode.ai/docs/getting-started", "getting-started"),
    ]


@pytest.mark.asyncio
async def test_sitemapindex_fetches_child_urlsets(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    root = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"<sitemap><loc>{SITEMAP_URL.replace('sitemap.xml', 'sitemap-1.xml')}</loc></sitemap>"
        f"<sitemap><loc>{SITEMAP_URL.replace('sitemap.xml', 'sitemap-2.xml')}</loc></sitemap>"
        "</sitemapindex>"
    )
    child_one = (
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://opencode.ai/docs/one</loc></url>"
        "</urlset>"
    )
    child_two = (
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://opencode.ai/docs/two</loc></url>"
        "</urlset>"
    )
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=2,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/docs/sitemap-1.xml":
            return _response(child_one, "application/xml")
        if path == "/docs/sitemap-2.xml":
            return _response(child_two, "application/xml")
        return _response(root, "application/xml")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        pages = await discover(source, settings, client)

    assert [page.slug for page in pages] == ["one", "two"]
    assert [request.url.path for request in recorder.requests] == [
        "/docs/sitemap.xml",
        "/docs/sitemap-1.xml",
        "/docs/sitemap-2.xml",
    ]


@pytest.mark.asyncio
async def test_sitemapindex_rejects_more_than_32_children(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    children = "".join(
        f"<sitemap><loc>{SITEMAP_URL.replace('sitemap.xml', f'sitemap-{index}.xml')}</loc>"
        "</sitemap>"
        for index in range(33)
    )
    root = f"<sitemapindex>{children}</sitemapindex>"
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=1,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(root, "application/xml")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_sitemapindex_rejects_nested_sitemapindex(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    child_url = SITEMAP_URL.replace("sitemap.xml", "sitemap-1.xml")
    root = f"<sitemapindex><sitemap><loc>{child_url}</loc></sitemap></sitemapindex>"
    child = f"<sitemapindex><sitemap><loc>{child_url}</loc></sitemap></sitemapindex>"
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=1,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(request: httpx.Request) -> httpx.Response:
        body = child if request.url.path.endswith("sitemap-1.xml") else root
        return _response(body, "application/xml")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        '<!DOCTYPE urlset SYSTEM "sitemap.dtd"><urlset></urlset>',
        '<!ENTITY example "value"><urlset></urlset>',
    ],
)
async def test_sitemap_rejects_doctype_and_entity(
    body: str,
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=1,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(body, "application/xml")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_sitemap_rejects_unexpected_root(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=1,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response("<unexpected></unexpected>", "application/xml")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_sitemap_child_url_must_be_allowlisted(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    child_url = "https://evil.example/sitemap.xml"
    root = f"<sitemapindex><sitemap><loc>{child_url}</loc></sitemap></sitemapindex>"
    source = make_source(
        name="opencode",
        discovery="sitemap",
        entry_url=SITEMAP_URL,
        include_prefixes=["https://opencode.ai/docs/"],
        format="html",
        content_selector="article",
        min_pages=1,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["opencode.ai"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(root, "application/xml")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_seed_links_scopes_to_entry_host_and_cleans_titles(
    fixtures_dir: Path,
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    text = (fixtures_dir / "helix_toc.html").read_text(encoding="utf-8")
    source = make_source(
        name="helix",
        discovery="seed_links",
        entry_url=HELIX_TOC_URL,
        include_prefixes=["https://docs.helix-editor.com/"],
        exclude_prefixes=[HELIX_TOC_URL],
        link_selector="ol.chapter a",
        format="html",
        content_selector="main",
        min_pages=3,
        max_pages=10,
    )
    settings = make_settings(allowed_hosts=["docs.helix-editor.com"])

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == HELIX_TOC_URL
        return _response(text, "text/html")

    async with _client(settings, handler) as client:
        pages = await discover(source, settings, client)

    assert [(page.slug, page.discovered_title) for page in pages] == [
        ("chapter_1", "Chapter 1"),
        ("chapter_2", "Chapter 2"),
        ("chapter_3", "Chapter 3"),
    ]
    assert all(page.url.startswith("https://docs.helix-editor.com/") for page in pages)


@pytest.mark.parametrize(
    ("url", "prefixes", "expected"),
    [
        (
            "https://docs.astral.sh/uv/getting-started/installation.md",
            ("https://docs.astral.sh/uv/",),
            "getting-started--installation",
        ),
        ("https://docs.astral.sh/uv/guide/index.md", ("https://docs.astral.sh/uv/",), "guide"),
        ("https://docs.astral.sh/uv/index.md", ("https://docs.astral.sh/uv/",), "index"),
        ("https://docs.astral.sh/uv/", ("https://docs.astral.sh/uv/",), "index"),
        ("https://docs.astral.sh/uv/foo.html", ("https://docs.astral.sh/uv/",), "foo"),
        ("https://docs.astral.sh/uv/foo.htm", ("https://docs.astral.sh/uv/",), "foo"),
        ("https://docs.astral.sh/uv/a%2Fb.md", ("https://docs.astral.sh/uv/",), "a--b"),
        ("https://docs.astral.sh/uv/UPPER/Case.md", ("https://docs.astral.sh/uv/",), "upper--case"),
        (
            "https://docs.astral.sh/uv/foo_(bar)/page.md",
            ("https://docs.astral.sh/uv/", "https://docs.astral.sh/uv/foo_(bar)/"),
            "page",
        ),
    ],
)
def test_derive_slug_accepts_valid_paths(
    url: str,
    prefixes: tuple[str, ...],
    expected: str,
) -> None:
    assert derive_slug(url, prefixes) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://docs.astral.sh/uv/a//b.md",
        "https://docs.astral.sh/uv/a/./b.md",
        "https://docs.astral.sh/uv/a/../b.md",
        "https://docs.astral.sh/uv/a%2F%2Fb.md",
        "https://docs.astral.sh/uv/a%2F..%2Fb.md",
        "https://docs.astral.sh/uv/.hidden.md",
        "https://docs.astral.sh/uv/-leading.md",
        "https://docs.astral.sh/uv/space here.md",
        "https://docs.astral.sh/uv/a%00b.md",
        "https://docs.astral.sh/uv/a%5Cb.md",
        "https://docs.astral.sh/uv/a%FFb.md",
        f"https://docs.astral.sh/uv/{'a' * 201}.md",
    ],
)
def test_derive_slug_rejects_invalid_paths(url: str) -> None:
    with pytest.raises(DiscoveryError) as exc_info:
        derive_slug(url, ("https://docs.astral.sh/uv/",))
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


def test_derive_slug_requires_matching_prefix() -> None:
    with pytest.raises(DiscoveryError) as exc_info:
        derive_slug("https://other.example/page.md", ("https://docs.astral.sh/uv/",))
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_discovery_rejects_slug_collision(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    text = _llms_text(
        "https://docs.astral.sh/uv/a/b.md",
        "https://docs.astral.sh/uv/a--b.md",
    )
    source = make_source(min_pages=1, max_pages=10)
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(text, "text/markdown")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_discovery_zero_candidates_returns_empty_batch(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    source = make_source(min_pages=1, max_pages=10)
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response("# No links here\n", "text/markdown")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_EMPTY_BATCH


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        (1, 2, 10),
        (3, 1, 2),
    ],
)
async def test_discovery_enforces_page_bounds(
    case: tuple[int, int, int],
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    count, min_pages, max_pages = case
    urls = tuple(f"https://docs.astral.sh/uv/page-{index}.md" for index in range(count))
    source = make_source(min_pages=min_pages, max_pages=max_pages)
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(_llms_text(*urls), "text/markdown")

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_discovery_accepts_exact_bounds(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    urls = (
        "https://docs.astral.sh/uv/page-1.md",
        "https://docs.astral.sh/uv/page-2.md",
    )
    source = make_source(min_pages=2, max_pages=2)
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(_llms_text(*urls), "text/markdown")

    async with _client(settings, handler) as client:
        pages = await discover(source, settings, client)

    assert [page.slug for page in pages] == ["page-1", "page-2"]


@pytest.mark.asyncio
async def test_discovery_boundary_error_maps_to_schema_error(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    source = make_source(include_prefixes=["https://evil.example/"])
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return _response(
            _llms_text("https://evil.example/page.md"),
            "text/markdown",
        )

    async with _client(settings, handler) as client:
        with pytest.raises(DiscoveryError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_discovery_http_error_propagates(
    make_settings: SettingsFactory,
    make_source: SourceFactory,
) -> None:
    source = make_source()
    settings = make_settings(allowed_hosts=["docs.astral.sh"])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async with _client(settings, handler) as client:
        with pytest.raises(HttpError) as exc_info:
            await discover(source, settings, client)

    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
