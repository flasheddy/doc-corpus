"""Offline contract tests for asynchronous HTTP ingress and caching."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest
from conftest import RequestRecorder

from doc_corpus import http as http_module
from doc_corpus.boundary import BoundaryError
from doc_corpus.config import SettingsConfig
from doc_corpus.exit_codes import EXIT_SCHEMA_ERROR, EXIT_UNAVAILABLE
from doc_corpus.http import (
    AsyncHttpClient,
    CachedPage,
    DiscoveryKind,
    FetchResult,
    HttpError,
    PageFormat,
)

SettingsFactory = Callable[..., SettingsConfig]

URL = "https://docs.astral.sh/uv/llms.txt"
NEXT_URL = "https://docs.astral.sh/uv/next.txt"
PAGE_URL = "https://docs.astral.sh/uv/page.md"
HTML_URL = "https://docs.astral.sh/uv/page.html"
SITEMAP_URL = "https://opencode.ai/docs/sitemap.xml"
SECOND_HOST_URL = "https://opencode.ai/docs/llms.txt"
_LAST_MODIFIED = "Wed, 02 Dec 2026 12:00:00 GMT"
_REAL_SLEEP = asyncio.sleep


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.pulled = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.pulled += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class _ExplodingStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        raise AssertionError("response body must not be read")

    async def aclose(self) -> None:
        self.closed = True


class _FailingStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"partial"
        raise httpx.ReadError("stream failed")

    async def aclose(self) -> None:
        self.closed = True


class _FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay
        await _REAL_SLEEP(0)


def _ok(body: bytes = b"ok", *, content_type: str = "text/plain") -> httpx.Response:
    return httpx.Response(200, headers={"Content-Type": content_type}, content=body)


def _redirect(status: int, location: str) -> httpx.Response:
    return httpx.Response(status, headers={"Location": location})


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    now = 100.0

    def monotonic() -> float:
        nonlocal now
        return now

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        recorded.append(delay)
        now += delay
        await _REAL_SLEEP(0)

    monkeypatch.setattr(http_module.time, "monotonic", monotonic)
    monkeypatch.setattr(http_module.asyncio, "sleep", fake_sleep)
    return recorded


@pytest.mark.asyncio
async def test_client_uses_locked_transport_configuration(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(user_agent="agent/1.0")
    recorder = RequestRecorder(lambda _: _ok())
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        inner = client._client
        assert inner.trust_env is False
        assert inner.follow_redirects is False
        assert inner.timeout == httpx.Timeout(settings.timeout_seconds)
        assert inner.headers["user-agent"] == "agent/1.0"
        await client.fetch_discovery(URL, discovery="llms_txt")
    assert recorder.requests[0].headers["user-agent"] == "agent/1.0"
    assert inner.is_closed


@pytest.mark.parametrize(
    "url",
    [
        "http://docs.astral.sh/uv/llms.txt",
        "https://example.com/llms.txt",
        "https://127.0.0.1/llms.txt",
    ],
)
@pytest.mark.asyncio
async def test_outbound_urls_are_validated_before_sending(
    make_settings: SettingsFactory, url: str
) -> None:
    recorder = RequestRecorder(lambda _: _ok())
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(url, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR
    assert isinstance(exc_info.value.__cause__, BoundaryError)
    assert recorder.requests == []


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.asyncio
async def test_redirect_statuses_are_followed(make_settings: SettingsFactory, status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == URL:
            return _redirect(status, NEXT_URL)
        return _ok(b"final")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.status_code == 200
    assert result.body == "final"
    assert [str(request.url) for request in recorder.requests] == [URL, NEXT_URL]


@pytest.mark.asyncio
async def test_redirect_response_stream_is_closed(make_settings: SettingsFactory) -> None:
    stream = _ChunkStream([b"redirect body"])

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == URL:
            return httpx.Response(302, headers={"Location": NEXT_URL}, stream=stream)
        return _ok(b"final")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "final"
    assert stream.pulled == 0
    assert stream.closed is True


@pytest.mark.asyncio
async def test_three_redirect_hops_are_allowed(make_settings: SettingsFactory) -> None:
    chain = [
        URL,
        "https://docs.astral.sh/step-1",
        "https://docs.astral.sh/step-2",
        "https://docs.astral.sh/step-3",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        index = chain.index(str(request.url))
        if index < len(chain) - 1:
            return _redirect(301, chain[index + 1])
        return _ok(b"final")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "final"
    assert [str(request.url) for request in recorder.requests] == chain


@pytest.mark.asyncio
async def test_fourth_redirect_hop_is_rejected(make_settings: SettingsFactory) -> None:
    chain = [
        URL,
        "https://docs.astral.sh/step-1",
        "https://docs.astral.sh/step-2",
        "https://docs.astral.sh/step-3",
        "https://docs.astral.sh/step-4",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        index = chain.index(str(request.url))
        return _redirect(301, chain[index + 1])

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 4


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.asyncio
async def test_redirect_without_location_is_rejected(
    make_settings: SettingsFactory, status: int
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(status))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_whitespace_only_location_is_rejected(
    make_settings: SettingsFactory,
) -> None:
    recorder = RequestRecorder(lambda _: _redirect(302, "   "))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("status", [300, 305, 306])
@pytest.mark.asyncio
async def test_unexpected_3xx_status_is_rejected(
    make_settings: SettingsFactory, status: int
) -> None:
    recorder = RequestRecorder(lambda _: _redirect(status, NEXT_URL))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_unexpected_304_on_discovery_is_rejected(
    make_settings: SettingsFactory,
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(304))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1
    assert "if-none-match" not in recorder.requests[0].headers
    assert "if-modified-since" not in recorder.requests[0].headers


@pytest.mark.parametrize(
    "location",
    [
        "http://docs.astral.sh/next",
        "https://example.com/next",
        "https://127.0.0.1/next",
        "https://user:pass@docs.astral.sh/next",
    ],
)
@pytest.mark.asyncio
async def test_invalid_redirect_targets_fail_closed(
    make_settings: SettingsFactory, location: str
) -> None:
    recorder = RequestRecorder(lambda _: _redirect(302, location))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR
    assert isinstance(exc_info.value.__cause__, BoundaryError)
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_relative_redirect_location_is_resolved(
    make_settings: SettingsFactory,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == URL:
            return _redirect(302, "/uv/relative.txt")
        return _ok(b"relative")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "relative"
    assert str(recorder.requests[-1].url) == "https://docs.astral.sh/uv/relative.txt"


@pytest.mark.asyncio
async def test_per_host_semaphore_serializes_same_host(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(max_concurrency_per_host=1)
    active = 0
    max_active = 0
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active
        requests.append(request)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return _ok()

    transport = httpx.MockTransport(handler)
    async with AsyncHttpClient(settings, transport=transport) as client:
        await asyncio.gather(
            client.fetch_discovery(URL, discovery="llms_txt"),
            client.fetch_discovery(URL, discovery="llms_txt"),
        )
    assert max_active == 1
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_per_host_semaphore_does_not_block_other_hosts(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(max_concurrency_per_host=1)
    active = 0
    max_active = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return _ok()

    transport = httpx.MockTransport(handler)
    async with AsyncHttpClient(settings, transport=transport) as client:
        await asyncio.gather(
            client.fetch_discovery(URL, discovery="llms_txt"),
            client.fetch_discovery(SECOND_HOST_URL, discovery="llms_txt"),
        )
    assert max_active == 2


@pytest.mark.asyncio
async def test_per_host_pacing_uses_normalized_hostname(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(http_module.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(http_module.asyncio, "sleep", clock.sleep)
    settings = make_settings(min_interval_seconds=0.25)
    recorder = RequestRecorder(lambda _: _ok())
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        await client.fetch_discovery("https://DOCS.ASTRAL.SH/uv/llms.txt", discovery="llms_txt")
        await client.fetch_discovery(URL, discovery="llms_txt")
    assert clock.sleeps == [0.25]
    assert len(recorder.requests) == 2


@pytest.mark.asyncio
async def test_per_host_pacing_does_not_cross_hosts(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(http_module.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(http_module.asyncio, "sleep", clock.sleep)
    settings = make_settings(min_interval_seconds=0.25)
    recorder = RequestRecorder(lambda _: _ok())
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        await client.fetch_discovery(URL, discovery="llms_txt")
        await client.fetch_discovery(SECOND_HOST_URL, discovery="llms_txt")
    assert clock.sleeps == []
    assert len(recorder.requests) == 2


@pytest.mark.asyncio
async def test_declared_content_length_over_cap_aborts_before_reading(
    make_settings: SettingsFactory,
) -> None:
    stream = _ExplodingStream()
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/plain", "Content-Length": "1025"},
        stream=stream,
    )
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert stream.closed is True


@pytest.mark.asyncio
async def test_declared_content_length_equal_to_cap_is_accepted(
    make_settings: SettingsFactory,
) -> None:
    stream = _ChunkStream([b"a" * 1024])
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/plain", "Content-Length": "1024"},
        stream=stream,
    )
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body is not None
    assert len(result.body.encode("utf-8")) == 1024


@pytest.mark.parametrize("content_length", ["unknown", "12.5", "-1", ""])
@pytest.mark.asyncio
async def test_non_numeric_content_length_falls_through_to_stream_cap(
    make_settings: SettingsFactory, content_length: str
) -> None:
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/plain", "Content-Length": content_length},
        content=b"hello",
    )
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "hello"


@pytest.mark.asyncio
async def test_non_numeric_content_length_over_cap_is_rejected(
    make_settings: SettingsFactory,
) -> None:
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/plain", "Content-Length": "unknown"},
        content=b"a" * 1025,
    )
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE


@pytest.mark.asyncio
async def test_streamed_content_length_equal_to_cap_is_accepted(
    make_settings: SettingsFactory,
) -> None:
    stream = _ChunkStream([b"a" * 512, b"b" * 512])
    response = httpx.Response(200, headers={"Content-Type": "text/plain"}, stream=stream)
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body is not None
    assert len(result.body.encode("utf-8")) == 1024
    assert stream.pulled == 2


@pytest.mark.asyncio
async def test_streamed_content_length_over_cap_aborts_immediately(
    make_settings: SettingsFactory,
) -> None:
    stream = _ChunkStream([b"a" * 600, b"b" * 600, b"sentinel"])
    response = httpx.Response(200, headers={"Content-Type": "text/plain"}, stream=stream)
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(
        make_settings(max_response_bytes=1024), transport=recorder.transport
    ) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert stream.pulled == 2
    assert stream.closed is True


@pytest.mark.asyncio
async def test_nul_bytes_are_rejected(make_settings: SettingsFactory) -> None:
    recorder = RequestRecorder(lambda _: _ok(b"safe\x00binary"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.parametrize(
    "prefix",
    [b"%PDF-", b"\x89PNG", b"GIF8", b"\xff\xd8\xff", b"PK\x03\x04", b"\x1f\x8b"],
)
@pytest.mark.asyncio
async def test_binary_magic_bytes_are_rejected(
    make_settings: SettingsFactory, prefix: bytes
) -> None:
    recorder = RequestRecorder(lambda _: _ok(prefix + b"payload"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.parametrize(
    "content_type",
    [
        "text/markdown",
        "text/x-markdown",
        "text/plain",
        "TEXT/PLAIN; charset=utf-8",
    ],
)
@pytest.mark.asyncio
async def test_llms_txt_and_markdown_media_types_are_accepted(
    make_settings: SettingsFactory, tmp_path: Path, content_type: str
) -> None:
    recorder = RequestRecorder(lambda _: _ok(content_type=content_type))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        discovery = await client.fetch_discovery(URL, discovery="llms_txt")
        page = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=None,
            corpus_dir=tmp_path,
        )
    assert discovery.status_code == 200
    assert page.status_code == 200


@pytest.mark.parametrize(
    "content_type",
    ["text/html", "application/xhtml+xml", "TEXT/HTML; charset=utf-8"],
)
@pytest.mark.asyncio
async def test_seed_links_and_html_media_types_are_accepted(
    make_settings: SettingsFactory, tmp_path: Path, content_type: str
) -> None:
    recorder = RequestRecorder(lambda _: _ok(content_type=content_type))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        discovery = await client.fetch_discovery(URL, discovery="seed_links")
        page = await client.fetch_page(
            HTML_URL,
            page_format="html",
            cached=None,
            corpus_dir=tmp_path,
        )
    assert discovery.status_code == 200
    assert page.status_code == 200


@pytest.mark.parametrize(
    "content_type",
    [
        "application/xml",
        "text/xml",
        "application/xhtml+xml",
        "text/plain",
        "application/xml; charset=utf-8",
    ],
)
@pytest.mark.asyncio
async def test_sitemap_media_types_do_not_require_charset(
    make_settings: SettingsFactory, content_type: str
) -> None:
    recorder = RequestRecorder(lambda _: _ok(content_type=content_type))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(SITEMAP_URL, discovery="sitemap")
    assert result.status_code == 200


@pytest.mark.parametrize(
    ("discovery", "content_type"),
    [
        ("llms_txt", "text/html"),
        ("seed_links", "text/plain"),
        ("sitemap", "application/json"),
    ],
)
@pytest.mark.asyncio
async def test_discovery_media_type_mismatches_are_rejected(
    make_settings: SettingsFactory, discovery: DiscoveryKind, content_type: str
) -> None:
    recorder = RequestRecorder(lambda _: _ok(content_type=content_type))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery=discovery)
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.parametrize(
    ("page_format", "content_type"),
    [("markdown", "text/html"), ("html", "text/plain")],
)
@pytest.mark.asyncio
async def test_page_media_type_mismatches_are_rejected(
    make_settings: SettingsFactory,
    tmp_path: Path,
    *,
    page_format: PageFormat,
    content_type: str,
) -> None:
    recorder = RequestRecorder(lambda _: _ok(content_type=content_type))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_page(
                PAGE_URL,
                page_format=page_format,
                cached=None,
                corpus_dir=tmp_path,
            )
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_missing_media_type_is_rejected(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(200, content=b"ok"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as discovery_error:
            await client.fetch_discovery(URL, discovery="llms_txt")
        with pytest.raises(HttpError) as page_error:
            await client.fetch_page(
                PAGE_URL,
                page_format="markdown",
                cached=None,
                corpus_dir=tmp_path,
            )
    assert discovery_error.value.exit_code == EXIT_SCHEMA_ERROR
    assert page_error.value.exit_code == EXIT_SCHEMA_ERROR


@pytest.mark.asyncio
async def test_invalid_utf8_is_rejected(make_settings: SettingsFactory) -> None:
    stream = _ChunkStream([b"\xff\xfe"])
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/plain"},
        stream=stream,
    )
    recorder = RequestRecorder(lambda _: response)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_SCHEMA_ERROR
    assert stream.closed is True


@pytest.mark.asyncio
async def test_leading_utf8_bom_is_stripped(make_settings: SettingsFactory) -> None:
    recorder = RequestRecorder(lambda _: _ok(b"\xef\xbb\xbfhello"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "hello"


@pytest.mark.asyncio
async def test_conditional_page_sends_cached_validators(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    corpus_dir = tmp_path / "corpus"
    local_path = corpus_dir / "uv" / "page.md"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("old", encoding="utf-8")
    cached = CachedPage(
        etag='W/"v1"',
        last_modified=_LAST_MODIFIED,
        local_path="uv/page.md",
    )
    recorder = RequestRecorder(lambda _: _ok(b"new"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=corpus_dir,
        )
    request = recorder.requests[0]
    assert request.headers["if-none-match"] == 'W/"v1"'
    assert request.headers["if-modified-since"] == _LAST_MODIFIED
    assert result.body == "new"


@pytest.mark.parametrize(
    ("etag", "last_modified", "expected_header", "expected_value"),
    [
        ('W/"v1"', "", "if-none-match", 'W/"v1"'),
        ("", _LAST_MODIFIED, "if-modified-since", _LAST_MODIFIED),
    ],
)
@pytest.mark.asyncio
async def test_single_cached_validator_is_sent_independently(
    make_settings: SettingsFactory,
    tmp_path: Path,
    *,
    etag: str,
    last_modified: str,
    expected_header: str,
    expected_value: str,
) -> None:
    corpus_dir = tmp_path / "corpus"
    local_path = corpus_dir / "uv" / "page.md"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("old body", encoding="utf-8")
    cached = CachedPage(etag=etag, last_modified=last_modified, local_path="uv/page.md")
    recorder = RequestRecorder(lambda _: _ok(b"new"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=corpus_dir,
        )
    request = recorder.requests[0]
    assert request.headers[expected_header] == expected_value
    other_header = "if-modified-since" if expected_header == "if-none-match" else "if-none-match"
    assert other_header not in request.headers


@pytest.mark.asyncio
async def test_headerless_304_preserves_weak_etag_and_leaves_file_untouched(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    corpus_dir = tmp_path / "corpus"
    local_path = corpus_dir / "uv" / "page.md"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("old body", encoding="utf-8")
    cached = CachedPage(
        etag='W/"v1"',
        last_modified=_LAST_MODIFIED,
        local_path="uv/page.md",
    )
    stream = _ChunkStream([b"must not be read"])
    recorder = RequestRecorder(lambda _: httpx.Response(304, stream=stream))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=corpus_dir,
        )
    assert isinstance(result, FetchResult)
    assert result.not_modified is True
    assert result.status_code == 304
    assert result.body is None
    assert result.etag == 'W/"v1"'
    assert result.last_modified == _LAST_MODIFIED
    assert local_path.read_text(encoding="utf-8") == "old body"
    assert stream.pulled == 0
    assert stream.closed is True


@pytest.mark.asyncio
async def test_304_response_validators_take_precedence(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    corpus_dir = tmp_path / "corpus"
    local_path = corpus_dir / "uv" / "page.md"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("old body", encoding="utf-8")
    cached = CachedPage(
        etag='W/"v1"',
        last_modified=_LAST_MODIFIED,
        local_path="uv/page.md",
    )
    new_last_modified = "Thu, 03 Dec 2026 12:00:00 GMT"
    recorder = RequestRecorder(
        lambda _: httpx.Response(
            304,
            headers={"ETag": '"v2"', "Last-Modified": new_last_modified},
        )
    )
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=corpus_dir,
        )
    assert result.etag == '"v2"'
    assert result.last_modified == new_last_modified


@pytest.mark.asyncio
async def test_missing_local_file_forces_unconditional_self_heal(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    corpus_dir = tmp_path / "corpus"
    cached = CachedPage(
        etag='W/"v1"',
        last_modified=_LAST_MODIFIED,
        local_path="uv/page.md",
    )
    recorder = RequestRecorder(lambda _: _ok(b"recovered"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=corpus_dir,
        )
    request = recorder.requests[0]
    assert "if-none-match" not in request.headers
    assert "if-modified-since" not in request.headers
    assert result.body == "recovered"


@pytest.mark.asyncio
async def test_cached_row_without_local_path_is_unconditional(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    cached = CachedPage(etag='W/"v1"', last_modified=_LAST_MODIFIED, local_path=None)
    recorder = RequestRecorder(lambda _: _ok(b"fresh"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=cached,
            corpus_dir=tmp_path,
        )
    request = recorder.requests[0]
    assert "if-none-match" not in request.headers
    assert "if-modified-since" not in request.headers
    assert result.body == "fresh"


@pytest.mark.asyncio
async def test_uncached_page_fetch_sends_no_conditional_headers(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    recorder = RequestRecorder(lambda _: _ok(b"fresh"))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        await client.fetch_page(
            PAGE_URL,
            page_format="markdown",
            cached=None,
            corpus_dir=tmp_path,
        )
    request = recorder.requests[0]
    assert "if-none-match" not in request.headers
    assert "if-modified-since" not in request.headers


@pytest.mark.asyncio
async def test_uncached_page_304_is_rejected(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(304))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_page(
                PAGE_URL,
                page_format="markdown",
                cached=None,
                corpus_dir=tmp_path,
            )
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE


@pytest.mark.asyncio
async def test_empty_validators_are_unconditional_and_304_is_rejected(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    corpus_dir = tmp_path / "corpus"
    local_path = corpus_dir / "uv" / "page.md"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("old body", encoding="utf-8")
    cached = CachedPage(etag="", last_modified="", local_path="uv/page.md")
    recorder = RequestRecorder(lambda _: httpx.Response(304))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_page(
                PAGE_URL,
                page_format="markdown",
                cached=cached,
                corpus_dir=corpus_dir,
            )
    request = recorder.requests[0]
    assert "if-none-match" not in request.headers
    assert "if-modified-since" not in request.headers
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE


@pytest.mark.parametrize(
    "error_type",
    [
        httpx.TimeoutException,
        httpx.ConnectError,
        httpx.ReadError,
        httpx.RemoteProtocolError,
    ],
)
@pytest.mark.asyncio
async def test_transient_transport_errors_are_retried(
    make_settings: SettingsFactory, sleeps: list[float], error_type: type[httpx.HTTPError]
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise error_type("transient")
        return _ok(b"recovered", content_type="text/plain")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "recovered"
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.asyncio
async def test_transient_transport_errors_exhaust_retries(
    make_settings: SettingsFactory, sleeps: list[float]
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("down", request=request)

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.asyncio
async def test_retryable_status_without_retry_after_uses_backoff(
    make_settings: SettingsFactory, sleeps: list[float], status: int
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(status)
        return _ok(b"recovered")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "recovered"
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retryable_status_exhausts_retries(
    make_settings: SettingsFactory, sleeps: list[float]
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retryable_status_response_stream_is_closed_before_retry(
    make_settings: SettingsFactory, sleeps: list[float]
) -> None:
    stream = _ChunkStream([b"retry body"])
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, stream=stream)
        return _ok(b"recovered")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "recovered"
    assert attempts == 2
    assert sleeps == [0.5]
    assert stream.pulled == 0
    assert stream.closed is True


@pytest.mark.parametrize(
    ("status", "retry_after", "expected_sleep"),
    [(429, "2", 2.0), (503, "2", 2.0), (429, "0", 0.25), (429, "10", 10.0)],
)
@pytest.mark.asyncio
async def test_retry_after_within_bounds_is_honored(
    make_settings: SettingsFactory,
    *,
    sleeps: list[float],
    status: int,
    retry_after: str,
    expected_sleep: float,
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(status, headers={"Retry-After": retry_after})
        return _ok(b"recovered")

    recorder = RequestRecorder(handler)
    settings = make_settings(min_interval_seconds=0.25)
    async with AsyncHttpClient(settings, transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "recovered"
    assert attempts == 2
    assert sleeps == [expected_sleep]


@pytest.mark.parametrize(
    "retry_after",
    ["10.5", "11", "later", "Wed, 21 Oct 2015 07:28:00 GMT", "-1"],
)
@pytest.mark.asyncio
async def test_invalid_retry_after_aborts_without_sleeping(
    make_settings: SettingsFactory, sleeps: list[float], retry_after: str
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(429, headers={"Retry-After": retry_after}))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 401, 403, 404, 418, 500, 502, 504])
@pytest.mark.asyncio
async def test_other_http_statuses_fail_without_retry(
    make_settings: SettingsFactory, sleeps: list[float], status: int
) -> None:
    recorder = RequestRecorder(lambda _: httpx.Response(status))
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        with pytest.raises(HttpError) as exc_info:
            await client.fetch_discovery(URL, discovery="llms_txt")
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    assert len(recorder.requests) == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_stream_read_error_is_retried(
    make_settings: SettingsFactory, sleeps: list[float]
) -> None:
    attempts = 0
    first_stream = _FailingStream()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain"},
                stream=first_stream,
            )
        return _ok(b"recovered")

    recorder = RequestRecorder(handler)
    async with AsyncHttpClient(make_settings(), transport=recorder.transport) as client:
        result = await client.fetch_discovery(URL, discovery="llms_txt")
    assert result.body == "recovered"
    assert attempts == 2
    assert sleeps == [0.5]
    assert first_stream.closed is True
