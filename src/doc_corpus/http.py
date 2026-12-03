"""Validated asynchronous HTTP ingress with conditional caching support."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal, Self
from urllib.parse import urljoin

import httpx

from doc_corpus.boundary import BoundaryError, validate_https_url
from doc_corpus.config import SettingsConfig
from doc_corpus.exit_codes import EXIT_SCHEMA_ERROR, EXIT_UNAVAILABLE

DiscoveryKind = Literal["llms_txt", "sitemap", "seed_links"]
PageFormat = Literal["markdown", "html"]
_MediaKind = DiscoveryKind | PageFormat

_MAX_ATTEMPTS = 3
_MAX_REDIRECTS = 3
_BACKOFFS = (0.5, 1.0)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RETRYABLE_STATUSES = frozenset({429, 503})
_TRANSIENT_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)
_BINARY_PREFIXES = (
    b"%PDF-",
    b"\x89PNG",
    b"GIF8",
    b"\xff\xd8\xff",
    b"PK\x03\x04",
    b"\x1f\x8b",
)
_MEDIA_TYPES: dict[_MediaKind, frozenset[str]] = {
    "llms_txt": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    "markdown": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    "seed_links": frozenset({"text/html", "application/xhtml+xml"}),
    "html": frozenset({"text/html", "application/xhtml+xml"}),
    "sitemap": frozenset({"application/xml", "text/xml", "application/xhtml+xml", "text/plain"}),
}


class HttpError(Exception):
    """An HTTP ingress failure carrying its canonical process exit code."""

    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class CachedPage:
    """Prior SQLite cache metadata supplied by the sync caller."""

    etag: str | None
    last_modified: str | None
    local_path: str | None


@dataclass(frozen=True, slots=True)
class FetchResult:
    """A decoded HTTP result; ``body`` is ``None`` only for ``304`` responses."""

    status_code: int
    body: str | None
    etag: str | None
    last_modified: str | None

    @property
    def not_modified(self) -> bool:
        """Return whether upstream confirmed the cached representation."""
        return self.status_code == 304


@dataclass(frozen=True, slots=True)
class _Hop:
    status_code: int
    headers: httpx.Headers
    body: str | None = None


class AsyncHttpClient:
    """Offline-testable asynchronous client with validated redirects and retries."""

    def __init__(
        self,
        settings: SettingsConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(settings.timeout_seconds),
            headers={"User-Agent": settings.user_agent},
            transport=transport,
        )
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._pace_locks: dict[str, asyncio.Lock] = {}
        self._next_start: dict[str, float] = {}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx client."""
        await self._client.aclose()

    async def fetch_discovery(self, url: str, *, discovery: DiscoveryKind) -> FetchResult:
        """Fetch an unconditional discovery document for one discovery engine."""
        return await self._fetch(
            url,
            media_types=_MEDIA_TYPES[discovery],
            cached=None,
            corpus_dir=None,
        )

    async def fetch_page(
        self,
        url: str,
        *,
        page_format: PageFormat,
        cached: CachedPage | None,
        corpus_dir: Path,
    ) -> FetchResult:
        """Fetch a page, conditionally only when the cached local file still exists."""
        return await self._fetch(
            url,
            media_types=_MEDIA_TYPES[page_format],
            cached=cached,
            corpus_dir=corpus_dir,
        )

    async def _fetch(
        self,
        url: str,
        *,
        media_types: frozenset[str],
        cached: CachedPage | None,
        corpus_dir: Path | None,
    ) -> FetchResult:
        conditional = self._conditional_headers(cached, corpus_dir)
        current_url = url
        redirects = 0
        while True:
            host = self._validate(current_url)
            hop = await self._send_with_retries(
                current_url,
                host,
                conditional=conditional,
                media_types=media_types,
            )
            if hop.status_code == 304:
                return self._not_modified(hop, cached, conditional)
            if hop.status_code in _REDIRECT_STATUSES:
                if redirects >= _MAX_REDIRECTS:
                    raise HttpError("maximum redirect hops exceeded", exit_code=EXIT_UNAVAILABLE)
                location = (hop.headers.get("location") or "").strip()
                if not location:
                    raise HttpError(
                        "redirect response is missing Location",
                        exit_code=EXIT_UNAVAILABLE,
                    )
                redirects += 1
                current_url = urljoin(current_url, location)
                continue
            if 300 <= hop.status_code < 400:
                raise HttpError(
                    f"unexpected redirect status {hop.status_code}",
                    exit_code=EXIT_UNAVAILABLE,
                )
            if hop.status_code != 200:
                raise HttpError(
                    f"unexpected HTTP status {hop.status_code}",
                    exit_code=EXIT_UNAVAILABLE,
                )
            return FetchResult(
                status_code=200,
                body=hop.body,
                etag=hop.headers.get("etag"),
                last_modified=hop.headers.get("last-modified"),
            )

    def _conditional_headers(
        self, cached: CachedPage | None, corpus_dir: Path | None
    ) -> dict[str, str]:
        if cached is None or cached.local_path is None or corpus_dir is None:
            return {}
        if not (corpus_dir / cached.local_path).is_file():
            return {}
        headers: dict[str, str] = {}
        if cached.etag:
            headers["If-None-Match"] = cached.etag
        if cached.last_modified:
            headers["If-Modified-Since"] = cached.last_modified
        return headers

    @staticmethod
    def _not_modified(
        hop: _Hop,
        cached: CachedPage | None,
        conditional: Mapping[str, str],
    ) -> FetchResult:
        if not conditional or cached is None:
            raise HttpError("unexpected 304 Not Modified", exit_code=EXIT_UNAVAILABLE)
        return FetchResult(
            status_code=304,
            body=None,
            etag=hop.headers.get("etag") or cached.etag,
            last_modified=hop.headers.get("last-modified") or cached.last_modified,
        )

    def _validate(self, url: str) -> str:
        try:
            return validate_https_url(url, allowed_hosts=self._settings.allowed_hosts)
        except BoundaryError as exc:
            raise HttpError(str(exc), exit_code=EXIT_SCHEMA_ERROR) from exc

    async def _send_with_retries(
        self,
        url: str,
        host: str,
        *,
        conditional: Mapping[str, str],
        media_types: frozenset[str],
    ) -> _Hop:
        for attempt in range(_MAX_ATTEMPTS):
            await self._throttle(host)
            try:
                hop = await self._attempt(
                    url,
                    host,
                    conditional=conditional,
                    media_types=media_types,
                )
            except _TRANSIENT_ERRORS as exc:
                if attempt == _MAX_ATTEMPTS - 1:
                    raise HttpError(
                        "transient transport failure", exit_code=EXIT_UNAVAILABLE
                    ) from exc
                await asyncio.sleep(_BACKOFFS[attempt])
                continue
            except httpx.HTTPError as exc:
                raise HttpError("transport failure", exit_code=EXIT_UNAVAILABLE) from exc
            if hop.status_code not in _RETRYABLE_STATUSES:
                return hop
            if attempt == _MAX_ATTEMPTS - 1:
                raise HttpError(f"HTTP {hop.status_code} after retries", exit_code=EXIT_UNAVAILABLE)
            await asyncio.sleep(self._retry_delay(hop, attempt))
        raise HttpError("HTTP retry loop exhausted", exit_code=EXIT_UNAVAILABLE)

    async def _attempt(
        self,
        url: str,
        host: str,
        *,
        conditional: Mapping[str, str],
        media_types: frozenset[str],
    ) -> _Hop:
        async with self._semaphore_for(host):
            request = self._client.build_request("GET", url, headers=conditional)
            response = await self._client.send(request, stream=True)
            try:
                body = (
                    await self._read_body(response, media_types)
                    if response.status_code == 200
                    else None
                )
                return _Hop(response.status_code, response.headers, body)
            finally:
                await response.aclose()

    async def _read_body(self, response: httpx.Response, media_types: frozenset[str]) -> str:
        declared = _declared_length(response.headers.get("content-length"))
        if declared is not None and declared > self._settings.max_response_bytes:
            raise HttpError("declared response size exceeds limit", exit_code=EXIT_UNAVAILABLE)

        buffer = bytearray()
        async for chunk in response.aiter_bytes():
            buffer.extend(chunk)
            if len(buffer) > self._settings.max_response_bytes:
                raise HttpError("streamed response size exceeds limit", exit_code=EXIT_UNAVAILABLE)

        payload = bytes(buffer)
        if b"\x00" in payload:
            raise HttpError("response contains NUL bytes", exit_code=EXIT_SCHEMA_ERROR)
        if payload.startswith(_BINARY_PREFIXES):
            raise HttpError("response starts with binary magic bytes", exit_code=EXIT_SCHEMA_ERROR)
        content_type = response.headers.get("content-type")
        if content_type is None or _media_essence(content_type) not in media_types:
            raise HttpError("response media type is not allowed", exit_code=EXIT_SCHEMA_ERROR)
        try:
            text = payload.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise HttpError("response is not valid UTF-8", exit_code=EXIT_SCHEMA_ERROR) from exc
        return text.removeprefix("\ufeff")

    def _retry_delay(self, hop: _Hop, attempt: int) -> float:
        raw = hop.headers.get("retry-after")
        if raw is None:
            return _BACKOFFS[attempt]
        try:
            value = float(raw)
        except ValueError as exc:
            raise HttpError("invalid Retry-After header", exit_code=EXIT_UNAVAILABLE) from exc
        if not 0.0 <= value <= 10.0:
            raise HttpError("Retry-After is outside the allowed range", exit_code=EXIT_UNAVAILABLE)
        return max(value, self._settings.min_interval_seconds)

    async def _throttle(self, host: str) -> None:
        lock = self._pace_lock_for(host)
        async with lock:
            now = time.monotonic()
            next_start = self._next_start.get(host)
            if next_start is not None:
                delay = next_start - now
                if delay > 0:
                    await asyncio.sleep(delay)
                    now = time.monotonic()
            self._next_start[host] = now + self._settings.min_interval_seconds

    def _pace_lock_for(self, host: str) -> asyncio.Lock:
        lock = self._pace_locks.get(host)
        if lock is None:
            lock = asyncio.Lock()
            self._pace_locks[host] = lock
        return lock

    def _semaphore_for(self, host: str) -> asyncio.Semaphore:
        semaphore = self._semaphores.get(host)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._settings.max_concurrency_per_host)
            self._semaphores[host] = semaphore
        return semaphore


def _declared_length(value: str | None) -> int | None:
    if value is None or not value.strip().isdigit():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _media_essence(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()


__all__ = ["AsyncHttpClient", "CachedPage", "FetchResult", "HttpError"]
