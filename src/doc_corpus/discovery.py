"""Deterministic discovery engines, URL canonicalization, and slug derivation."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

from pydantic import ValidationError
from selectolax.lexbor import LexborHTMLParser

from doc_corpus.boundary import BoundaryError, normalize_host, validate_https_url
from doc_corpus.config import SettingsConfig, SourceConfig
from doc_corpus.exit_codes import EXIT_EMPTY_BATCH, EXIT_SCHEMA_ERROR, EXIT_UNAVAILABLE
from doc_corpus.http import AsyncHttpClient, DiscoveryKind
from doc_corpus.models import DiscoveredPage

_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})\s*$")
_SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_MAX_SITEMAP_CHILDREN = 32
_SUFFIXES = (".md", ".html", ".htm")


class DiscoveryError(Exception):
    """A discovery failure carrying its canonical process exit code."""

    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class _RawCandidate:
    url: str
    discovered_title: str | None = None


async def discover(
    source: SourceConfig,
    settings: SettingsConfig,
    client: AsyncHttpClient,
) -> tuple[DiscoveredPage, ...]:
    """Discover, canonicalize, filter, and validate one source's pages."""
    if source.discovery == "llms_txt":
        raw = await _discover_llms_txt(source, client)
    elif source.discovery == "sitemap":
        raw = await _discover_sitemap(source, settings, client)
    else:
        raw = await _discover_seed_links(source, client)

    selected = _select_candidates(raw, source, settings)
    if not selected:
        raise DiscoveryError(
            f"source {source.name!r} discovered zero candidate URLs",
            exit_code=EXIT_EMPTY_BATCH,
        )
    pages = _build_pages(selected, source)
    if not source.min_pages <= len(pages) <= source.max_pages:
        raise DiscoveryError(
            f"source {source.name!r} discovered {len(pages)} pages outside "
            f"{source.min_pages}..{source.max_pages}",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    return tuple(pages)


async def _discover_llms_txt(
    source: SourceConfig,
    client: AsyncHttpClient,
) -> list[_RawCandidate]:
    text = await _fetch_discovery_text(client, source.entry_url, "llms_txt")
    candidates: list[_RawCandidate] = []
    for line in _iter_unfenced_lines(text):
        candidates.extend(
            _RawCandidate(destination, _clean_label(label))
            for label, destination in _scan_markdown_links(line)
        )
    return candidates


async def _discover_seed_links(
    source: SourceConfig,
    client: AsyncHttpClient,
) -> list[_RawCandidate]:
    selector = source.link_selector
    if selector is None:
        raise DiscoveryError(
            f"source {source.name!r} requires link_selector for seed_links",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    text = await _fetch_discovery_text(client, source.entry_url, "seed_links")
    parser = LexborHTMLParser(text)
    entry_host = _entry_host(source.entry_url)
    candidates: list[_RawCandidate] = []
    for node in parser.css(selector):
        href = node.attributes.get("href")
        if not href:
            continue
        resolved = urljoin(source.entry_url, href)
        if _candidate_host(resolved) != entry_host:
            continue
        candidates.append(_RawCandidate(resolved, _clean_label(node.text())))
    return candidates


async def _discover_sitemap(
    source: SourceConfig,
    settings: SettingsConfig,
    client: AsyncHttpClient,
) -> list[_RawCandidate]:
    text = await _fetch_discovery_text(client, source.entry_url, "sitemap")
    root_name, locations = _parse_sitemap_root(text)
    if root_name == "urlset":
        return [_RawCandidate(location) for location in locations]
    if len(locations) > _MAX_SITEMAP_CHILDREN:
        raise DiscoveryError(
            f"source {source.name!r} sitemapindex has more than {_MAX_SITEMAP_CHILDREN} children",
            exit_code=EXIT_SCHEMA_ERROR,
        )

    candidates: list[_RawCandidate] = []
    for child_url in locations:
        _validate_discovery_url(child_url, settings, source.name)
        child_text = await _fetch_discovery_text(client, child_url, "sitemap")
        child_name, child_locations = _parse_sitemap_root(child_text)
        if child_name != "urlset":
            raise DiscoveryError(
                f"source {source.name!r} nested sitemapindex is not allowed",
                exit_code=EXIT_SCHEMA_ERROR,
            )
        candidates.extend(_RawCandidate(location) for location in child_locations)
    return candidates


async def _fetch_discovery_text(
    client: AsyncHttpClient,
    url: str,
    discovery: DiscoveryKind,
) -> str:
    result = await client.fetch_discovery(url, discovery=discovery)
    if result.body is None:
        raise DiscoveryError(
            "discovery response body is missing",
            exit_code=EXIT_UNAVAILABLE,
        )
    return result.body


def _iter_unfenced_lines(text: str) -> Iterator[str]:
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if fence is None:
            opened = _opening_fence(line)
            if opened is not None:
                fence = opened
                continue
            yield line
        elif _closing_fence(line, *fence):
            fence = None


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


def _scan_markdown_links(line: str) -> list[tuple[str, str]]:
    links: list[tuple[str, str]] = []
    index = 0
    while index < len(line):
        start = line.find("[", index)
        if start == -1:
            break
        if start > 0 and line[start - 1] == "!":
            index = start + 1
            continue
        middle = line.find("](", start + 1)
        if middle == -1:
            break
        scanned = _scan_destination(line, middle + 2)
        if scanned is None:
            index = middle + 2
            continue
        destination, end = scanned
        links.append((line[start + 1 : middle], destination))
        index = end
    return links


def _scan_destination(line: str, start: int) -> tuple[str, int] | None:
    depth = 1
    index = start
    while index < len(line):
        character = line[index]
        if character == "\\":
            index += 2
            continue
        if character.isspace() or ord(character) < 32 or ord(character) == 127:
            return None
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return line[start:index], index + 1
        index += 1
    return None


def _clean_label(value: str) -> str | None:
    cleaned = value.replace("**", "").replace("*", "").replace("`", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def _entry_host(entry_url: str) -> str:
    try:
        hostname = urlsplit(entry_url).hostname
    except ValueError as exc:
        raise DiscoveryError("entry_url has an invalid host", exit_code=EXIT_SCHEMA_ERROR) from exc
    if hostname is None:
        raise DiscoveryError("entry_url has no host", exit_code=EXIT_SCHEMA_ERROR)
    try:
        return normalize_host(hostname)
    except BoundaryError as exc:
        raise DiscoveryError(str(exc), exit_code=EXIT_SCHEMA_ERROR) from exc


def _candidate_host(url: str) -> str | None:
    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return None
    if hostname is None:
        return None
    try:
        return normalize_host(hostname)
    except BoundaryError:
        return None


def _parse_sitemap_root(body: str) -> tuple[str, list[str]]:
    lowered = body.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise DiscoveryError(
            "sitemap XML must not contain DOCTYPE or ENTITY declarations",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError as exc:
        raise DiscoveryError("malformed sitemap XML", exit_code=EXIT_SCHEMA_ERROR) from exc

    name = _local_name(root.tag)
    if name == "urlset":
        return name, _urlset_locations(root)
    if name == "sitemapindex":
        return name, _sitemapindex_locations(root)
    raise DiscoveryError(
        f"unexpected sitemap root element {name!r}",
        exit_code=EXIT_SCHEMA_ERROR,
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _urlset_locations(root: ElementTree.Element) -> list[str]:
    locations: list[str] = []
    for element in root.findall(".//{*}url"):
        location = _location_text(element)
        if location is not None:
            locations.append(location)
    return locations


def _sitemapindex_locations(root: ElementTree.Element) -> list[str]:
    locations: list[str] = []
    for element in root.findall(".//{*}sitemap"):
        location = _location_text(element)
        if location is not None:
            locations.append(location)
    return locations


def _location_text(element: ElementTree.Element) -> str | None:
    location = element.find("{*}loc")
    if location is None or location.text is None:
        return None
    text = location.text.strip()
    return text or None


def _select_candidates(
    raw: list[_RawCandidate],
    source: SourceConfig,
    settings: SettingsConfig,
) -> list[tuple[str, str | None]]:
    selected: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for candidate in raw:
        canonical = _canonicalize(candidate.url, source.entry_url)
        if canonical is None or not _included(canonical, source):
            continue
        _validate_discovery_url(canonical, settings, source.name)
        if canonical in seen:
            continue
        seen.add(canonical)
        selected.append((canonical, candidate.discovered_title))
    return selected


def _canonicalize(url: str, entry_url: str) -> str | None:
    absolute = urljoin(entry_url, url)
    try:
        parts = urlsplit(absolute)
        port = parts.port
        hostname = parts.hostname
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or parts.query or hostname is None:
        return None

    host = hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port in (None, 443) else f"{host}:{port}"
    if parts.username is not None or parts.password is not None:
        netloc = f"{parts.netloc.rsplit('@', 1)[0]}@{netloc}"
    return urlunsplit(("https", netloc, parts.path, "", ""))


def _included(url: str, source: SourceConfig) -> bool:
    if not any(url.startswith(prefix) for prefix in source.include_prefixes):
        return False
    if any(url.startswith(prefix) for prefix in source.exclude_prefixes):
        return False
    return source.exclude_regex is None or re.search(source.exclude_regex, url) is None


def _validate_discovery_url(url: str, settings: SettingsConfig, source_name: str) -> None:
    try:
        validate_https_url(
            url,
            context=f"source {source_name} candidate",
            allowed_hosts=settings.allowed_hosts,
        )
    except BoundaryError as exc:
        raise DiscoveryError(str(exc), exit_code=EXIT_SCHEMA_ERROR) from exc


def _build_pages(
    selected: list[tuple[str, str | None]],
    source: SourceConfig,
) -> list[DiscoveredPage]:
    pages: list[DiscoveredPage] = []
    slugs: dict[str, str] = {}
    for url, title in selected:
        slug = derive_slug(url, source.include_prefixes)
        existing = slugs.get(slug)
        if existing is not None and existing != url:
            raise DiscoveryError(
                f"source {source.name!r} slug collision for {slug!r}",
                exit_code=EXIT_SCHEMA_ERROR,
            )
        slugs[slug] = url
        try:
            pages.append(DiscoveredPage(url=url, slug=slug, discovered_title=title))
        except ValidationError as exc:
            raise DiscoveryError(str(exc), exit_code=EXIT_SCHEMA_ERROR) from exc
    return pages


def derive_slug(url: str, include_prefixes: tuple[str, ...]) -> str:
    """Derive one deterministic flat slug from a canonical URL."""
    prefix = _longest_prefix(url, include_prefixes)
    if prefix is None:
        raise DiscoveryError(
            f"URL {url!r} does not match any include prefix",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    try:
        decoded = unquote(url[len(prefix) :], errors="strict")
    except UnicodeDecodeError as exc:
        raise DiscoveryError(
            "URL path is not valid percent-encoded UTF-8",
            exit_code=EXIT_SCHEMA_ERROR,
        ) from exc
    if "\x00" in decoded or "\\" in decoded:
        raise DiscoveryError(
            "URL path contains a NUL or backslash character",
            exit_code=EXIT_SCHEMA_ERROR,
        )

    segments = _split_segments(decoded)
    if segments:
        final = _strip_suffix(segments[-1])
        if final == "index":
            segments.pop()
        else:
            segments[-1] = final
    if not segments:
        return "index"

    lowered = [segment.lower() for segment in segments]
    for segment in lowered:
        if _SLUG_SEGMENT_RE.fullmatch(segment) is None:
            raise DiscoveryError(
                f"URL path segment {segment!r} is not a valid slug segment",
                exit_code=EXIT_SCHEMA_ERROR,
            )
    slug = "--".join(lowered)
    if not 1 <= len(slug.encode("utf-8")) <= 200:
        raise DiscoveryError(
            f"slug {slug!r} is outside the 1..200 byte limit",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    return slug


def _longest_prefix(url: str, prefixes: tuple[str, ...]) -> str | None:
    matches = [prefix for prefix in prefixes if url.startswith(prefix)]
    return max(matches, key=len, default=None)


def _split_segments(decoded: str) -> list[str]:
    stripped = decoded.strip("/")
    if not stripped:
        return []
    segments = stripped.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise DiscoveryError(
            "URL path contains an empty, dot, or traversal segment",
            exit_code=EXIT_SCHEMA_ERROR,
        )
    return segments


def _strip_suffix(segment: str) -> str:
    for suffix in _SUFFIXES:
        if segment.endswith(suffix):
            return segment[: -len(suffix)]
    return segment


__all__ = ["DiscoveryError", "derive_slug", "discover"]
