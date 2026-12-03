"""Batch sync orchestration, prune ordering, and status inventory."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import httpx

from doc_corpus import state
from doc_corpus.boundary import atomic_write_text
from doc_corpus.config import CorpusConfig, OutputPaths, SettingsConfig, SourceConfig
from doc_corpus.discovery import DiscoveryError, discover
from doc_corpus.exit_codes import (
    EXIT_EMPTY_BATCH,
    EXIT_EX_USAGE,
    EXIT_SUCCESS,
    EXIT_UNAVAILABLE,
    resolve_batch_exit,
)
from doc_corpus.extract import (
    ExtractionError,
    extract_html,
    extract_markdown,
    parse_document,
    serialize_document,
)
from doc_corpus.http import AsyncHttpClient, CachedPage, HttpError
from doc_corpus.index import IndexOperationError, build_index
from doc_corpus.models import (
    DiscoveredPage,
    ExtractedDocument,
    SourceSyncResult,
    StatusReport,
    SyncReport,
)

_SOURCE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,62}$")
type _DuckDbConfigValue = str | bool | int | float | list[str]


class SyncOperationError(Exception):
    """A sync/status failure carrying its canonical process exit code."""

    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class _PageOutcome:
    url_row: state.UrlRow
    written: bool
    not_modified: bool
    unchanged: bool
    exit_code: int


@dataclass(slots=True)
class _SourceRun:
    source: SourceConfig
    discovered: int
    written: int
    not_modified: int
    unchanged: int
    stale: int
    pruned: int
    errors: int
    exit_code: int
    discovery_succeeded: bool
    url_rows: list[state.UrlRow] = field(default_factory=list)
    stale_urls: tuple[str, ...] = ()
    superseded_slugs: tuple[str, ...] = ()


def run_sync(
    config: CorpusConfig,
    paths: OutputPaths,
    *,
    sources: tuple[str, ...] | None = None,
    dry_run: bool = False,
    prune: bool = False,
    no_index: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SyncReport:
    """Run one offline-testable sync and return its frozen report."""
    if dry_run and prune:
        raise SyncOperationError(
            "--dry-run cannot be combined with --prune",
            exit_code=EXIT_EX_USAGE,
        )
    selected = _select_sources(config, sources)
    if not selected:
        return SyncReport(
            ok=False,
            exit_code=EXIT_EMPTY_BATCH,
            dry_run=dry_run,
            indexed=False,
            index_exit_code=None,
            sources=(),
        )

    if dry_run:
        try:
            return asyncio.run(_run_dry_async(config, paths, selected, transport=transport))
        except state.StateError as exc:
            raise SyncOperationError(str(exc), exit_code=exc.exit_code) from exc
        except (OSError, httpx.HTTPError) as exc:
            raise SyncOperationError(
                f"dry run failed: {exc}",
                exit_code=EXIT_UNAVAILABLE,
            ) from exc

    _validate_write_paths(paths, index_enabled=not no_index)
    try:
        _sweep_tmp_files(paths.corpus_dir)
        state.initialize_state_db(paths.state_db)
        return asyncio.run(
            _run_live_async(
                config,
                paths,
                selected,
                prune=prune,
                no_index=no_index,
                transport=transport,
            )
        )
    except SyncOperationError:
        raise
    except state.StateError as exc:
        raise SyncOperationError(str(exc), exit_code=exc.exit_code) from exc
    except (OSError, httpx.HTTPError) as exc:
        raise SyncOperationError(f"sync failed: {exc}", exit_code=EXIT_UNAVAILABLE) from exc


def run_status(paths: OutputPaths) -> StatusReport:
    """Return the read-only status inventory for one output-path set."""
    try:
        summary = state.read_state_summary(paths.state_db)
    except state.StateError as exc:
        raise SyncOperationError(str(exc), exit_code=exc.exit_code) from exc

    corpus_exists = paths.corpus_dir.is_dir()
    try:
        corpus_files = _count_corpus_files(paths.corpus_dir) if corpus_exists else 0
    except OSError as exc:
        raise SyncOperationError(
            f"failed to count corpus files: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc

    index_exists = paths.index_db.is_file()
    try:
        indexed_sections = _count_index_sections(paths.index_db) if index_exists else 0
    except (duckdb.Error, OSError) as exc:
        raise SyncOperationError(
            f"failed to count indexed sections: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc

    return StatusReport(
        ok=True,
        exit_code=EXIT_SUCCESS,
        state_db_exists=paths.state_db.is_file(),
        corpus_dir_exists=corpus_exists,
        index_db_exists=index_exists,
        total_sources=summary.total_sources,
        active_urls=summary.active_urls,
        stale_urls=summary.stale_urls,
        error_urls=summary.error_urls,
        corpus_files=corpus_files,
        indexed_sections=indexed_sections,
        last_sync_at=summary.last_sync_at,
    )


def _select_sources(
    config: CorpusConfig,
    names: tuple[str, ...] | None,
) -> tuple[SourceConfig, ...]:
    if not names:
        return tuple(source for source in config.sources if source.enabled)
    by_name = {source.name: source for source in config.sources}
    selected: list[SourceConfig] = []
    seen: set[str] = set()
    for name in names:
        source = by_name.get(name)
        if source is None:
            raise SyncOperationError(
                f"unknown source: {name}",
                exit_code=EXIT_EX_USAGE,
            )
        if name in seen:
            continue
        seen.add(name)
        selected.append(source)
    return tuple(selected)


async def _run_dry_async(
    config: CorpusConfig,
    paths: OutputPaths,
    selected: tuple[SourceConfig, ...],
    *,
    transport: httpx.AsyncBaseTransport | None,
) -> SyncReport:
    async with AsyncHttpClient(config.settings, transport=transport) as client:
        results = [
            await _dry_run_source(source, config.settings, paths, client=client)
            for source in selected
        ]
    exit_code = resolve_batch_exit(result.exit_code for result in results)
    return SyncReport(
        ok=exit_code == EXIT_SUCCESS,
        exit_code=exit_code,
        dry_run=True,
        indexed=False,
        index_exit_code=None,
        sources=tuple(results),
    )


async def _dry_run_source(
    source: SourceConfig,
    settings: SettingsConfig,
    paths: OutputPaths,
    *,
    client: AsyncHttpClient,
) -> SourceSyncResult:
    try:
        pages = await discover(source, settings, client)
    except (DiscoveryError, HttpError) as exc:
        return _failed_source_result(source, exc.exit_code)
    except OSError:
        return _failed_source_result(source, EXIT_UNAVAILABLE)

    cache = state.read_source_cache(paths.state_db, source.name)
    discovered_urls = {page.url for page in pages}
    stale = sum(
        1 for url, row in cache.items() if row.status == "active" and url not in discovered_urls
    )
    return SourceSyncResult(
        source=source.name,
        discovered=len(pages),
        written=0,
        not_modified=0,
        unchanged=0,
        stale=stale,
        pruned=0,
        errors=0,
        exit_code=EXIT_SUCCESS,
    )


async def _run_live_async(
    config: CorpusConfig,
    paths: OutputPaths,
    selected: tuple[SourceConfig, ...],
    *,
    prune: bool,
    no_index: bool,
    transport: httpx.AsyncBaseTransport | None,
) -> SyncReport:
    started_at = _utc_now()
    source_runs: list[_SourceRun] = []
    async with AsyncHttpClient(config.settings, transport=transport) as client:
        for source in selected:
            cache = state.read_source_cache(paths.state_db, source.name)
            source_runs.append(
                await _crawl_source(
                    source,
                    config.settings,
                    paths.corpus_dir,
                    client=client,
                    cache=cache,
                )
            )
    finished_at = _utc_now()

    writes = tuple(_source_write(run, finished_at) for run in source_runs)
    crawl_exit = resolve_batch_exit(run.exit_code for run in source_runs)
    sync_run = state.SyncRunDraft(
        started_at=started_at,
        finished_at=finished_at,
        sources_requested=json.dumps([source.name for source in selected], ensure_ascii=False),
        fetched_count=sum(run.written + run.unchanged for run in source_runs),
        not_modified_count=sum(run.not_modified for run in source_runs),
        stale_count=sum(run.stale for run in source_runs),
        error_count=sum(run.errors for run in source_runs),
        exit_code=crawl_exit,
    )
    commit_result = state.commit_sync_plan(
        paths.state_db,
        writes,
        sync_run,
        prune=prune,
    )
    for run in source_runs:
        run.pruned = commit_result.pruned_counts.get(run.source.name, 0)

    prune_exit = EXIT_SUCCESS
    if prune:
        prune_exit = _prune_disk(paths.corpus_dir, paths.state_db, commit_result.pruned_paths)

    indexed = False
    index_exit: int | None = None
    if not no_index:
        indexed, index_exit = _run_index_step(paths.corpus_dir, paths.index_db)

    codes = [crawl_exit]
    if prune:
        codes.append(prune_exit)
    if index_exit is not None:
        codes.append(index_exit)
    exit_code = resolve_batch_exit(codes)
    return SyncReport(
        ok=exit_code == EXIT_SUCCESS,
        exit_code=exit_code,
        dry_run=False,
        indexed=indexed,
        index_exit_code=index_exit,
        sources=tuple(_source_result(run) for run in source_runs),
    )


async def _crawl_source(
    source: SourceConfig,
    settings: SettingsConfig,
    corpus_dir: Path,
    *,
    client: AsyncHttpClient,
    cache: dict[str, state.UrlRow],
) -> _SourceRun:
    now = _utc_now()
    try:
        pages = await discover(source, settings, client)
    except (DiscoveryError, HttpError) as exc:
        return _failed_source_run(source, exc.exit_code)
    except OSError:
        return _failed_source_run(source, EXIT_UNAVAILABLE)

    outcomes = await asyncio.gather(
        *(
            _process_page(
                source,
                page,
                client=client,
                corpus_dir=corpus_dir,
                cached=cache.get(page.url),
                now=now,
            )
            for page in pages
        )
    )
    discovered_urls = {page.url for page in pages}
    stale_urls = tuple(
        sorted(
            url
            for url, row in cache.items()
            if row.status == "active" and url not in discovered_urls
        )
    )
    superseded_slugs = tuple(
        sorted({outcome.url_row.slug for outcome in outcomes if outcome.url_row.status == "active"})
    )
    return _SourceRun(
        source=source,
        discovered=len(pages),
        written=sum(1 for outcome in outcomes if outcome.written),
        not_modified=sum(1 for outcome in outcomes if outcome.not_modified),
        unchanged=sum(1 for outcome in outcomes if outcome.unchanged),
        stale=len(stale_urls),
        pruned=0,
        errors=sum(1 for outcome in outcomes if outcome.exit_code != EXIT_SUCCESS),
        exit_code=resolve_batch_exit(outcome.exit_code for outcome in outcomes),
        discovery_succeeded=True,
        url_rows=[outcome.url_row for outcome in outcomes],
        stale_urls=stale_urls,
        superseded_slugs=superseded_slugs,
    )


async def _process_page(
    source: SourceConfig,
    page: DiscoveredPage,
    *,
    client: AsyncHttpClient,
    corpus_dir: Path,
    cached: state.UrlRow | None,
    now: str,
) -> _PageOutcome:
    cached_page = _cached_page(cached)
    try:
        fetched = await client.fetch_page(
            page.url,
            page_format=source.format,
            cached=cached_page,
            corpus_dir=corpus_dir,
        )
    except HttpError as exc:
        return _error_outcome(
            source,
            page,
            cached=cached,
            corpus_dir=corpus_dir,
            now=now,
            http_status=None,
            exit_code=exc.exit_code,
            message=str(exc),
        )
    except OSError as exc:
        return _error_outcome(
            source,
            page,
            cached=cached,
            corpus_dir=corpus_dir,
            now=now,
            http_status=None,
            exit_code=EXIT_UNAVAILABLE,
            message=str(exc),
        )

    if fetched.not_modified:
        if cached is None:
            return _error_outcome(
                source,
                page,
                cached=cached,
                corpus_dir=corpus_dir,
                now=now,
                http_status=None,
                exit_code=EXIT_UNAVAILABLE,
                message="304 Not Modified without cached state",
            )
        return _PageOutcome(
            url_row=state.UrlRow(
                url=page.url,
                source=source.name,
                slug=page.slug,
                status="active",
                http_status=304,
                etag=fetched.etag,
                last_modified=fetched.last_modified,
                content_hash=cached.content_hash,
                local_path=cached.local_path,
                last_fetched_at=now,
                error_message=None,
            ),
            written=False,
            not_modified=True,
            unchanged=False,
            exit_code=EXIT_SUCCESS,
        )

    if fetched.body is None:
        return _error_outcome(
            source,
            page,
            cached=cached,
            corpus_dir=corpus_dir,
            now=now,
            http_status=200,
            exit_code=EXIT_UNAVAILABLE,
            message="response body is missing",
        )

    try:
        document = _extract_document(source, page, fetched.body)
        target = corpus_dir / source.name / f"{page.slug}.md"
        changed = not _existing_document_matches(target, document)
        if changed:
            atomic_write_text(target, serialize_document(document, fetched_at=now))
    except ExtractionError as exc:
        return _error_outcome(
            source,
            page,
            cached=cached,
            corpus_dir=corpus_dir,
            now=now,
            http_status=200,
            exit_code=exc.exit_code,
            message=str(exc),
        )
    except OSError as exc:
        return _error_outcome(
            source,
            page,
            cached=cached,
            corpus_dir=corpus_dir,
            now=now,
            http_status=200,
            exit_code=EXIT_UNAVAILABLE,
            message=str(exc),
        )

    return _PageOutcome(
        url_row=state.UrlRow(
            url=page.url,
            source=source.name,
            slug=page.slug,
            status="active",
            http_status=200,
            etag=fetched.etag,
            last_modified=fetched.last_modified,
            content_hash=document.content_hash,
            local_path=f"{source.name}/{page.slug}.md",
            last_fetched_at=now,
            error_message=None,
        ),
        written=changed,
        not_modified=False,
        unchanged=not changed,
        exit_code=EXIT_SUCCESS,
    )


def _extract_document(
    source: SourceConfig,
    page: DiscoveredPage,
    body: str,
) -> ExtractedDocument:
    if source.format == "markdown":
        return extract_markdown(
            body,
            source=source.name,
            slug=page.slug,
            url=page.url,
            discovered_title=page.discovered_title,
        )
    if source.content_selector is None:
        raise ExtractionError("content_selector is required for html format")
    return extract_html(
        body,
        source=source.name,
        slug=page.slug,
        url=page.url,
        content_selector=source.content_selector,
        discovered_title=page.discovered_title,
        strip_selectors=source.strip_selectors,
        unwrap_selectors=source.unwrap_selectors,
    )


def _existing_document_matches(target: Path, document: ExtractedDocument) -> bool:
    if not target.is_file():
        return False
    try:
        existing = parse_document(target.read_text(encoding="utf-8"), slug=document.slug)
    except (OSError, UnicodeDecodeError, ExtractionError):
        return False
    return (
        existing.source,
        existing.url,
        existing.title,
        existing.content_hash,
    ) == (
        document.source,
        document.url,
        document.title,
        document.content_hash,
    )


def _cached_page(cached: state.UrlRow | None) -> CachedPage | None:
    if cached is None:
        return None
    return CachedPage(
        etag=cached.etag,
        last_modified=cached.last_modified,
        local_path=cached.local_path,
    )


def _error_outcome(
    source: SourceConfig,
    page: DiscoveredPage,
    *,
    cached: state.UrlRow | None,
    corpus_dir: Path,
    now: str,
    http_status: int | None,
    exit_code: int,
    message: str,
) -> _PageOutcome:
    local_path: str | None = None
    if (
        cached is not None
        and cached.local_path is not None
        and (corpus_dir / cached.local_path).is_file()
    ):
        local_path = cached.local_path
    return _PageOutcome(
        url_row=state.UrlRow(
            url=page.url,
            source=source.name,
            slug=page.slug,
            status="error",
            http_status=http_status,
            etag=cached.etag if cached is not None else None,
            last_modified=cached.last_modified if cached is not None else None,
            content_hash=cached.content_hash if cached is not None else None,
            local_path=local_path,
            last_fetched_at=now,
            error_message=message,
        ),
        written=False,
        not_modified=False,
        unchanged=False,
        exit_code=exit_code,
    )


def _failed_source_result(source: SourceConfig, exit_code: int) -> SourceSyncResult:
    return SourceSyncResult(
        source=source.name,
        discovered=0,
        written=0,
        not_modified=0,
        unchanged=0,
        stale=0,
        pruned=0,
        errors=1,
        exit_code=exit_code,
    )


def _failed_source_run(source: SourceConfig, exit_code: int) -> _SourceRun:
    return _SourceRun(
        source=source,
        discovered=0,
        written=0,
        not_modified=0,
        unchanged=0,
        stale=0,
        pruned=0,
        errors=1,
        exit_code=exit_code,
        discovery_succeeded=False,
    )


def _source_write(run: _SourceRun, finished_at: str) -> state.SourceWrite:
    return state.SourceWrite(
        name=run.source.name,
        discovery=run.source.discovery,
        entry_url=run.source.entry_url,
        format=run.source.format,
        last_synced_at=finished_at,
        discovery_succeeded=run.discovery_succeeded,
        url_rows=tuple(run.url_rows),
        stale_urls=run.stale_urls,
        superseded_slugs=run.superseded_slugs,
    )


def _source_result(run: _SourceRun) -> SourceSyncResult:
    return SourceSyncResult(
        source=run.source.name,
        discovered=run.discovered,
        written=run.written,
        not_modified=run.not_modified,
        unchanged=run.unchanged,
        stale=run.stale,
        pruned=run.pruned,
        errors=run.errors,
        exit_code=run.exit_code,
    )


def _prune_disk(
    corpus_dir: Path,
    state_db: Path,
    pruned_paths: dict[str, tuple[str, ...]],
) -> int:
    for source_name, paths in pruned_paths.items():
        try:
            referenced = state.read_referenced_paths(state_db, source_name)
            candidates = set(paths) | _orphan_candidates(
                corpus_dir / source_name,
                source_name,
                referenced,
            )
        except (state.StateError, OSError):
            return EXIT_UNAVAILABLE
        for relative in sorted(candidates - referenced):
            target = corpus_dir / relative
            if not target.is_file() or target.is_symlink():
                continue
            try:
                _unlink_prune_target(target)
            except OSError:
                return EXIT_UNAVAILABLE
    return EXIT_SUCCESS


def _orphan_candidates(
    source_dir: Path,
    source_name: str,
    referenced: frozenset[str],
) -> set[str]:
    if not source_dir.is_dir():
        return set()
    candidates: set[str] = set()
    for entry in source_dir.iterdir():
        if not _is_orphan_candidate(entry):
            continue
        relative = f"{source_name}/{entry.name}"
        if relative not in referenced:
            candidates.add(relative)
    return candidates


def _is_orphan_candidate(path: Path) -> bool:
    return (
        path.name.endswith(".md")
        and not path.name.startswith(".")
        and path.is_file()
        and not path.is_symlink()
    )


def _unlink_prune_target(path: Path) -> None:
    path.unlink()


def _run_index_step(corpus_dir: Path, index_db: Path) -> tuple[bool, int]:
    try:
        if not corpus_dir.is_dir():
            return False, EXIT_EMPTY_BATCH
        result = build_index(corpus_dir, index_db)
    except IndexOperationError as exc:
        return False, exc.exit_code
    except OSError:
        return False, EXIT_UNAVAILABLE
    return result.documents_indexed > 0, result.exit_code


def _count_corpus_files(corpus_dir: Path) -> int:
    count = 0
    for source_dir in sorted(corpus_dir.iterdir(), key=lambda path: path.name):
        if source_dir.name.startswith(".") or not source_dir.is_dir():
            continue
        if _SOURCE_NAME_RE.fullmatch(source_dir.name) is None:
            continue
        for path in source_dir.iterdir():
            if path.name.startswith(".") or not path.is_file() or path.suffix != ".md":
                continue
            count += 1
    return count


def _count_index_sections(index_db: Path) -> int:
    config: dict[str, _DuckDbConfigValue] = {"autoinstall_known_extensions": False}
    connection = duckdb.connect(str(index_db), read_only=True, config=config)
    try:
        row = connection.execute("SELECT COUNT(*) FROM sections").fetchone()
    finally:
        connection.close()
    if row is None:
        raise duckdb.Error("sections count query returned no row")
    return int(row[0])


def _validate_write_paths(paths: OutputPaths, *, index_enabled: bool) -> None:
    _require_writable_file_target(paths.state_db)
    _require_writable_directory_target(paths.corpus_dir)
    if index_enabled:
        _require_writable_file_target(paths.index_db)


def _require_writable_file_target(path: Path) -> None:
    if not path.parent.is_dir() or path.is_dir():
        raise SyncOperationError(
            f"invalid writable file target: {path}",
            exit_code=EXIT_EX_USAGE,
        )


def _require_writable_directory_target(path: Path) -> None:
    if not path.parent.is_dir() or (path.exists() and not path.is_dir()):
        raise SyncOperationError(
            f"invalid writable directory target: {path}",
            exit_code=EXIT_EX_USAGE,
        )


def _sweep_tmp_files(corpus_dir: Path) -> None:
    if not corpus_dir.is_dir():
        return
    directories = [corpus_dir]
    directories.extend(
        entry for entry in corpus_dir.iterdir() if entry.is_dir() and not entry.is_symlink()
    )
    for directory in directories:
        for entry in directory.iterdir():
            if entry.name.endswith(".tmp") and entry.is_file() and not entry.is_symlink():
                entry.unlink(missing_ok=True)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = ["SyncOperationError", "run_status", "run_sync"]
