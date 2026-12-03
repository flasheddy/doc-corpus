"""SQLite crawl-state schema, read-only inspection, and write batching."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import quote

from doc_corpus.exit_codes import EXIT_UNAVAILABLE

SCHEMA_VERSION = 1

DDL = (
    """
    CREATE TABLE IF NOT EXISTS sources (
        name TEXT PRIMARY KEY CHECK (length(name) > 0),
        discovery TEXT NOT NULL CHECK (discovery IN ('llms_txt', 'sitemap', 'seed_links')),
        entry_url TEXT NOT NULL CHECK (entry_url LIKE 'https://%'),
        format TEXT NOT NULL CHECK (format IN ('markdown', 'html')),
        last_synced_at TEXT NOT NULL CHECK (length(last_synced_at) > 0)
    ) STRICT;
    """,
    """
    CREATE TABLE IF NOT EXISTS urls (
        url TEXT PRIMARY KEY CHECK (url LIKE 'https://%'),
        source TEXT NOT NULL REFERENCES sources(name) ON DELETE CASCADE,
        slug TEXT NOT NULL CHECK (length(slug) > 0),
        status TEXT NOT NULL CHECK (status IN ('active', 'stale', 'error')),
        http_status INTEGER,
        etag TEXT,
        last_modified TEXT,
        content_hash TEXT CHECK (content_hash IS NULL OR length(content_hash) = 64),
        local_path TEXT,
        last_fetched_at TEXT NOT NULL CHECK (length(last_fetched_at) > 0),
        error_message TEXT
    ) STRICT;
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_urls_active_source_slug
        ON urls (source, slug)
        WHERE status = 'active';
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_urls_source_status
        ON urls (source, status);
    """,
    """
    CREATE TABLE IF NOT EXISTS sync_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT NOT NULL CHECK (length(started_at) > 0),
        finished_at TEXT NOT NULL CHECK (length(finished_at) > 0),
        sources_requested TEXT NOT NULL,
        fetched_count INTEGER NOT NULL CHECK (fetched_count >= 0),
        not_modified_count INTEGER NOT NULL CHECK (not_modified_count >= 0),
        stale_count INTEGER NOT NULL CHECK (stale_count >= 0),
        pruned_count INTEGER NOT NULL CHECK (pruned_count >= 0),
        error_count INTEGER NOT NULL CHECK (error_count >= 0),
        exit_code INTEGER NOT NULL CHECK (exit_code IN (0, 1, 3, 69))
    ) STRICT;
    """,
)

_REQUIRED_TABLES = frozenset({"sources", "urls", "sync_runs"})
_URL_COLUMNS = (
    "url, source, slug, status, http_status, etag, last_modified, "
    "content_hash, local_path, last_fetched_at, error_message"
)
_SOURCE_UPSERT = """
INSERT INTO sources (name, discovery, entry_url, format, last_synced_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(name) DO UPDATE SET
    discovery = excluded.discovery,
    entry_url = excluded.entry_url,
    format = excluded.format,
    last_synced_at = excluded.last_synced_at
"""
_URL_UPSERT = f"""
INSERT INTO urls ({_URL_COLUMNS})
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(url) DO UPDATE SET
    source = excluded.source,
    slug = excluded.slug,
    status = excluded.status,
    http_status = excluded.http_status,
    etag = excluded.etag,
    last_modified = excluded.last_modified,
    content_hash = excluded.content_hash,
    local_path = excluded.local_path,
    last_fetched_at = excluded.last_fetched_at,
    error_message = excluded.error_message
"""
_RUN_INSERT = """
INSERT INTO sync_runs (
    started_at, finished_at, sources_requested, fetched_count,
    not_modified_count, stale_count, pruned_count, error_count, exit_code
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_SUMMARY_SQL = """
SELECT
    (SELECT COUNT(*) FROM sources),
    (SELECT COUNT(*) FROM urls WHERE status = 'active'),
    (SELECT COUNT(*) FROM urls WHERE status = 'stale'),
    (SELECT COUNT(*) FROM urls WHERE status = 'error'),
    (SELECT MAX(finished_at) FROM sync_runs)
"""


class StateError(Exception):
    """A SQLite state failure carrying its canonical process exit code."""

    def __init__(self, message: str, *, exit_code: int = EXIT_UNAVAILABLE) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class UrlRow:
    """One fully materialized ``urls`` row."""

    url: str
    source: str
    slug: str
    status: str
    http_status: int | None
    etag: str | None
    last_modified: str | None
    content_hash: str | None
    local_path: str | None
    last_fetched_at: str
    error_message: str | None


@dataclass(frozen=True, slots=True)
class SourceWrite:
    """Source metadata plus every URL row produced by the current crawl."""

    name: str
    discovery: str
    entry_url: str
    format: str
    last_synced_at: str
    discovery_succeeded: bool
    url_rows: tuple[UrlRow, ...]
    stale_urls: tuple[str, ...]
    superseded_slugs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SyncRunDraft:
    """The crawl telemetry for one ``sync_runs`` insert."""

    started_at: str
    finished_at: str
    sources_requested: str
    fetched_count: int
    not_modified_count: int
    stale_count: int
    error_count: int
    exit_code: int


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Pruned row counts and paths captured during the single commit."""

    pruned_counts: dict[str, int]
    pruned_paths: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class StateSummary:
    """Aggregate counters used by ``status``."""

    total_sources: int
    active_urls: int
    stale_urls: int
    error_urls: int
    last_sync_at: str | None


def initialize_state_db(path: Path) -> None:
    """Create or verify the v1 ``state.db`` schema."""
    connection = _connect_write(path)
    try:
        try:
            version = _user_version(connection)
            if version == 0:
                _bootstrap_schema(connection)
            elif version == SCHEMA_VERSION:
                _verify_schema(connection)
            else:
                raise StateError(
                    f"unsupported state database user_version: {version}",
                )
        except StateError:
            raise
        except sqlite3.Error as exc:
            raise StateError(f"failed to initialize state database: {exc}") from exc
    finally:
        connection.close()


def read_source_cache(path: Path, source: str) -> dict[str, UrlRow]:
    """Return every URL row for one source, or empty state when absent."""
    if not path.is_file():
        return {}
    with _readonly_connection(path) as connection:
        rows = connection.execute(
            f"SELECT {_URL_COLUMNS} FROM urls WHERE source = ?",
            (source,),
        ).fetchall()
    return {str(row[0]): _url_row(row) for row in rows}


def read_state_summary(path: Path) -> StateSummary:
    """Return aggregate source/URL/run counters, or empty state when absent."""
    if not path.is_file():
        return StateSummary(
            total_sources=0,
            active_urls=0,
            stale_urls=0,
            error_urls=0,
            last_sync_at=None,
        )
    with _readonly_connection(path) as connection:
        row = connection.execute(_SUMMARY_SQL).fetchone()
    if row is None:
        raise StateError("state summary query returned no row")
    return StateSummary(
        total_sources=int(row[0]),
        active_urls=int(row[1]),
        stale_urls=int(row[2]),
        error_urls=int(row[3]),
        last_sync_at=cast(str | None, row[4]),
    )


def read_referenced_paths(path: Path, source: str) -> frozenset[str]:
    """Return active/error local paths that must never be pruned."""
    if not path.is_file():
        return frozenset()
    with _readonly_connection(path) as connection:
        rows = connection.execute(
            "SELECT local_path FROM urls "
            "WHERE source = ? AND status IN ('active', 'error') "
            "AND local_path IS NOT NULL",
            (source,),
        ).fetchall()
    return frozenset(str(row[0]) for row in rows if row[0] is not None)


def commit_sync_plan(
    path: Path,
    sources: tuple[SourceWrite, ...],
    run: SyncRunDraft,
    *,
    prune: bool,
) -> CommitResult:
    """Apply all crawl state in one post-I/O ``BEGIN IMMEDIATE`` commit."""
    connection = _connect_write(path)
    pruned_counts: dict[str, int] = {}
    pruned_paths: dict[str, tuple[str, ...]] = {}
    try:
        try:
            if _user_version(connection) != SCHEMA_VERSION:
                raise StateError("state database is not initialized")
            _verify_schema(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                for source in sources:
                    _apply_source_write(
                        connection,
                        source,
                        prune=prune,
                        pruned_counts=pruned_counts,
                        pruned_paths=pruned_paths,
                    )
                _insert_run(connection, run, sum(pruned_counts.values()))
                _commit(connection)
            except BaseException:
                _safe_rollback(connection)
                raise
        except StateError:
            raise
        except sqlite3.Error as exc:
            raise StateError(f"failed to commit sync state: {exc}") from exc
    finally:
        connection.close()
    return CommitResult(pruned_counts=pruned_counts, pruned_paths=pruned_paths)


def _apply_source_write(
    connection: sqlite3.Connection,
    source: SourceWrite,
    *,
    prune: bool,
    pruned_counts: dict[str, int],
    pruned_paths: dict[str, tuple[str, ...]],
) -> None:
    connection.execute(
        _SOURCE_UPSERT,
        (
            source.name,
            source.discovery,
            source.entry_url,
            source.format,
            source.last_synced_at,
        ),
    )
    if not source.discovery_succeeded:
        pruned_counts[source.name] = 0
        for row in source.url_rows:
            _upsert_url(connection, row)
        return

    _mark_stale(connection, source)
    _clear_superseded_local_paths(connection, source)
    if prune:
        pruned_counts[source.name] = _stale_row_count(connection, source.name)
        pruned_paths[source.name] = _stale_row_paths(connection, source.name)
        connection.execute("DELETE FROM urls WHERE source = ? AND status = 'stale'", (source.name,))
    else:
        pruned_counts[source.name] = 0
        pruned_paths[source.name] = ()
    for row in source.url_rows:
        _upsert_url(connection, row)


def _mark_stale(connection: sqlite3.Connection, source: SourceWrite) -> None:
    if not source.stale_urls:
        return
    connection.executemany(
        "UPDATE urls SET status = 'stale' WHERE source = ? AND status = 'active' AND url = ?",
        [(source.name, url) for url in source.stale_urls],
    )


def _clear_superseded_local_paths(
    connection: sqlite3.Connection,
    source: SourceWrite,
) -> None:
    if not source.superseded_slugs:
        return
    placeholders = ", ".join("?" for _ in source.superseded_slugs)
    connection.execute(
        f"UPDATE urls SET local_path = NULL "
        f"WHERE source = ? AND status = 'stale' AND slug IN ({placeholders})",
        (source.name, *source.superseded_slugs),
    )


def _stale_row_count(connection: sqlite3.Connection, source: str) -> int:
    row = connection.execute(
        "SELECT COUNT(*) FROM urls WHERE source = ? AND status = 'stale'",
        (source,),
    ).fetchone()
    if row is None:
        raise StateError("stale row count query returned no row")
    return int(row[0])


def _stale_row_paths(connection: sqlite3.Connection, source: str) -> tuple[str, ...]:
    rows = connection.execute(
        "SELECT local_path FROM urls "
        "WHERE source = ? AND status = 'stale' AND local_path IS NOT NULL",
        (source,),
    ).fetchall()
    return tuple(sorted({str(row[0]) for row in rows if row[0]}))


def _upsert_url(connection: sqlite3.Connection, row: UrlRow) -> None:
    connection.execute(
        _URL_UPSERT,
        (
            row.url,
            row.source,
            row.slug,
            row.status,
            row.http_status,
            row.etag,
            row.last_modified,
            row.content_hash,
            row.local_path,
            row.last_fetched_at,
            row.error_message,
        ),
    )


def _insert_run(
    connection: sqlite3.Connection,
    run: SyncRunDraft,
    pruned_count: int,
) -> None:
    connection.execute(
        _RUN_INSERT,
        (
            run.started_at,
            run.finished_at,
            run.sources_requested,
            run.fetched_count,
            run.not_modified_count,
            run.stale_count,
            pruned_count,
            run.error_count,
            run.exit_code,
        ),
    )


def _connect_write(path: Path) -> sqlite3.Connection:
    try:
        connection = sqlite3.connect(path, isolation_level=None)
    except (sqlite3.Error, OSError) as exc:
        raise StateError(f"failed to open state database: {exc}") from exc
    try:
        _configure_write_connection(connection)
    except sqlite3.Error as exc:
        connection.close()
        raise StateError(f"failed to configure state database: {exc}") from exc
    except BaseException:
        connection.close()
        raise
    return connection


def _configure_write_connection(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA busy_timeout = 5000;")
    connection.execute("PRAGMA foreign_keys = ON;")
    connection.execute("PRAGMA journal_mode = WAL;")


@contextmanager
def _readonly_connection(path: Path) -> Generator[sqlite3.Connection]:
    try:
        connection = sqlite3.connect(_readonly_uri(path), uri=True)
    except (sqlite3.Error, OSError) as exc:
        raise StateError(f"failed to open state database read-only: {exc}") from exc
    try:
        if _user_version(connection) != SCHEMA_VERSION:
            raise StateError("unsupported state database user_version")
        _verify_schema(connection)
        yield connection
    except StateError:
        raise
    except sqlite3.Error as exc:
        raise StateError(f"failed to inspect state database: {exc}") from exc
    finally:
        connection.close()


def _readonly_uri(path: Path) -> str:
    escaped = quote(str(path.resolve()), safe="/")
    return f"file:{escaped}?mode=ro"


def _user_version(connection: sqlite3.Connection) -> int:
    row = connection.execute("PRAGMA user_version;").fetchone()
    if row is None:
        raise StateError("state database did not report user_version")
    return int(row[0])


def _verify_schema(connection: sqlite3.Connection) -> None:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'",
    ).fetchall()
    tables = {str(row[0]) for row in rows}
    missing = _REQUIRED_TABLES - tables
    if missing:
        raise StateError(f"state database is missing tables: {sorted(missing)!r}")


def _bootstrap_schema(connection: sqlite3.Connection) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in DDL:
            connection.execute(statement)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        _commit(connection)
    except BaseException:
        _safe_rollback(connection)
        raise


def _url_row(row: tuple[object, ...]) -> UrlRow:
    return UrlRow(
        url=cast(str, row[0]),
        source=cast(str, row[1]),
        slug=cast(str, row[2]),
        status=cast(str, row[3]),
        http_status=cast(int | None, row[4]),
        etag=cast(str | None, row[5]),
        last_modified=cast(str | None, row[6]),
        content_hash=cast(str | None, row[7]),
        local_path=cast(str | None, row[8]),
        last_fetched_at=cast(str, row[9]),
        error_message=cast(str | None, row[10]),
    )


def _commit(connection: sqlite3.Connection) -> None:
    connection.commit()


def _safe_rollback(connection: sqlite3.Connection) -> None:
    with suppress(sqlite3.Error):
        connection.rollback()


__all__ = [
    "DDL",
    "SCHEMA_VERSION",
    "CommitResult",
    "SourceWrite",
    "StateError",
    "StateSummary",
    "SyncRunDraft",
    "UrlRow",
    "commit_sync_plan",
    "initialize_state_db",
    "read_referenced_paths",
    "read_source_cache",
    "read_state_summary",
]
