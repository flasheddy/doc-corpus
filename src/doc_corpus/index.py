"""Pure offline DuckDB FTS build, conjunctive search, and Parquet export."""

from __future__ import annotations

import os
import re
import sysconfig
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import duckdb
from pydantic import ValidationError

from doc_corpus.boundary import BoundaryError, validate_https_url
from doc_corpus.exit_codes import (
    EXIT_EMPTY_BATCH,
    EXIT_EX_USAGE,
    EXIT_SCHEMA_ERROR,
    EXIT_SUCCESS,
    EXIT_UNAVAILABLE,
    resolve_batch_exit,
)
from doc_corpus.extract import ExtractionError, chunk_sections, parse_document
from doc_corpus.models import IndexedSection, SearchHit

_EXTENSION_DIRECTORY = ".duckdb_extensions"
_SOURCE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,62}$")
type _DuckDbConfigValue = str | bool | int | float | list[str]

_INDEX_DDL = """
CREATE TABLE sections (
    section_id VARCHAR PRIMARY KEY CHECK (length(section_id) > 0),
    source VARCHAR NOT NULL CHECK (length(source) > 0),
    slug VARCHAR NOT NULL CHECK (length(slug) > 0),
    url VARCHAR NOT NULL CHECK (starts_with(url, 'https://')),
    doc_title VARCHAR NOT NULL CHECK (length(doc_title) > 0),
    heading VARCHAR NOT NULL CHECK (length(heading) > 0),
    heading_level INTEGER NOT NULL CHECK (heading_level BETWEEN 1 AND 3),
    body VARCHAR NOT NULL CHECK (length(body) > 0),
    local_path VARCHAR NOT NULL CHECK (ends_with(local_path, '.md')),
    content_hash VARCHAR NOT NULL CHECK (length(content_hash) = 64)
);
"""

_INSERT_SQL = """
INSERT INTO sections VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_FTS_PRAGMA = """
PRAGMA create_fts_index(
    'sections',
    'section_id',
    'doc_title',
    'heading',
    'body',
    stemmer = 'none',
    stopwords = 'none',
    ignore = '[^a-z0-9_]+',
    lower = 1,
    overwrite = 1
);
"""

_SEARCH_SQL = """
SELECT sq.section_id, sq.source, sq.slug, sq.url, sq.doc_title, sq.heading,
       sq.heading_level, sq.body, sq.local_path, sq.score
FROM (
    SELECT *, fts_main_sections.match_bm25(section_id, ?, conjunctive := 1) AS score
    FROM sections
) sq
WHERE sq.score IS NOT NULL AND (? IS NULL OR sq.source = ?)
ORDER BY sq.score DESC, sq.section_id ASC
LIMIT ?
"""

_PARQUET_COPY_SQL = """
COPY (
    SELECT
        section_id,
        source,
        slug,
        url,
        doc_title,
        heading,
        heading_level,
        body,
        local_path,
        content_hash
    FROM sections
    ORDER BY source, slug, section_id
) TO '{escaped_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
"""


class IndexOperationError(Exception):
    """An index/search failure carrying its canonical process exit code."""

    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class IndexResult:
    """The non-fatal outcome of one offline index build."""

    exit_code: int
    documents_indexed: int
    sections_indexed: int
    errors: int
    index_path: Path
    parquet_path: Path | None
    error_messages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Candidate:
    source: str
    slug: str
    path: Path


@dataclass(frozen=True, slots=True)
class _LoadedCorpus:
    sections: tuple[IndexedSection, ...]
    documents: int
    errors: int
    codes: tuple[int, ...]
    messages: tuple[str, ...]


def build_index(
    corpus_dir: Path,
    index_db: Path,
    *,
    parquet_path: Path | None = None,
) -> IndexResult:
    """Rebuild ``index_db`` from Markdown, then optionally export Parquet."""
    if parquet_path is not None and parquet_path.resolve() == index_db.resolve():
        raise IndexOperationError(
            "--parquet must not resolve to the index database path",
            exit_code=EXIT_EX_USAGE,
        )
    _require_writable_file_target(index_db)
    if parquet_path is not None:
        _require_writable_file_target(parquet_path)
    _require_corpus_dir(corpus_dir)

    candidates = _candidate_documents(corpus_dir)
    if not candidates:
        return IndexResult(
            exit_code=EXIT_EMPTY_BATCH,
            documents_indexed=0,
            sections_indexed=0,
            errors=0,
            index_path=index_db,
            parquet_path=None,
        )

    loaded = _load_documents(candidates)
    if loaded.documents == 0:
        return IndexResult(
            exit_code=resolve_batch_exit(loaded.codes),
            documents_indexed=0,
            sections_indexed=0,
            errors=loaded.errors,
            index_path=index_db,
            parquet_path=None,
            error_messages=loaded.messages,
        )

    try:
        temp_db = _new_temp_path(index_db, suffix=".tmp.duckdb")
    except OSError as exc:
        raise IndexOperationError(
            f"cannot create temporary index: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc

    try:
        _write_index(temp_db, loaded.sections)
        _atomic_replace(temp_db, index_db)
    except IndexOperationError:
        _cleanup_database(temp_db)
        raise
    except (duckdb.Error, OSError) as exc:
        _cleanup_database(temp_db)
        raise IndexOperationError(
            f"failed to build index: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc
    except BaseException:
        _cleanup_database(temp_db)
        raise

    written_parquet: Path | None = None
    if parquet_path is not None:
        _export_parquet(index_db, parquet_path)
        written_parquet = parquet_path

    return IndexResult(
        exit_code=resolve_batch_exit([EXIT_SUCCESS, *loaded.codes]),
        documents_indexed=loaded.documents,
        sections_indexed=len(loaded.sections),
        errors=loaded.errors,
        index_path=index_db,
        parquet_path=written_parquet,
        error_messages=loaded.messages,
    )


def search_index(
    index_db: Path,
    query: str,
    *,
    source: str | None = None,
    limit: int = 10,
) -> tuple[SearchHit, ...]:
    """Run a read-only conjunctive BM25 query over an existing index."""
    if not index_db.is_file():
        raise IndexOperationError(
            f"index database not found: {index_db}",
            exit_code=EXIT_EX_USAGE,
        )
    if not query.strip():
        raise IndexOperationError("query must not be empty", exit_code=EXIT_EX_USAGE)
    if not 1 <= limit <= 100:
        raise IndexOperationError("limit must be between 1 and 100", exit_code=EXIT_EX_USAGE)

    connection: duckdb.DuckDBPyConnection | None = None
    try:
        connection = _connect(index_db, read_only=True)
        rows = cast(
            list[tuple[object, ...]],
            connection.execute(_SEARCH_SQL, [query, source, source, limit]).fetchall(),
        )
        hits = tuple(_hit_from_row(row) for row in rows)
    except IndexOperationError:
        raise
    except (duckdb.Error, OSError) as exc:
        raise IndexOperationError(
            f"search failed: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc
    finally:
        if connection is not None:
            with suppress(Exception):
                connection.close()
    return hits


def _require_writable_file_target(path: Path) -> None:
    if not path.parent.is_dir() or path.is_dir():
        raise IndexOperationError(
            f"invalid writable file target: {path}",
            exit_code=EXIT_EX_USAGE,
        )


def _require_corpus_dir(path: Path) -> None:
    if not path.is_dir():
        raise IndexOperationError(
            f"corpus directory not found: {path}",
            exit_code=EXIT_EX_USAGE,
        )


def _candidate_documents(corpus_dir: Path) -> tuple[_Candidate, ...]:
    try:
        source_entries = sorted(corpus_dir.iterdir(), key=lambda path: path.name)
    except OSError as exc:
        raise IndexOperationError(
            f"cannot scan corpus directory: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc

    candidates: list[_Candidate] = []
    for source_dir in source_entries:
        if source_dir.name.startswith(".") or not source_dir.is_dir():
            continue
        if _SOURCE_NAME_RE.fullmatch(source_dir.name) is None:
            continue
        try:
            file_entries = sorted(source_dir.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            raise IndexOperationError(
                f"cannot scan source directory: {exc}",
                exit_code=EXIT_UNAVAILABLE,
            ) from exc
        for path in file_entries:
            if path.name.startswith(".") or not path.is_file() or path.suffix != ".md":
                continue
            candidates.append(_Candidate(source=source_dir.name, slug=path.stem, path=path))

    candidates.sort(key=lambda candidate: (candidate.source, candidate.slug))
    return tuple(candidates)


def _load_documents(candidates: tuple[_Candidate, ...]) -> _LoadedCorpus:
    sections: list[IndexedSection] = []
    documents = 0
    errors = 0
    codes: list[int] = []
    messages: list[str] = []

    for candidate in candidates:
        try:
            raw = _read_text(candidate.path)
            document = parse_document(raw, slug=candidate.slug)
            if document.source != candidate.source:
                raise ExtractionError(
                    f"frontmatter source {document.source!r} does not match "
                    f"directory {candidate.source!r}"
                )
            if document.slug != candidate.slug:
                raise ExtractionError(
                    f"parsed slug {document.slug!r} does not match file stem {candidate.slug!r}"
                )
            validate_https_url(document.url)
            chunked = chunk_sections(
                document,
                local_path=f"{candidate.source}/{candidate.slug}.md",
            )
        except BoundaryError as exc:
            errors += 1
            codes.append(EXIT_SCHEMA_ERROR)
            messages.append(f"{candidate.path}: {exc}")
            continue
        except ExtractionError as exc:
            errors += 1
            codes.append(exc.exit_code)
            messages.append(f"{candidate.path}: {exc}")
            continue
        except UnicodeDecodeError as exc:
            errors += 1
            codes.append(EXIT_SCHEMA_ERROR)
            messages.append(f"{candidate.path}: invalid UTF-8: {exc}")
            continue
        except OSError as exc:
            errors += 1
            codes.append(EXIT_UNAVAILABLE)
            messages.append(f"{candidate.path}: {exc}")
            continue

        sections.extend(chunked)
        documents += 1

    return _LoadedCorpus(
        sections=tuple(sections),
        documents=documents,
        errors=errors,
        codes=tuple(codes),
        messages=tuple(messages),
    )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _new_temp_path(target: Path, *, suffix: str) -> Path:
    for _ in range(10):
        candidate = target.parent / (f".{target.name}.{os.getpid()}.{os.urandom(8).hex()}{suffix}")
        if not candidate.exists():
            return candidate
    raise OSError("cannot allocate a unique temporary path")


def _atomic_replace(source: Path, target: Path) -> None:
    source.replace(target)


def _cleanup_database(path: Path) -> None:
    _cleanup((path, Path(f"{path}.wal")))


def _cleanup(paths: Iterable[Path]) -> None:
    for path in paths:
        with suppress(OSError):
            path.unlink(missing_ok=True)


def _write_index(temp_db: Path, sections: tuple[IndexedSection, ...]) -> None:
    connection = _connect(temp_db, read_only=False)
    try:
        connection.execute(_INDEX_DDL)
        connection.executemany(
            _INSERT_SQL,
            [_section_values(section) for section in sections],
        )
        _create_fts_index(connection)
        connection.execute("CHECKPOINT;")
    finally:
        connection.close()


def _export_parquet(index_db: Path, parquet_path: Path) -> None:
    try:
        temp_parquet = _new_temp_path(parquet_path, suffix=".tmp")
    except OSError as exc:
        raise IndexOperationError(
            f"cannot create temporary parquet: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc

    try:
        connection = _connect(index_db, read_only=True)
        try:
            _copy_parquet(connection, temp_parquet)
        finally:
            connection.close()
        _atomic_replace(temp_parquet, parquet_path)
    except IndexOperationError:
        _cleanup((temp_parquet,))
        raise
    except (duckdb.Error, OSError) as exc:
        _cleanup((temp_parquet,))
        raise IndexOperationError(
            f"failed to export parquet: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc
    except BaseException:
        _cleanup((temp_parquet,))
        raise


def _section_values(
    section: IndexedSection,
) -> tuple[str, str, str, str, str, str, int, str, str, str]:
    return (
        section.section_id,
        section.source,
        section.slug,
        section.url,
        section.doc_title,
        section.heading,
        section.heading_level,
        section.body,
        section.local_path,
        section.content_hash,
    )


def _hit_from_row(row: tuple[object, ...]) -> SearchHit:
    if len(row) != 10:
        raise IndexOperationError(
            f"search row has {len(row)} columns, expected 10",
            exit_code=EXIT_UNAVAILABLE,
        )
    try:
        return SearchHit(
            section_id=cast(str, row[0]),
            source=cast(str, row[1]),
            slug=cast(str, row[2]),
            url=cast(str, row[3]),
            doc_title=cast(str, row[4]),
            heading=cast(str, row[5]),
            heading_level=cast(int, row[6]),
            body=cast(str, row[7]),
            local_path=cast(str, row[8]),
            score=cast(float, row[9]),
        )
    except ValidationError as exc:
        raise IndexOperationError(
            f"search row failed validation: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc


def _connect(path: Path, *, read_only: bool) -> duckdb.DuckDBPyConnection:
    extension_dir = _extension_directory()
    if not extension_dir.is_dir():
        raise IndexOperationError(
            f"offline FTS extension directory not found: {extension_dir}",
            exit_code=EXIT_UNAVAILABLE,
        )
    config: dict[str, _DuckDbConfigValue] = {
        "extension_directories": [str(extension_dir)],
        "autoinstall_known_extensions": False,
    }
    connection: duckdb.DuckDBPyConnection | None = None
    try:
        connection = duckdb.connect(str(path), read_only=read_only, config=config)
        _load_fts(connection)
    except (duckdb.Error, OSError) as exc:
        if connection is not None:
            with suppress(Exception):
                connection.close()
        raise IndexOperationError(
            f"failed to load offline fts extension: {exc}",
            exit_code=EXIT_UNAVAILABLE,
        ) from exc
    except BaseException:
        if connection is not None:
            with suppress(Exception):
                connection.close()
        raise
    return connection


def _extension_directory() -> Path:
    return Path(sysconfig.get_path("purelib")) / _EXTENSION_DIRECTORY


def _load_fts(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("LOAD fts;")


def _create_fts_index(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(_FTS_PRAGMA)


def _copy_parquet(connection: duckdb.DuckDBPyConnection, temp_parquet: Path) -> None:
    escaped_path = str(temp_parquet).replace("'", "''")
    connection.execute(_PARQUET_COPY_SQL.format(escaped_path=escaped_path))


__all__ = [
    "IndexOperationError",
    "IndexResult",
    "build_index",
    "search_index",
]
