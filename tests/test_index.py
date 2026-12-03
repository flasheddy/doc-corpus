"""Offline DuckDB FTS build, conjunctive search, and Parquet handoff tests."""

from __future__ import annotations

import hashlib
import socket
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn, cast

import duckdb
import pytest
from pydantic import ValidationError

from doc_corpus import index as index_module
from doc_corpus.extract import ExtractedDocument, serialize_document
from doc_corpus.index import IndexOperationError, build_index, search_index
from doc_corpus.models import SearchHit

_FETCHED_AT = "2026-12-02T12:00:00Z"
_INDEX_COLUMNS = (
    "section_id",
    "source",
    "slug",
    "url",
    "doc_title",
    "heading",
    "heading_level",
    "body",
    "local_path",
    "content_hash",
)
type _DuckDbConfigValue = str | bool | int | float | list[str]


def _write_doc(
    corpus_dir: Path,
    source: str,
    slug: str,
    *,
    title: str = "Document Title",
    body: str | None = None,
    url: str | None = None,
) -> Path:
    text = body or f"# {title}\n\nBody for {title} with enough detail.\n"
    if not text.endswith("\n"):
        text = f"{text}\n"
    document = ExtractedDocument(
        source=source,
        slug=slug,
        url=url or f"https://docs.astral.sh/{source}/{slug}.md",
        title=title,
        body=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
    path = corpus_dir / source / f"{slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_document(document, fetched_at=_FETCHED_AT), encoding="utf-8")
    return path


def _temp_artifacts(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir() if path.name.startswith(".") and ".tmp" in path.name
    )


def _section_rows(index_db: Path) -> list[tuple[object, ...]]:
    connection = duckdb.connect(str(index_db), read_only=True)
    try:
        return cast(
            list[tuple[object, ...]],
            connection.execute(
                "SELECT section_id, source, slug, url, doc_title, heading, "
                "heading_level, body, local_path, content_hash "
                "FROM sections ORDER BY source, slug, section_id"
            ).fetchall(),
        )
    finally:
        connection.close()


def _assert_unavailable(exc_info: pytest.ExceptionInfo[IndexOperationError]) -> None:
    assert exc_info.value.exit_code == 69


def test_build_index_empty_corpus_returns_empty_batch(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 3
    assert result.documents_indexed == 0
    assert result.sections_indexed == 0
    assert result.errors == 0
    assert result.parquet_path is None
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_build_index_skips_hidden_entries(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "visible", title="Visible")
    hidden_source = corpus_dir / ".hidden"
    hidden_source.mkdir()
    (hidden_source / "page.md").write_text("ignored", encoding="utf-8")
    (corpus_dir / "uv" / ".hidden.md").write_text("ignored", encoding="utf-8")
    (corpus_dir / ".DS_Store").write_text("ignored", encoding="utf-8")
    (corpus_dir / "uv" / "notes.txt").write_text("ignored", encoding="utf-8")

    result = build_index(corpus_dir, tmp_path / "index.duckdb")

    assert result.exit_code == 0
    assert result.documents_indexed == 1
    rows = _section_rows(tmp_path / "index.duckdb")
    assert [row[2] for row in rows] == ["visible"]


def test_build_index_missing_corpus_exits_usage(tmp_path: Path) -> None:
    with pytest.raises(IndexOperationError) as exc_info:
        build_index(tmp_path / "missing", tmp_path / "index.duckdb")
    assert exc_info.value.exit_code == 64


@pytest.mark.parametrize(
    "target",
    [
        "index_parent_missing",
        "index_is_directory",
        "parquet_parent_missing",
        "parquet_is_directory",
    ],
)
def test_build_index_rejects_invalid_writable_targets(tmp_path: Path, target: str) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    parquet_path: Path | None = None
    if target == "index_parent_missing":
        index_db = tmp_path / "missing" / "index.duckdb"
    elif target == "index_is_directory":
        index_db.mkdir()
    elif target == "parquet_parent_missing":
        parquet_path = tmp_path / "missing" / "sections.parquet"
    else:
        parquet_path = tmp_path / "sections.parquet"
        parquet_path.mkdir()

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db, parquet_path=parquet_path)
    assert exc_info.value.exit_code == 64


def test_build_index_rejects_parquet_equal_to_index(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db, parquet_path=index_db)
    assert exc_info.value.exit_code == 64
    assert not index_db.exists()


def test_build_index_records_sections_and_relative_local_path(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(
        corpus_dir,
        "uv",
        "page",
        title="Page Title",
        body=(
            "Preamble text for the page.\n"
            "\n"
            "# First Section\n"
            "\n"
            "First body text.\n"
            "\n"
            "## Second Section\n"
            "\n"
            "Second body text.\n"
        ),
    )
    index_db = tmp_path / "index.duckdb"

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 0
    assert result.documents_indexed == 1
    assert result.sections_indexed == 3
    assert result.errors == 0
    rows = _section_rows(index_db)
    assert [row[0] for row in rows] == ["uv:page:0000", "uv:page:0001", "uv:page:0002"]
    assert [row[6] for row in rows] == [1, 1, 2]
    assert all(row[8] == "uv/page.md" for row in rows)
    assert all(row[7] for row in rows)
    assert all(len(cast(str, row[9])) == 64 for row in rows)


def test_sections_schema_matches_contract(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    connection = duckdb.connect(str(index_db), read_only=True)
    try:
        described = cast(
            list[tuple[str, str, str, str, str, str]],
            connection.execute("DESCRIBE sections").fetchall(),
        )
        assert tuple((row[0], row[1], row[2]) for row in described) == (
            ("section_id", "VARCHAR", "NO"),
            ("source", "VARCHAR", "NO"),
            ("slug", "VARCHAR", "NO"),
            ("url", "VARCHAR", "NO"),
            ("doc_title", "VARCHAR", "NO"),
            ("heading", "VARCHAR", "NO"),
            ("heading_level", "INTEGER", "NO"),
            ("body", "VARCHAR", "NO"),
            ("local_path", "VARCHAR", "NO"),
            ("content_hash", "VARCHAR", "NO"),
        )
        constraints = cast(
            list[tuple[str, str, list[str]]],
            connection.execute(
                "SELECT constraint_type, constraint_text, constraint_column_names "
                "FROM duckdb_constraints() WHERE table_name = 'sections'"
            ).fetchall(),
        )
    finally:
        connection.close()

    by_column: dict[str, list[tuple[str, str]]] = {}
    for kind, text, columns in constraints:
        for column in columns:
            by_column.setdefault(column, []).append((kind, text))
    expected_checks = {
        "section_id": "length(section_id) > 0",
        "source": "length(source) > 0",
        "slug": "length(slug) > 0",
        "url": "starts_with(url, 'https://')",
        "doc_title": "length(doc_title) > 0",
        "heading": "length(heading) > 0",
        "heading_level": "heading_level BETWEEN 1 AND 3",
        "body": "length(body) > 0",
        "local_path": "ends_with(local_path, '.md')",
        "content_hash": "length(content_hash) = 64",
    }
    for column, fragment in expected_checks.items():
        entries = by_column[column]
        assert any(kind == "NOT NULL" for kind, _ in entries)
        assert any(kind == "CHECK" and fragment in text.replace('"', "") for kind, text in entries)
    assert ("PRIMARY KEY", "PRIMARY KEY(section_id)") in by_column["section_id"]


def test_offline_fts_configuration_is_explicit(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    connection = index_module._connect(index_db, read_only=True)
    try:
        settings = cast(
            tuple[list[str], bool],
            connection.execute(
                "SELECT current_setting('extension_directories'), "
                "current_setting('autoinstall_known_extensions')"
            ).fetchone(),
        )
        assert settings == ([str(index_module._extension_directory())], False)
        extensions = cast(
            list[tuple[str, bool, bool]],
            connection.execute(
                "SELECT extension_name, loaded, installed FROM duckdb_extensions() "
                "WHERE extension_name = 'fts'"
            ).fetchall(),
        )
        assert extensions == [("fts", True, True)]
    finally:
        connection.close()


def test_missing_extension_directory_exits_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")
    monkeypatch.setattr(
        index_module, "_extension_directory", lambda: tmp_path / "missing-extensions"
    )

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db)
    _assert_unavailable(exc_info)
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_load_fts_failure_cleans_temp_and_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    def fail_load(_connection: duckdb.DuckDBPyConnection) -> NoReturn:
        raise duckdb.Error("load failed")

    monkeypatch.setattr(index_module, "_load_fts", fail_load)

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db)
    _assert_unavailable(exc_info)
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_fts_creation_failure_cleans_temp_and_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    def fail_create(_connection: duckdb.DuckDBPyConnection) -> NoReturn:
        raise duckdb.Error("fts creation failed")

    monkeypatch.setattr(index_module, "_create_fts_index", fail_create)

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db)
    _assert_unavailable(exc_info)
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_index_replace_failure_cleans_temp_and_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    def fail_replace(_source: Path, _target: Path) -> NoReturn:
        raise OSError("replace failed")

    monkeypatch.setattr(index_module, "_atomic_replace", fail_replace)

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db)
    _assert_unavailable(exc_info)
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_keyboard_interrupt_cleans_temp_and_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    def interrupt(_connection: duckdb.DuckDBPyConnection) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(index_module, "_create_fts_index", interrupt)

    with pytest.raises(KeyboardInterrupt):
        build_index(corpus_dir, index_db)
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_parquet_export_round_trips(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(
        corpus_dir,
        "ty",
        "z-page",
        title="Zed",
        body="# Zed\n\nContent for the zed page.\n",
    )
    _write_doc(
        corpus_dir,
        "uv",
        "a-page",
        title="Alpha",
        body="# Alpha\n\nContent for the alpha page.\n",
    )
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"

    result = build_index(corpus_dir, index_db, parquet_path=parquet_path)

    assert result.exit_code == 0
    assert result.parquet_path == parquet_path
    assert parquet_path.is_file()
    assert _temp_artifacts(tmp_path) == []
    connection = duckdb.connect()
    try:
        described = cast(
            list[tuple[str, str, str, str, str, str]],
            connection.execute(f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')").fetchall(),
        )
        assert tuple(row[0] for row in described) == _INDEX_COLUMNS
        assert tuple(row[1] for row in described) == (
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
            "INTEGER",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
        )
        rows = cast(
            list[tuple[object, ...]],
            connection.execute(
                f"SELECT * FROM read_parquet('{parquet_path}') ORDER BY source, slug, section_id"
            ).fetchall(),
        )
    finally:
        connection.close()
    assert [row[1] for row in rows] == ["ty", "uv"]
    assert all(cast(str, row[8]).endswith(".md") for row in rows)


def test_parquet_export_escapes_single_quote_in_path(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    parquet_path = tmp_path / "o'brien.parquet"

    result = build_index(
        corpus_dir,
        tmp_path / "index.duckdb",
        parquet_path=parquet_path,
    )

    assert result.exit_code == 0
    assert result.parquet_path == parquet_path
    assert parquet_path.is_file()


def test_parquet_copy_failure_keeps_new_index_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page", body="# Old\n\nOld body text for the page.\n")
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    build_index(corpus_dir, index_db)

    _write_doc(corpus_dir, "uv", "page", body="# New\n\nNew body text for the page.\n")

    def fail_copy(_connection: duckdb.DuckDBPyConnection, temp_path: Path) -> NoReturn:
        temp_path.write_bytes(b"partial")
        raise duckdb.Error("copy failed")

    monkeypatch.setattr(index_module, "_copy_parquet", fail_copy)

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db, parquet_path=parquet_path)
    _assert_unavailable(exc_info)
    assert "New body text" in cast(str, _section_rows(index_db)[0][7])
    assert not parquet_path.exists()
    assert _temp_artifacts(tmp_path) == []


def test_parquet_replace_failure_keeps_new_index_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page", body="# Old\n\nOld body text for the page.\n")
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    build_index(corpus_dir, index_db)
    _write_doc(corpus_dir, "uv", "page", body="# New\n\nNew body text for the page.\n")
    real_replace = index_module._atomic_replace

    def fail_parquet_replace(source: Path, target: Path) -> None:
        if target == parquet_path:
            raise OSError("parquet replace failed")
        real_replace(source, target)

    monkeypatch.setattr(index_module, "_atomic_replace", fail_parquet_replace)

    with pytest.raises(IndexOperationError) as exc_info:
        build_index(corpus_dir, index_db, parquet_path=parquet_path)
    _assert_unavailable(exc_info)
    assert "New body text" in cast(str, _section_rows(index_db)[0][7])
    assert not parquet_path.exists()
    assert _temp_artifacts(tmp_path) == []


def test_partial_document_errors_are_isolated(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "good")
    bad = _write_doc(corpus_dir, "uv", "bad")
    bad.write_text(
        bad.read_text(encoding="utf-8").replace('content_hash: "', 'content_hash: "0'),
        encoding="utf-8",
    )
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"

    result = build_index(corpus_dir, index_db, parquet_path=parquet_path)

    assert result.exit_code == 1
    assert result.documents_indexed == 1
    assert result.errors == 1
    assert result.parquet_path == parquet_path
    assert parquet_path.is_file()
    rows = _section_rows(index_db)
    assert [row[2] for row in rows] == ["good"]


def test_all_invalid_documents_leave_existing_index_untouched(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    bad = _write_doc(corpus_dir, "uv", "bad")
    bad.write_text("not frontmatter\n", encoding="utf-8")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 1
    assert result.documents_indexed == 0
    assert result.sections_indexed == 0
    assert result.errors == 1
    assert result.parquet_path is None
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def test_unreadable_document_is_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "good")
    bad = _write_doc(corpus_dir, "uv", "bad")
    index_db = tmp_path / "index.duckdb"
    real_read = index_module._read_text

    def read_text(path: Path) -> str:
        if path == bad:
            raise OSError("unreadable")
        return real_read(path)

    monkeypatch.setattr(index_module, "_read_text", read_text)

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 69
    assert result.documents_indexed == 1
    assert result.errors == 1
    assert [row[2] for row in _section_rows(index_db)] == ["good"]


def test_unreadable_document_only_leaves_existing_index_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "bad")
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"existing-index")

    def read_text(_path: Path) -> NoReturn:
        raise OSError("unreadable")

    monkeypatch.setattr(index_module, "_read_text", read_text)

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 69
    assert result.documents_indexed == 0
    assert result.errors == 1
    assert index_db.read_bytes() == b"existing-index"
    assert _temp_artifacts(tmp_path) == []


def _mutate_source(text: str) -> str:
    return text.replace('source: "uv"', 'source: "ruff"')


def _mutate_url(text: str) -> str:
    return text.replace(
        'url: "https://docs.astral.sh/uv/page.md"',
        'url: "http://docs.astral.sh/uv/page.md"',
    )


def _mutate_body(text: str) -> str:
    return text.replace("Body for", "Changed body for")


def _mutate_title(text: str) -> str:
    return text.replace('title: "Document Title"', 'title: "A\\nB"')


@pytest.mark.parametrize(
    "mutator",
    [_mutate_source, _mutate_url, _mutate_body, _mutate_title],
)
def test_invalid_documents_are_isolated(tmp_path: Path, mutator: Callable[[str], str]) -> None:
    corpus_dir = tmp_path / "corpus"
    path = _write_doc(corpus_dir, "uv", "page")
    path.write_text(mutator(path.read_text(encoding="utf-8")), encoding="utf-8")
    index_db = tmp_path / "index.duckdb"

    result = build_index(corpus_dir, index_db)

    assert result.exit_code == 1
    assert result.documents_indexed == 0
    assert result.errors == 1
    assert not index_db.exists()


def test_invalid_source_directory_is_skipped(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "good")
    invalid_source = corpus_dir / "Bad Source"
    invalid_source.mkdir()
    (invalid_source / "page.md").write_text("ignored", encoding="utf-8")

    result = build_index(corpus_dir, tmp_path / "index.duckdb")

    assert result.exit_code == 0
    assert result.documents_indexed == 1


def test_unmanifested_source_directories_are_indexed(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    _write_doc(corpus_dir, "other", "page")

    result = build_index(corpus_dir, tmp_path / "index.duckdb")

    assert result.exit_code == 0
    assert result.documents_indexed == 2
    rows = _section_rows(tmp_path / "index.duckdb")
    assert [row[1] for row in rows] == ["other", "uv"]


def test_search_is_conjunctive_and_ordered(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(
        corpus_dir,
        "uv",
        "rule",
        title="unused-import (F401)",
        body="# unused-import (F401)\n\nUse F401 with --no-index safely.\n",
    )
    _write_doc(
        corpus_dir,
        "uv",
        "config",
        title="Config",
        body="# Config\n\nSet trust_env for pyproject.toml.\n",
    )
    _write_doc(
        corpus_dir,
        "ty",
        "near",
        title="Near",
        body="# Near\n\nTokens F4010 and trust_envx and pyproject only and index.\n",
    )
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    hits = search_index(index_db, "F401")
    assert [hit.slug for hit in hits] == ["rule"]
    assert list(hits) == sorted(hits, key=lambda hit: (-hit.score, hit.section_id))
    assert search_index(index_db, "F401 trust_env") == ()
    assert [hit.slug for hit in search_index(index_db, "trust_env")] == ["config"]
    assert [hit.slug for hit in search_index(index_db, "pyproject.toml")] == ["config"]
    assert [hit.slug for hit in search_index(index_db, "--no-index")] == ["rule"]
    assert search_index(index_db, "F401", source="ty") == ()
    assert len(search_index(index_db, "F401", limit=1)) == 1


def test_search_orders_multiple_hits(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(
        corpus_dir,
        "uv",
        "a",
        body="# A\n\nneedle needle needle needle in this section.\n",
    )
    _write_doc(
        corpus_dir,
        "uv",
        "b",
        body="# B\n\nneedle appears only once in this section.\n",
    )
    _write_doc(
        corpus_dir,
        "ty",
        "c",
        body="# C\n\nneedle also appears once in this other section.\n",
    )
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    hits = search_index(index_db, "needle")

    assert len(hits) == 3
    assert list(hits) == sorted(hits, key=lambda hit: (-hit.score, hit.section_id))
    assert hits[0].slug == "a"


def test_search_punctuation_only_query_returns_zero_hits(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    assert search_index(index_db, "---") == ()
    assert search_index(index_db, "???") == ()


def test_search_does_not_stem(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(
        corpus_dir,
        "uv",
        "config",
        body="# Config\n\nYou can configure the project here.\n",
    )
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)

    assert search_index(index_db, "configuring") == ()


def test_search_missing_index_exits_usage(tmp_path: Path) -> None:
    with pytest.raises(IndexOperationError) as exc_info:
        search_index(tmp_path / "missing.duckdb", "query")
    assert exc_info.value.exit_code == 64


def test_search_without_fts_index_exits_unavailable(tmp_path: Path) -> None:
    index_db = tmp_path / "index.duckdb"
    connection = duckdb.connect(str(index_db))
    try:
        connection.execute(
            "CREATE TABLE sections (section_id VARCHAR, source VARCHAR, slug VARCHAR, "
            "url VARCHAR, doc_title VARCHAR, heading VARCHAR, heading_level INTEGER, "
            "body VARCHAR, local_path VARCHAR, content_hash VARCHAR)"
        )
    finally:
        connection.close()

    with pytest.raises(IndexOperationError) as exc_info:
        search_index(index_db, "query")
    _assert_unavailable(exc_info)


def test_search_uses_read_only_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page", body="# Page\n\nSearchable body text.\n")
    index_db = tmp_path / "index.duckdb"
    build_index(corpus_dir, index_db)
    real_connect = duckdb.connect
    calls: list[bool] = []

    def recording_connect(
        database: str | Path = ":memory:",
        read_only: bool = False,
        config: dict[str, _DuckDbConfigValue] | None = None,
    ) -> duckdb.DuckDBPyConnection:
        calls.append(read_only)
        return real_connect(database, read_only=read_only, config=config)

    monkeypatch.setattr(duckdb, "connect", recording_connect)

    hits = search_index(index_db, "Searchable")

    assert len(hits) == 1
    assert calls == [True]


def test_search_and_build_do_not_use_sqlite_or_sockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "uv", "page")
    index_db = tmp_path / "index.duckdb"

    def forbidden(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("offline index/search must not open sockets or SQLite")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(sqlite3, "connect", forbidden)

    assert build_index(corpus_dir, index_db).exit_code == 0
    assert search_index(index_db, "Document").__len__() == 1


def test_search_hit_model_fields_are_exact() -> None:
    assert set(SearchHit.model_fields) == {
        "section_id",
        "source",
        "slug",
        "url",
        "doc_title",
        "heading",
        "heading_level",
        "body",
        "local_path",
        "score",
    }
    with pytest.raises(ValidationError):
        SearchHit(
            section_id="uv:page:0000",
            source="uv",
            slug="page",
            url="https://docs.astral.sh/uv/page.md",
            doc_title="Title",
            heading="Heading",
            heading_level=4,
            body="Body",
            local_path="uv/page.md",
            score=1.0,
        )
