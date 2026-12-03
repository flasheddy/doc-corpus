"""SQLite schema, read-only inspection, and commit-plan tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import cast

import pytest

from doc_corpus import state as state_module
from doc_corpus.exit_codes import EXIT_UNAVAILABLE
from doc_corpus.state import (
    SourceWrite,
    StateError,
    SyncRunDraft,
    UrlRow,
    commit_sync_plan,
    initialize_state_db,
    read_referenced_paths,
    read_source_cache,
    read_state_summary,
)

_TIMESTAMP = "2026-12-02T12:00:00Z"
_ENTRY_URL = "https://docs.astral.sh/uv/llms.txt"


def _initialize(tmp_path: Path) -> Path:
    path = tmp_path / "state.db"
    initialize_state_db(path)
    return path


def _url(
    *,
    url: str = "https://docs.astral.sh/uv/page.md",
    slug: str = "page",
    status: str = "active",
    http_status: int | None = 200,
    etag: str | None = '"v1"',
    last_modified: str | None = None,
    content_hash: str | None = "a" * 64,
    local_path: str | None = "uv/page.md",
    last_fetched_at: str = _TIMESTAMP,
    error_message: str | None = None,
) -> UrlRow:
    return UrlRow(
        url=url,
        source="uv",
        slug=slug,
        status=status,
        http_status=http_status,
        etag=etag,
        last_modified=last_modified,
        content_hash=content_hash,
        local_path=local_path,
        last_fetched_at=last_fetched_at,
        error_message=error_message,
    )


def _source_write(
    *,
    url_rows: tuple[UrlRow, ...] = (),
    stale_urls: tuple[str, ...] = (),
    superseded_slugs: tuple[str, ...] = (),
    discovery_succeeded: bool = True,
) -> SourceWrite:
    return SourceWrite(
        name="uv",
        discovery="llms_txt",
        entry_url=_ENTRY_URL,
        format="markdown",
        last_synced_at=_TIMESTAMP,
        discovery_succeeded=discovery_succeeded,
        url_rows=url_rows,
        stale_urls=stale_urls,
        superseded_slugs=superseded_slugs,
    )


def _run_draft(*, exit_code: int = 0) -> SyncRunDraft:
    return SyncRunDraft(
        started_at=_TIMESTAMP,
        finished_at=_TIMESTAMP,
        sources_requested='["uv"]',
        fetched_count=0,
        not_modified_count=0,
        stale_count=0,
        error_count=0,
        exit_code=exit_code,
    )


def _table_info(path: Path, table: str) -> list[tuple[object, ...]]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute(f"PRAGMA table_info({table})").fetchall()
    finally:
        connection.close()


def _fetchone(path: Path, query: str) -> tuple[object, ...] | None:
    connection = sqlite3.connect(path)
    try:
        return connection.execute(query).fetchone()
    finally:
        connection.close()


def test_schema_has_exact_columns_and_types(tmp_path: Path) -> None:
    path = _initialize(tmp_path)

    assert [(row[1], row[2], row[3], row[5]) for row in _table_info(path, "sources")] == [
        ("name", "TEXT", 1, 1),
        ("discovery", "TEXT", 1, 0),
        ("entry_url", "TEXT", 1, 0),
        ("format", "TEXT", 1, 0),
        ("last_synced_at", "TEXT", 1, 0),
    ]
    assert [(row[1], row[2], row[3], row[5]) for row in _table_info(path, "urls")] == [
        ("url", "TEXT", 1, 1),
        ("source", "TEXT", 1, 0),
        ("slug", "TEXT", 1, 0),
        ("status", "TEXT", 1, 0),
        ("http_status", "INTEGER", 0, 0),
        ("etag", "TEXT", 0, 0),
        ("last_modified", "TEXT", 0, 0),
        ("content_hash", "TEXT", 0, 0),
        ("local_path", "TEXT", 0, 0),
        ("last_fetched_at", "TEXT", 1, 0),
        ("error_message", "TEXT", 0, 0),
    ]
    assert [(row[1], row[2], row[3], row[5]) for row in _table_info(path, "sync_runs")] == [
        ("run_id", "INTEGER", 0, 1),
        ("started_at", "TEXT", 1, 0),
        ("finished_at", "TEXT", 1, 0),
        ("sources_requested", "TEXT", 1, 0),
        ("fetched_count", "INTEGER", 1, 0),
        ("not_modified_count", "INTEGER", 1, 0),
        ("stale_count", "INTEGER", 1, 0),
        ("pruned_count", "INTEGER", 1, 0),
        ("error_count", "INTEGER", 1, 0),
        ("exit_code", "INTEGER", 1, 0),
    ]
    assert _fetchone(path, "PRAGMA user_version") == (1,)


def test_schema_has_strict_tables_and_indexes(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    connection = sqlite3.connect(path)
    try:
        definitions = {
            row[0]: row[1]
            for row in connection.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert all("STRICT" in definition for definition in definitions.values())
        indexes = {
            row[1]: row for row in connection.execute("PRAGMA index_list('urls')").fetchall()
        }
        active_index = indexes["idx_urls_active_source_slug"]
        assert active_index[2] == 1
        assert active_index[4] == 1
        assert indexes["idx_urls_source_status"][2] == 0
        assert [
            row[2]
            for row in connection.execute(
                "PRAGMA index_info('idx_urls_active_source_slug')"
            ).fetchall()
        ] == ["source", "slug"]
        sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'idx_urls_active_source_slug'"
        ).fetchone()[0]
        assert "WHERE status = 'active'" in sql
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    finally:
        connection.close()


def test_foreign_keys_cascade(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("uv", "llms_txt", _ENTRY_URL, "markdown", _TIMESTAMP),
        )
        connection.execute(
            "INSERT INTO urls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "https://docs.astral.sh/uv/page.md",
                "uv",
                "page",
                "active",
                200,
                None,
                None,
                "a" * 64,
                "uv/page.md",
                _TIMESTAMP,
                None,
            ),
        )
        connection.execute("DELETE FROM sources WHERE name = 'uv'")
        assert connection.execute("SELECT COUNT(*) FROM urls").fetchone() == (0,)
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("statement", "parameters"),
    [
        (
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("", "llms_txt", _ENTRY_URL, "markdown", _TIMESTAMP),
        ),
        (
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("uv", "unknown", _ENTRY_URL, "markdown", _TIMESTAMP),
        ),
        (
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("uv", "llms_txt", "http://docs.astral.sh/uv/", "markdown", _TIMESTAMP),
        ),
        (
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("uv", "llms_txt", _ENTRY_URL, "pdf", _TIMESTAMP),
        ),
        (
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
            ("uv", "llms_txt", _ENTRY_URL, "markdown", ""),
        ),
    ],
)
def test_sources_checks_reject_invalid_rows(
    tmp_path: Path,
    statement: str,
    parameters: tuple[object, ...],
) -> None:
    path = _initialize(tmp_path)
    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(statement, parameters)
    finally:
        connection.close()


def _insert_source(connection: sqlite3.Connection) -> None:
    connection.execute(
        "INSERT INTO sources VALUES (?, ?, ?, ?, ?)",
        ("uv", "llms_txt", _ENTRY_URL, "markdown", _TIMESTAMP),
    )


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"url": "http://docs.astral.sh/uv/page.md"}, sqlite3.IntegrityError),
        ({"source": "missing"}, sqlite3.IntegrityError),
        ({"slug": ""}, sqlite3.IntegrityError),
        ({"status": "unknown"}, sqlite3.IntegrityError),
        ({"content_hash": "abc"}, sqlite3.IntegrityError),
        ({"last_fetched_at": ""}, sqlite3.IntegrityError),
    ],
)
def test_urls_checks_reject_invalid_rows(
    tmp_path: Path,
    overrides: dict[str, str | int | None],
    expected_error: type[Exception],
) -> None:
    path = _initialize(tmp_path)
    row = _url()
    values: dict[str, str | int | None] = {
        "url": row.url,
        "source": row.source,
        "slug": row.slug,
        "status": row.status,
        "http_status": row.http_status,
        "etag": row.etag,
        "last_modified": row.last_modified,
        "content_hash": row.content_hash,
        "local_path": row.local_path,
        "last_fetched_at": row.last_fetched_at,
        "error_message": row.error_message,
    }
    values.update(overrides)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        _insert_source(connection)
        with pytest.raises(expected_error):
            connection.execute(
                "INSERT INTO urls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(values.values()),
            )
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"fetched_count": -1}, sqlite3.IntegrityError),
        ({"not_modified_count": -1}, sqlite3.IntegrityError),
        ({"stale_count": -1}, sqlite3.IntegrityError),
        ({"pruned_count": -1}, sqlite3.IntegrityError),
        ({"error_count": -1}, sqlite3.IntegrityError),
        ({"exit_code": 64}, sqlite3.IntegrityError),
    ],
)
def test_sync_runs_checks_reject_invalid_rows(
    tmp_path: Path,
    overrides: dict[str, object],
    expected_error: type[Exception],
) -> None:
    path = _initialize(tmp_path)
    values: dict[str, object] = {
        "started_at": _TIMESTAMP,
        "finished_at": _TIMESTAMP,
        "sources_requested": '["uv"]',
        "fetched_count": 0,
        "not_modified_count": 0,
        "stale_count": 0,
        "pruned_count": 0,
        "error_count": 0,
        "exit_code": 0,
    }
    values.update(overrides)
    connection = sqlite3.connect(path)
    try:
        with pytest.raises(expected_error):
            connection.execute(
                "INSERT INTO sync_runs "
                "(started_at, finished_at, sources_requested, fetched_count, "
                "not_modified_count, stale_count, pruned_count, error_count, exit_code) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(values.values()),
            )
    finally:
        connection.close()


def test_initialize_is_idempotent(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    initialize_state_db(path)
    assert _fetchone(path, "PRAGMA user_version") == (1,)


def test_unsupported_user_version_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA user_version = 2")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(StateError) as exc_info:
        initialize_state_db(path)
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    with pytest.raises(StateError):
        read_state_summary(path)


def test_version_one_missing_table_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(StateError) as exc_info:
        initialize_state_db(path)
    assert exc_info.value.exit_code == EXIT_UNAVAILABLE


def test_missing_state_file_is_empty_without_opening_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "missing.db"

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("missing state must not open SQLite")

    monkeypatch.setattr(state_module.sqlite3, "connect", forbidden)
    assert read_source_cache(path, "uv") == {}
    summary = read_state_summary(path)
    assert summary.total_sources == 0
    assert summary.active_urls == 0
    assert summary.last_sync_at is None
    assert read_referenced_paths(path, "uv") == frozenset()


def test_readonly_connection_uses_escaped_mode_ro_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "odd%?#"
    directory.mkdir()
    path = directory / "state.db"
    initialize_state_db(path)
    real_connect = sqlite3.connect
    calls: list[tuple[str, bool]] = []

    def recording_connect(database: str, *, uri: bool = False) -> sqlite3.Connection:
        calls.append((database, uri))
        return real_connect(database, uri=uri)

    monkeypatch.setattr(state_module.sqlite3, "connect", recording_connect)
    read_state_summary(path)

    assert len(calls) == 1
    database, uri = calls[0]
    assert uri is True
    assert database.startswith("file:")
    assert database.endswith("?mode=ro")
    assert "%25" in database
    assert "%3F" in database
    assert "%23" in database
    assert "immutable" not in database


def test_readonly_connection_never_applies_write_pragmas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _initialize(tmp_path)

    def forbidden(_connection: sqlite3.Connection) -> None:
        raise AssertionError("read-only inspection must not configure a writer")

    monkeypatch.setattr(state_module, "_configure_write_connection", forbidden)
    assert read_state_summary(path).total_sources == 0


def test_commit_plan_upserts_and_reports_summary(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    plan = _source_write(url_rows=(_url(),))

    result = commit_sync_plan(path, (plan,), _run_draft(), prune=False)

    assert result.pruned_counts == {"uv": 0}
    assert result.pruned_paths == {"uv": ()}
    cache = read_source_cache(path, "uv")
    assert cache["https://docs.astral.sh/uv/page.md"] == _url()
    summary = read_state_summary(path)
    assert summary.total_sources == 1
    assert summary.active_urls == 1
    assert summary.stale_urls == 0
    assert summary.error_urls == 0
    assert summary.last_sync_at == _TIMESTAMP


def test_commit_plan_marks_stale_and_clears_superseded_local_path(
    tmp_path: Path,
) -> None:
    path = _initialize(tmp_path)
    old_url = "https://docs.astral.sh/uv/old.md"
    first = _source_write(
        url_rows=(_url(url=old_url, slug="page", local_path="uv/page.md"),),
    )
    commit_sync_plan(path, (first,), _run_draft(), prune=False)

    new_url = "https://docs.astral.sh/uv/new.md"
    second = _source_write(
        url_rows=(_url(url=new_url, slug="page", local_path="uv/page.md"),),
        stale_urls=(old_url,),
        superseded_slugs=("page",),
    )
    commit_sync_plan(path, (second,), _run_draft(), prune=False)

    cache = read_source_cache(path, "uv")
    assert cache[old_url].status == "stale"
    assert cache[old_url].local_path is None
    assert cache[new_url].status == "active"


def test_prune_deletes_only_stale_rows_and_reports_paths(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    active_url = "https://docs.astral.sh/uv/active.md"
    stale_url = "https://docs.astral.sh/uv/stale.md"
    error_url = "https://docs.astral.sh/uv/error.md"
    first = _source_write(
        url_rows=(
            _url(url=active_url, slug="active", local_path="uv/active.md"),
            _url(url=stale_url, slug="stale", local_path="uv/stale.md"),
            _url(
                url=error_url,
                slug="error",
                status="error",
                local_path="uv/error.md",
                error_message="boom",
            ),
        ),
    )
    commit_sync_plan(path, (first,), _run_draft(), prune=False)

    second = _source_write(
        stale_urls=(stale_url,),
        url_rows=(_url(url=active_url, slug="active", local_path="uv/active.md"),),
    )
    result = commit_sync_plan(path, (second,), _run_draft(), prune=True)

    assert result.pruned_counts == {"uv": 1}
    assert result.pruned_paths == {"uv": ("uv/stale.md",)}
    cache = read_source_cache(path, "uv")
    assert set(cache) == {active_url, error_url}
    assert cache[error_url].status == "error"
    assert cache[error_url].local_path == "uv/error.md"
    assert read_referenced_paths(path, "uv") == frozenset({"uv/active.md", "uv/error.md"})


def test_commit_failure_rolls_back_and_keeps_existing_rows(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    first = _source_write(url_rows=(_url(),))
    commit_sync_plan(path, (first,), _run_draft(), prune=False)

    real_commit = state_module._commit

    def failing_commit(_connection: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("injected commit failure")

    state_module._commit = failing_commit
    try:
        new_url = "https://docs.astral.sh/uv/next.md"
        second = _source_write(
            url_rows=(_url(url=new_url, slug="next", local_path="uv/next.md"),),
        )
        with pytest.raises(StateError) as exc_info:
            commit_sync_plan(path, (second,), _run_draft(), prune=False)
    finally:
        state_module._commit = real_commit

    assert exc_info.value.exit_code == EXIT_UNAVAILABLE
    cache = read_source_cache(path, "uv")
    assert set(cache) == {"https://docs.astral.sh/uv/page.md"}
    assert _fetchone(path, "SELECT COUNT(*) FROM sync_runs") == (1,)


def test_commit_keyboard_interrupt_rolls_back(tmp_path: Path) -> None:
    path = _initialize(tmp_path)
    first = _source_write(url_rows=(_url(),))
    commit_sync_plan(path, (first,), _run_draft(), prune=False)

    def interrupted_commit(_connection: sqlite3.Connection) -> None:
        raise KeyboardInterrupt

    real_commit = state_module._commit
    state_module._commit = interrupted_commit
    try:
        new_url = "https://docs.astral.sh/uv/next.md"
        second = _source_write(
            url_rows=(_url(url=new_url, slug="next", local_path="uv/next.md"),),
        )
        with pytest.raises(KeyboardInterrupt):
            commit_sync_plan(path, (second,), _run_draft(), prune=False)
    finally:
        state_module._commit = real_commit

    assert set(read_source_cache(path, "uv")) == {"https://docs.astral.sh/uv/page.md"}


def test_commit_closes_connection_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _initialize(tmp_path)
    real_connect_write = state_module._connect_write

    class TrackedConnection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection
            self.closed = False

        def __getattr__(self, name: str) -> object:
            return getattr(self.connection, name)

        def close(self) -> None:
            self.closed = True
            self.connection.close()

    opened: list[TrackedConnection] = []

    def tracking_connect_write(target: Path) -> sqlite3.Connection:
        wrapper = TrackedConnection(real_connect_write(target))
        opened.append(wrapper)
        return cast(sqlite3.Connection, wrapper)

    def failing_commit(_connection: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("injected commit failure")

    monkeypatch.setattr(state_module, "_connect_write", tracking_connect_write)
    monkeypatch.setattr(state_module, "_commit", failing_commit)

    with pytest.raises(StateError):
        commit_sync_plan(path, (_source_write(url_rows=(_url(),)),), _run_draft(), prune=False)

    assert opened
    assert all(wrapper.closed for wrapper in opened)
