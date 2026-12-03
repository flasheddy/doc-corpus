"""Offline sync orchestration, prune ordering, and status inventory tests."""

from __future__ import annotations

import socket
import sqlite3
from collections.abc import Callable
from pathlib import Path

import duckdb
import httpx
import pytest
from conftest import RequestRecorder

from doc_corpus import boundary
from doc_corpus import state as state_module
from doc_corpus import sync as sync_module
from doc_corpus.config import CorpusConfig, OutputPaths, SettingsConfig, SourceConfig
from doc_corpus.exit_codes import EXIT_EMPTY_BATCH
from doc_corpus.extract import parse_document
from doc_corpus.index import IndexOperationError, IndexResult
from doc_corpus.models import SourceSyncResult, StatusReport, SyncReport
from doc_corpus.state import read_source_cache
from doc_corpus.sync import SyncOperationError, run_status, run_sync

_LLMS_URL = "https://docs.astral.sh/uv/llms.txt"
_TY_LLMS_URL = "https://docs.astral.sh/ty/llms.txt"
_PAGE_URL = "https://docs.astral.sh/uv/page.md"
_OTHER_URL = "https://docs.astral.sh/uv/other.md"


def _page_body(title: str = "Page") -> str:
    return f"# {title}\n\nBody text for {title} with enough detail.\n"


def _llms(*urls: str) -> str:
    lines = ["# Documentation", ""]
    lines.extend(f"- [Page {index}]({url})" for index, url in enumerate(urls, start=1))
    return "\n".join(lines) + "\n"


def _source(
    name: str = "uv",
    *,
    enabled: bool = True,
    entry_url: str = _LLMS_URL,
    include_prefixes: tuple[str, ...] = ("https://docs.astral.sh/uv/",),
    discovery: str = "llms_txt",
    page_format: str = "markdown",
    content_selector: str | None = None,
    min_pages: int = 1,
    max_pages: int = 10,
) -> SourceConfig:
    payload: dict[str, object] = {
        "name": name,
        "enabled": enabled,
        "discovery": discovery,
        "entry_url": entry_url,
        "include_prefixes": include_prefixes,
        "format": page_format,
        "min_pages": min_pages,
        "max_pages": max_pages,
    }
    if content_selector is not None:
        payload["content_selector"] = content_selector
    return SourceConfig.model_validate(payload)


def _config(
    sources: tuple[SourceConfig, ...],
    *,
    allowed_hosts: tuple[str, ...] = ("docs.astral.sh",),
) -> CorpusConfig:
    settings = SettingsConfig.model_validate(
        {
            "user_agent": "doc-corpus-tests/0.1.0",
            "allowed_hosts": list(allowed_hosts),
            "timeout_seconds": 15.0,
            "max_concurrency_per_host": 4,
            "min_interval_seconds": 0.0,
            "max_response_bytes": 5_242_880,
            "corpus_dir": "out/corpus",
            "state_db": "out/state.db",
            "index_db": "out/index.duckdb",
        }
    )
    return CorpusConfig.model_validate({"settings": settings, "sources": sources})


def _paths(tmp_path: Path) -> OutputPaths:
    return OutputPaths(
        corpus_dir=tmp_path / "corpus",
        state_db=tmp_path / "state.db",
        index_db=tmp_path / "index.duckdb",
    )


def _response(body: str, *, content_type: str = "text/markdown") -> httpx.Response:
    return httpx.Response(
        200,
        content=body.encode("utf-8"),
        headers={"content-type": content_type},
    )


def _item_handler(
    llms_url: str,
    llms_text: str,
    pages: dict[str, tuple[str, str]],
    *,
    etags: dict[str, str] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    etag_map = etags or {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == llms_url:
            return _response(llms_text)
        if url not in pages:
            return httpx.Response(404)
        body, content_type = pages[url]
        etag = etag_map.get(url)
        if etag is not None and request.headers.get("if-none-match") == etag:
            return httpx.Response(304)
        headers = {"content-type": content_type}
        if etag is not None:
            headers["etag"] = etag
        return httpx.Response(200, content=body.encode("utf-8"), headers=headers)

    return handler


def _sync_runs(path: Path) -> list[tuple[object, ...]]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute(
            "SELECT started_at, finished_at, sources_requested, fetched_count, "
            "not_modified_count, stale_count, pruned_count, error_count, exit_code "
            "FROM sync_runs ORDER BY run_id"
        ).fetchall()
    finally:
        connection.close()


def _tmp_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*.tmp"))


def test_report_models_have_exact_fields() -> None:
    assert set(SourceSyncResult.model_fields) == {
        "source",
        "discovered",
        "written",
        "not_modified",
        "unchanged",
        "stale",
        "pruned",
        "errors",
        "exit_code",
    }
    assert set(SyncReport.model_fields) == {
        "ok",
        "exit_code",
        "dry_run",
        "indexed",
        "index_exit_code",
        "sources",
    }
    assert set(StatusReport.model_fields) == {
        "ok",
        "exit_code",
        "state_db_exists",
        "corpus_dir_exists",
        "index_db_exists",
        "total_sources",
        "active_urls",
        "stale_urls",
        "error_urls",
        "corpus_files",
        "indexed_sections",
        "last_sync_at",
    }


def test_first_sync_writes_documents_and_commits_state(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL, _OTHER_URL),
        {
            _PAGE_URL: (_page_body("Page"), "text/markdown"),
            _OTHER_URL: (_page_body("Other"), "text/markdown"),
        },
    )
    recorder = RequestRecorder(handler)

    report = run_sync(config, paths, no_index=True, transport=recorder.transport)

    assert report.exit_code == 0
    assert report.ok is True
    assert report.dry_run is False
    assert report.indexed is False
    assert report.index_exit_code is None
    source = report.sources[0]
    assert source == SourceSyncResult(
        source="uv",
        discovered=2,
        written=2,
        not_modified=0,
        unchanged=0,
        stale=0,
        pruned=0,
        errors=0,
        exit_code=0,
    )
    assert (paths.corpus_dir / "uv" / "page.md").is_file()
    assert (paths.corpus_dir / "uv" / "other.md").is_file()
    document = parse_document(
        (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8"),
        slug="page",
    )
    assert document.source == "uv"
    assert document.url == _PAGE_URL
    assert document.title == "Page"
    cache = read_source_cache(paths.state_db, "uv")
    assert cache[_PAGE_URL].status == "active"
    assert cache[_PAGE_URL].http_status == 200
    assert cache[_PAGE_URL].local_path == "uv/page.md"
    runs = _sync_runs(paths.state_db)
    assert len(runs) == 1
    assert runs[0][2:] == ('["uv"]', 2, 0, 0, 0, 0, 0)
    assert _tmp_files(paths.corpus_dir) == []


def test_second_sync_uses_conditional_cache(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    etag = 'W/"v1"'
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
        etags={_PAGE_URL: etag},
    )
    recorder = RequestRecorder(handler)

    assert run_sync(config, paths, no_index=True, transport=recorder.transport).exit_code == 0
    before = parse_document(
        (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8"),
        slug="page",
    )
    recorder.requests.clear()

    report = run_sync(config, paths, no_index=True, transport=recorder.transport)

    assert report.sources[0].not_modified == 1
    assert report.sources[0].written == 0
    after = parse_document(
        (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8"),
        slug="page",
    )
    assert after.fetched_at == before.fetched_at
    page_requests = [request for request in recorder.requests if str(request.url) == _PAGE_URL]
    assert page_requests[0].headers["if-none-match"] == etag
    cache = read_source_cache(paths.state_db, "uv")
    assert cache[_PAGE_URL].http_status == 304
    assert cache[_PAGE_URL].etag == etag
    assert cache[_PAGE_URL].status == "active"


def test_identical_200_preserves_fetched_at_and_counts_unchanged(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    assert (
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler)).exit_code
        == 0
    )
    before_text = (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8")
    before = parse_document(before_text, slug="page")

    report = run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert report.sources[0].written == 0
    assert report.sources[0].unchanged == 1
    after_text = (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8")
    assert after_text == before_text
    assert parse_document(after_text, slug="page").fetched_at == before.fetched_at


def test_changed_200_rewrites_document(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    current = {"body": _page_body("Page")}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == _LLMS_URL:
            return _response(_llms(_PAGE_URL))
        return _response(current["body"])

    assert (
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler)).exit_code
        == 0
    )
    current["body"] = _page_body("Changed")

    report = run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert report.sources[0].written == 1
    assert report.sources[0].unchanged == 0
    assert "Changed" in (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8")


def test_deleted_file_forces_unconditional_self_heal(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
        etags={_PAGE_URL: '"v1"'},
    )
    recorder = RequestRecorder(handler)

    assert run_sync(config, paths, no_index=True, transport=recorder.transport).exit_code == 0
    target = paths.corpus_dir / "uv" / "page.md"
    target.unlink()

    report = run_sync(config, paths, no_index=True, transport=recorder.transport)

    assert report.sources[0].written == 1
    assert target.is_file()
    page_request = next(request for request in recorder.requests if str(request.url) == _PAGE_URL)
    assert "if-none-match" not in page_request.headers


def test_discovery_failure_is_isolated_per_source(tmp_path: Path) -> None:
    config = _config(
        (
            _source(),
            _source(
                name="ty",
                entry_url=_TY_LLMS_URL,
                include_prefixes=("https://docs.astral.sh/ty/",),
            ),
        )
    )
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    report = run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert report.exit_code == 69
    assert [
        (item.source, item.discovered, item.errors, item.exit_code) for item in report.sources
    ] == [
        ("uv", 1, 0, 0),
        ("ty", 0, 1, 69),
    ]
    assert set(read_source_cache(paths.state_db, "uv")) == {_PAGE_URL}
    assert read_source_cache(paths.state_db, "ty") == {}
    connection = sqlite3.connect(paths.state_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM sources").fetchone() == (2,)
        assert connection.execute("SELECT exit_code FROM sync_runs").fetchone() == (69,)
    finally:
        connection.close()


def test_prune_removes_stale_files_and_true_orphans_only(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    first_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL, _OTHER_URL),
        {
            _PAGE_URL: (_page_body("Page"), "text/markdown"),
            _OTHER_URL: (_page_body("Other"), "text/markdown"),
        },
    )
    assert (
        run_sync(
            config, paths, no_index=True, transport=httpx.MockTransport(first_handler)
        ).exit_code
        == 0
    )

    source_dir = paths.corpus_dir / "uv"
    (source_dir / "orphan.md").write_text("orphan", encoding="utf-8")
    (source_dir / ".hidden.md").write_text("hidden", encoding="utf-8")
    (source_dir / "directory.md").mkdir()
    (source_dir / "link.md").symlink_to(source_dir / "page.md")

    second_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body("Page"), "text/markdown")},
    )
    report = run_sync(
        config,
        paths,
        prune=True,
        no_index=True,
        transport=httpx.MockTransport(second_handler),
    )

    assert report.exit_code == 0
    assert report.sources[0].stale == 1
    assert report.sources[0].pruned == 1
    assert (source_dir / "page.md").is_file()
    assert not (source_dir / "other.md").exists()
    assert not (source_dir / "orphan.md").exists()
    assert (source_dir / ".hidden.md").is_file()
    assert (source_dir / "directory.md").is_dir()
    assert (source_dir / "link.md").is_symlink()
    assert set(read_source_cache(paths.state_db, "uv")) == {_PAGE_URL}


def test_prune_keeps_error_last_known_good_and_unsynced_sources(
    tmp_path: Path,
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    good_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
        etags={_PAGE_URL: '"v1"'},
    )
    assert (
        run_sync(
            config, paths, no_index=True, transport=httpx.MockTransport(good_handler)
        ).exit_code
        == 0
    )
    before = read_source_cache(paths.state_db, "uv")[_PAGE_URL]

    failing_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {},
    )
    report = run_sync(
        config,
        paths,
        prune=True,
        no_index=True,
        transport=httpx.MockTransport(failing_handler),
    )

    assert report.exit_code == 69
    assert report.sources[0].errors == 1
    target = paths.corpus_dir / "uv" / "page.md"
    assert target.is_file()
    cache = read_source_cache(paths.state_db, "uv")
    assert cache[_PAGE_URL].status == "error"
    assert cache[_PAGE_URL].http_status is None
    assert cache[_PAGE_URL].local_path == "uv/page.md"
    assert cache[_PAGE_URL].etag == '"v1"'
    assert cache[_PAGE_URL].content_hash == before.content_hash
    assert cache[_PAGE_URL].last_modified == before.last_modified

    unsynced = paths.corpus_dir / "ty" / "keep.md"
    unsynced.parent.mkdir(parents=True)
    unsynced.write_text("keep", encoding="utf-8")

    next_handler = _item_handler(
        _LLMS_URL,
        _llms(_OTHER_URL),
        {_OTHER_URL: (_page_body("Other"), "text/markdown")},
    )
    assert (
        run_sync(
            config,
            paths,
            prune=True,
            no_index=True,
            transport=httpx.MockTransport(next_handler),
        ).exit_code
        == 0
    )
    assert target.is_file()
    assert unsynced.is_file()
    assert read_source_cache(paths.state_db, "uv")[_PAGE_URL].status == "error"


def test_dry_run_missing_state_is_read_only(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL, _OTHER_URL),
        {
            _PAGE_URL: (_page_body(), "text/markdown"),
            _OTHER_URL: (_page_body("Other"), "text/markdown"),
        },
    )
    recorder = RequestRecorder(handler)

    report = run_sync(config, paths, dry_run=True, transport=recorder.transport)

    assert report.exit_code == 0
    assert report.dry_run is True
    assert report.indexed is False
    assert report.index_exit_code is None
    assert report.sources[0].discovered == 2
    assert report.sources[0].written == 0
    assert report.sources[0].stale == 0
    assert report.sources[0].errors == 0
    assert [str(request.url) for request in recorder.requests] == [_LLMS_URL]
    assert not paths.state_db.exists()
    assert not paths.corpus_dir.exists()
    assert not paths.index_db.exists()


def test_dry_run_compares_existing_state_without_writes(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    first_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL, _OTHER_URL),
        {
            _PAGE_URL: (_page_body(), "text/markdown"),
            _OTHER_URL: (_page_body("Other"), "text/markdown"),
        },
    )
    assert (
        run_sync(
            config, paths, no_index=True, transport=httpx.MockTransport(first_handler)
        ).exit_code
        == 0
    )
    before = read_source_cache(paths.state_db, "uv")
    page_text = (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8")

    dry_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )
    recorder = RequestRecorder(dry_handler)
    report = run_sync(config, paths, dry_run=True, transport=recorder.transport)

    assert report.exit_code == 0
    assert report.sources[0].stale == 1
    assert report.sources[0].not_modified == 0
    assert read_source_cache(paths.state_db, "uv") == before
    assert (paths.corpus_dir / "uv" / "page.md").read_text(encoding="utf-8") == page_text
    assert [str(request.url) for request in recorder.requests] == [_LLMS_URL]
    assert not paths.index_db.exists()


def test_dry_run_discovery_failure_reports_errors(tmp_path: Path) -> None:
    config = _config((_source(entry_url=_TY_LLMS_URL),))
    paths = _paths(tmp_path)

    report = run_sync(
        config,
        paths,
        dry_run=True,
        transport=httpx.MockTransport(lambda _: httpx.Response(404)),
    )

    assert report.exit_code == 69
    assert report.sources[0].discovered == 0
    assert report.sources[0].errors == 1
    assert report.sources[0].exit_code == 69
    assert not paths.state_db.exists()


def test_startup_sweep_removes_tmp_files(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    (paths.corpus_dir / "uv").mkdir(parents=True)
    (paths.corpus_dir / "root.tmp").write_text("stale", encoding="utf-8")
    (paths.corpus_dir / "uv" / ".page.md.abc.tmp").write_text("stale", encoding="utf-8")
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    assert (
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler)).exit_code
        == 0
    )
    assert _tmp_files(paths.corpus_dir) == []


@pytest.mark.parametrize(
    "target", ["state_parent", "state_directory", "corpus_file", "corpus_parent"]
)
def test_writable_path_preflight_rejects_invalid_targets(tmp_path: Path, target: str) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    if target == "state_parent":
        paths = OutputPaths(
            corpus_dir=paths.corpus_dir,
            state_db=tmp_path / "missing" / "state.db",
            index_db=paths.index_db,
        )
    elif target == "state_directory":
        paths.state_db.mkdir()
    elif target == "corpus_file":
        paths.corpus_dir.write_text("not a directory", encoding="utf-8")
    else:
        paths = OutputPaths(
            corpus_dir=tmp_path / "missing" / "corpus",
            state_db=paths.state_db,
            index_db=paths.index_db,
        )

    with pytest.raises(SyncOperationError) as exc_info:
        run_sync(
            config,
            paths,
            no_index=True,
            transport=httpx.MockTransport(lambda _: httpx.Response(500)),
        )
    assert exc_info.value.exit_code == 64


def test_index_target_directory_is_rejected(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    paths.index_db.mkdir()

    with pytest.raises(SyncOperationError) as exc_info:
        run_sync(config, paths, transport=httpx.MockTransport(lambda _: httpx.Response(500)))
    assert exc_info.value.exit_code == 64


def test_post_sync_index_builds_real_duckdb(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    report = run_sync(config, paths, transport=httpx.MockTransport(handler))

    assert report.exit_code == 0
    assert report.indexed is True
    assert report.index_exit_code == 0
    connection = sqlite3.connect(paths.state_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM urls").fetchone() == (1,)
    finally:
        connection.close()
    connection = duckdb.connect(str(paths.index_db), read_only=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM sections").fetchone() == (1,)
    finally:
        connection.close()


def test_partial_index_errors_still_mark_indexed(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    paths.corpus_dir.joinpath("uv").mkdir(parents=True)
    (paths.corpus_dir / "uv" / "bad.md").write_text("not frontmatter\n", encoding="utf-8")
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    report = run_sync(config, paths, transport=httpx.MockTransport(handler))

    assert report.exit_code == 1
    assert report.indexed is True
    assert report.index_exit_code == 1


def test_no_index_skips_index_step(tmp_path: Path) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    report = run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert report.indexed is False
    assert report.index_exit_code is None
    assert not paths.index_db.exists()


def test_zero_document_index_result_is_not_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    def fake_build_index(_corpus_dir: Path, _index_db: Path, **_kwargs: object) -> IndexResult:
        return IndexResult(
            exit_code=EXIT_EMPTY_BATCH,
            documents_indexed=0,
            sections_indexed=0,
            errors=0,
            index_path=paths.index_db,
            parquet_path=None,
        )

    monkeypatch.setattr(sync_module, "build_index", fake_build_index)
    report = run_sync(config, paths, transport=httpx.MockTransport(handler))

    assert report.exit_code == EXIT_EMPTY_BATCH
    assert report.indexed is False
    assert report.index_exit_code == EXIT_EMPTY_BATCH


def test_index_exception_is_reported_after_state_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    def fail_build_index(_corpus_dir: Path, _index_db: Path, **_kwargs: object) -> IndexResult:
        raise IndexOperationError("index failed", exit_code=69)

    monkeypatch.setattr(sync_module, "build_index", fail_build_index)
    report = run_sync(config, paths, transport=httpx.MockTransport(handler))

    assert report.exit_code == 69
    assert report.indexed is False
    assert report.index_exit_code == 69
    assert read_source_cache(paths.state_db, "uv")[_PAGE_URL].status == "active"


def test_missing_corpus_after_failed_discovery_uses_empty_index_batch(tmp_path: Path) -> None:
    config = _config((_source(entry_url=_TY_LLMS_URL),))
    paths = _paths(tmp_path)

    report = run_sync(
        config,
        paths,
        transport=httpx.MockTransport(lambda _: httpx.Response(404)),
    )

    assert report.exit_code == 69
    assert report.index_exit_code == EXIT_EMPTY_BATCH
    assert report.indexed is False
    assert not paths.corpus_dir.exists()


def test_atomic_replace_failure_preserves_last_known_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )
    assert (
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler)).exit_code
        == 0
    )
    target = paths.corpus_dir / "uv" / "page.md"
    before = target.read_text(encoding="utf-8")

    def fail_replace(*_args: object) -> None:
        raise OSError("injected replace failure")

    monkeypatch.setattr(boundary.os, "replace", fail_replace)

    def changed_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == _LLMS_URL:
            return _response(_llms(_PAGE_URL))
        return _response(_page_body("Changed"))

    report = run_sync(
        config,
        paths,
        no_index=True,
        transport=httpx.MockTransport(changed_handler),
    )

    assert report.exit_code == 69
    assert report.sources[0].errors == 1
    assert target.read_text(encoding="utf-8") == before
    assert _tmp_files(paths.corpus_dir) == []
    cache = read_source_cache(paths.state_db, "uv")
    assert cache[_PAGE_URL].status == "error"
    assert cache[_PAGE_URL].local_path == "uv/page.md"


def _fail_nth_commit(monkeypatch: pytest.MonkeyPatch, *, interrupt: bool) -> None:
    real_commit = state_module._commit
    calls: list[int] = []

    def failing_commit(connection: sqlite3.Connection) -> None:
        calls.append(1)
        if len(calls) == 2:
            if interrupt:
                raise KeyboardInterrupt
            raise sqlite3.OperationalError("injected commit failure")
        real_commit(connection)

    monkeypatch.setattr(state_module, "_commit", failing_commit)


def test_commit_failure_preserves_markdown_and_rolls_back_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )
    _fail_nth_commit(monkeypatch, interrupt=False)

    with pytest.raises(SyncOperationError) as exc_info:
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert exc_info.value.exit_code == 69
    assert (paths.corpus_dir / "uv" / "page.md").is_file()
    connection = sqlite3.connect(paths.state_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM urls").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM sync_runs").fetchone() == (0,)
    finally:
        connection.close()


def test_commit_keyboard_interrupt_preserves_markdown_and_rolls_back_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )
    _fail_nth_commit(monkeypatch, interrupt=True)

    with pytest.raises(KeyboardInterrupt):
        run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert (paths.corpus_dir / "uv" / "page.md").is_file()
    connection = sqlite3.connect(paths.state_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM urls").fetchone() == (0,)
    finally:
        connection.close()


def test_prune_unlink_failure_is_fail_closed_after_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    first_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL, _OTHER_URL),
        {
            _PAGE_URL: (_page_body(), "text/markdown"),
            _OTHER_URL: (_page_body("Other"), "text/markdown"),
        },
    )
    assert (
        run_sync(
            config, paths, no_index=True, transport=httpx.MockTransport(first_handler)
        ).exit_code
        == 0
    )
    second_handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    def fail_unlink(_path: Path) -> None:
        raise OSError("injected unlink failure")

    monkeypatch.setattr(sync_module, "_unlink_prune_target", fail_unlink)
    report = run_sync(
        config,
        paths,
        prune=True,
        no_index=True,
        transport=httpx.MockTransport(second_handler),
    )

    assert report.exit_code == 69
    assert report.sources[0].pruned == 1
    assert (paths.corpus_dir / "uv" / "other.md").is_file()
    assert set(read_source_cache(paths.state_db, "uv")) == {_PAGE_URL}


def test_status_missing_outputs_is_zero_inventory(tmp_path: Path) -> None:
    paths = _paths(tmp_path)

    report = run_status(paths)

    assert report == StatusReport(
        ok=True,
        exit_code=0,
        state_db_exists=False,
        corpus_dir_exists=False,
        index_db_exists=False,
        total_sources=0,
        active_urls=0,
        stale_urls=0,
        error_urls=0,
        corpus_files=0,
        indexed_sections=0,
        last_sync_at=None,
    )


def test_status_reports_synced_inventory(tmp_path: Path) -> None:
    config = _config(
        (
            _source(),
            _source(
                name="ty",
                enabled=False,
                entry_url=_TY_LLMS_URL,
                include_prefixes=("https://docs.astral.sh/ty/",),
            ),
        )
    )
    paths = _paths(tmp_path)
    (paths.corpus_dir / "ty").mkdir(parents=True)
    (paths.corpus_dir / "ty" / ".hidden.md").write_text("hidden", encoding="utf-8")
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )
    assert run_sync(config, paths, transport=httpx.MockTransport(handler)).exit_code == 0

    report = run_status(paths)

    assert report.ok is True
    assert report.state_db_exists is True
    assert report.corpus_dir_exists is True
    assert report.index_db_exists is True
    assert report.total_sources == 1
    assert report.active_urls == 1
    assert report.stale_urls == 0
    assert report.error_urls == 0
    assert report.corpus_files == 1
    assert report.indexed_sections == 1
    assert report.last_sync_at is not None


def test_status_corrupt_state_fails_closed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.state_db.write_bytes(b"not sqlite")

    with pytest.raises(SyncOperationError) as exc_info:
        run_status(paths)
    assert exc_info.value.exit_code == 69


def test_status_corrupt_index_fails_closed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.index_db.write_bytes(b"not duckdb")

    with pytest.raises(SyncOperationError) as exc_info:
        run_status(paths)
    assert exc_info.value.exit_code == 69


def test_sync_uses_mock_transport_without_real_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config((_source(),))
    paths = _paths(tmp_path)
    handler = _item_handler(
        _LLMS_URL,
        _llms(_PAGE_URL),
        {_PAGE_URL: (_page_body(), "text/markdown")},
    )

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("sync tests must not open real sockets")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    report = run_sync(config, paths, no_index=True, transport=httpx.MockTransport(handler))

    assert report.exit_code == 0
