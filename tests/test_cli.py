"""Smoke and validate-command tests for the CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import duckdb
import httpx
import pytest

import doc_corpus.index as index_module
import doc_corpus.sync as sync_module
from doc_corpus import package_version
from doc_corpus.cli import main
from doc_corpus.config import SettingsConfig
from doc_corpus.exit_codes import (
    EXIT_EMPTY_BATCH,
    EXIT_EX_USAGE,
    EXIT_SCHEMA_ERROR,
    EXIT_SUCCESS,
    EXIT_UNAVAILABLE,
)
from doc_corpus.extract import ExtractedDocument, serialize_document


def test_help_exits_success(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == EXIT_SUCCESS
    assert "usage:" in capsys.readouterr().out.lower()


def test_no_args_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == EXIT_SUCCESS
    assert "usage:" in capsys.readouterr().out.lower()


def test_package_version_falls_back_without_distribution_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr("doc_corpus.version", missing)
    assert package_version() == "0.0.0+unknown"


def test_invalid_option_exits_usage() -> None:
    assert main(["--definitely-not-a-flag"]) == EXIT_EX_USAGE


def test_module_entrypoint_exits_success() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "doc_corpus", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == EXIT_SUCCESS
    assert "usage:" in result.stdout.lower()


def test_version_prints_distribution_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == EXIT_SUCCESS
    assert capsys.readouterr().out == f"doc-corpus {package_version()}\n"


def test_validate_accepts_root_manifest(
    root_manifest_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "--config", str(root_manifest_path)]) == EXIT_SUCCESS
    assert "6 sources (5 enabled)" in capsys.readouterr().out


def test_validate_missing_config_exits_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["validate", "--config", "missing.toml"]) == EXIT_EX_USAGE
    assert "config file not found" in capsys.readouterr().err


def test_validate_invalid_toml_exits_schema_error(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")
    assert main(["validate", "--config", str(path)]) == EXIT_SCHEMA_ERROR
    assert "error:" in capsys.readouterr().err


def test_validate_unknown_manifest_key_exits_schema_error(
    root_manifest_text: str,
    write_manifest: Callable[..., Path],
) -> None:
    path = write_manifest("unexpected = true\n" + root_manifest_text)
    assert main(["validate", "--config", str(path)]) == EXIT_SCHEMA_ERROR


def test_validate_relative_config_resolves_from_cwd(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_manifest_text: str,
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_manifest(root_manifest_text)
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == EXIT_SUCCESS
    assert "6 sources (5 enabled)" in capsys.readouterr().out


def test_validate_does_not_create_output_directories(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_manifest_text: str,
    write_manifest: Callable[..., Path],
) -> None:
    write_manifest(root_manifest_text)
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == EXIT_SUCCESS
    assert not (tmp_path / "out").exists()


def test_validate_json_success_contract(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_manifest_text: str,
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest(root_manifest_text)
    monkeypatch.chdir(tmp_path)
    assert main(["validate", "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": True,
        "exit_code": EXIT_SUCCESS,
        "config_path": str(path.resolve()),
        "sources_total": 6,
        "sources_enabled": 5,
    }


def test_validate_json_missing_config_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["validate", "--config", "missing.toml", "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["exit_code"] == EXIT_EX_USAGE
    assert set(payload) == {"ok", "exit_code", "error"}


def test_validate_json_schema_error_contract(
    root_manifest_text: str,
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("unexpected = true\n" + root_manifest_text)
    assert main(["validate", "--config", str(path), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR
    assert set(payload) == {"ok", "exit_code", "error"}


def test_parser_error_with_json_does_not_emit_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["validate", "--json", "--definitely-not-a-flag"]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err.lower()


def test_unknown_subcommand_exits_usage() -> None:
    assert main(["definitely-not-a-command"]) == EXIT_EX_USAGE


def test_version_abbreviation_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--ver"]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err.lower()


def test_subcommand_option_abbreviation_is_rejected(
    root_manifest_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "--jso", "--config", str(root_manifest_path)]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err.lower()


_FETCHED_AT = "2026-12-02T12:00:00Z"
_HIT_FIELDS = {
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


def _write_doc(
    corpus_dir: Path,
    slug: str = "page",
    *,
    title: str = "Page",
    body: str | None = None,
) -> Path:
    text = body or f"# {title}\n\nBody text for {title} with enough detail.\n"
    if not text.endswith("\n"):
        text = f"{text}\n"
    document = ExtractedDocument(
        source="uv",
        slug=slug,
        url=f"https://docs.astral.sh/uv/{slug}.md",
        title=title,
        body=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
    path = corpus_dir / "uv" / f"{slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_document(document, fetched_at=_FETCHED_AT), encoding="utf-8")
    return path


def _write_manifest(
    tmp_path: Path,
    *,
    corpus_dir: Path,
    index_db: Path,
    state_db: Path | None = None,
) -> Path:
    path = tmp_path / "sources.toml"
    state = state_db or (tmp_path / "state.db")
    path.write_text(
        f"""[settings]
user_agent = "doc-corpus-tests/0.1.0"
allowed_hosts = ["docs.astral.sh"]
min_interval_seconds = 0.0
corpus_dir = "{corpus_dir.as_posix()}"
state_db = "{state.as_posix()}"
index_db = "{index_db.as_posix()}"

[[sources]]
name = "uv"
enabled = true
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/uv/llms.txt"
include_prefixes = ["https://docs.astral.sh/uv/"]
format = "markdown"
min_pages = 1
max_pages = 10

[[sources]]
name = "ty"
enabled = false
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/ty/llms.txt"
include_prefixes = ["https://docs.astral.sh/ty/"]
format = "markdown"
min_pages = 1
max_pages = 10
""",
        encoding="utf-8",
    )
    return path


def _f401_doc(corpus_dir: Path) -> Path:
    return _write_doc(
        corpus_dir,
        "rule",
        title="unused-import (F401)",
        body="# unused-import (F401)\n\nUse F401 with --no-index and trust_env.\n",
    )


def _install_sync_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    real_client = sync_module.AsyncHttpClient

    def factory(
        settings: SettingsConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> sync_module.AsyncHttpClient:
        del transport
        return real_client(settings, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(sync_module, "AsyncHttpClient", factory)


def _sync_llms(*urls: str) -> str:
    lines = ["# Documentation", ""]
    lines.extend(f"- [Page {index}]({url})" for index, url in enumerate(urls, start=1))
    return "\n".join(lines) + "\n"


def _sync_page(title: str = "Page") -> str:
    return f"# {title}\n\nBody text for {title} with enough detail.\n"


def _sync_handler(
    *,
    llms_url: str = "https://docs.astral.sh/uv/llms.txt",
    page_url: str = "https://docs.astral.sh/uv/page.md",
    page_body: str | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    body = page_body if page_body is not None else _sync_page()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == llms_url:
            return httpx.Response(
                200,
                content=_sync_llms(page_url).encode("utf-8"),
                headers={"content-type": "text/markdown"},
            )
        if url == page_url:
            return httpx.Response(
                200,
                content=body.encode("utf-8"),
                headers={"content-type": "text/markdown"},
            )
        return httpx.Response(404)

    return handler


def test_help_lists_index_and_search(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert "sync" in output
    assert "status" in output
    assert "index" in output
    assert "search" in output


@pytest.mark.parametrize(
    ("argv", "options"),
    [
        (
            ["sync", "--help"],
            ("--config", "--source", "--dry-run", "--prune", "--no-index", "--json"),
        ),
        (["index", "--help"], ("--config", "--parquet", "--json")),
        (
            ["search", "--help"],
            ("--config", "--source", "--limit", "--json"),
        ),
        (["status", "--help"], ("--config", "--json")),
        (["validate", "--help"], ("--config", "--json")),
    ],
)
def test_subcommand_help_lists_options(
    argv: list[str],
    options: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(argv) == EXIT_SUCCESS
    output = capsys.readouterr().out
    for option in options:
        assert option in output


def test_index_json_success_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["index", "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": True,
        "exit_code": EXIT_SUCCESS,
        "documents_indexed": 1,
        "sections_indexed": 1,
        "errors": 0,
        "index_path": str(index_db.resolve()),
        "parquet_path": None,
    }
    assert index_db.is_file()


def test_index_json_parquet_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(parquet_path),
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["parquet_path"] == str(parquet_path.resolve())
    assert parquet_path.is_file()


def test_index_json_empty_corpus_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(parquet_path),
                "--json",
            ]
        )
        == EXIT_EMPTY_BATCH
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": False,
        "exit_code": EXIT_EMPTY_BATCH,
        "documents_indexed": 0,
        "sections_indexed": 0,
        "errors": 0,
        "index_path": str(index_db.resolve()),
        "parquet_path": None,
    }
    assert not index_db.exists()
    assert not parquet_path.exists()


def test_index_json_all_invalid_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    path = _write_doc(corpus_dir)
    path.write_text("not frontmatter\n", encoding="utf-8")
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["index", "--config", str(config), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": False,
        "exit_code": EXIT_SCHEMA_ERROR,
        "documents_indexed": 0,
        "sections_indexed": 0,
        "errors": 1,
        "index_path": str(index_db.resolve()),
        "parquet_path": None,
    }
    assert not index_db.exists()


def test_index_json_partial_errors_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "good")
    bad = _write_doc(corpus_dir, "bad")
    bad.write_text("not frontmatter\n", encoding="utf-8")
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(parquet_path),
                "--json",
            ]
        )
        == EXIT_SCHEMA_ERROR
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR
    assert payload["documents_indexed"] == 1
    assert payload["sections_indexed"] == 1
    assert payload["errors"] == 1
    assert payload["parquet_path"] == str(parquet_path.resolve())
    assert parquet_path.is_file()


def test_index_json_isolated_oserror_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir, "good")
    bad = _write_doc(corpus_dir, "bad")
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    real_read = index_module._read_text

    def read_text(path: Path) -> str:
        if path == bad:
            raise OSError("unreadable")
        return real_read(path)

    monkeypatch.setattr(index_module, "_read_text", read_text)

    assert main(["index", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {
        "ok",
        "exit_code",
        "documents_indexed",
        "sections_indexed",
        "errors",
        "index_path",
        "parquet_path",
    }
    assert payload == {
        "ok": False,
        "exit_code": EXIT_UNAVAILABLE,
        "documents_indexed": 1,
        "sections_indexed": 1,
        "errors": 1,
        "index_path": str(index_db.resolve()),
        "parquet_path": None,
    }
    assert index_db.is_file()


def test_index_missing_config_exits_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["index", "--config", "missing.toml", "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["ok"] is False


def test_index_invalid_config_exits_schema_error(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")
    assert main(["index", "--config", str(path), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR


def test_index_missing_corpus_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=tmp_path / "missing-corpus", index_db=index_db)

    assert main(["index", "--config", str(config), "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE
    assert not index_db.exists()


def test_index_target_directory_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    index_db.mkdir()
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["index", "--config", str(config), "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}


def test_index_parquet_collision_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(index_db),
                "--json",
            ]
        )
        == EXIT_EX_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert not index_db.exists()


def test_index_extension_failure_json_is_generic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    monkeypatch.setattr(
        "doc_corpus.index._extension_directory", lambda: tmp_path / "missing-extensions"
    )

    assert main(["index", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE
    assert not index_db.exists()


def test_index_parquet_failure_json_is_generic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    real_replace = index_module._atomic_replace

    def fail_parquet_replace(source: Path, target: Path) -> None:
        if target == parquet_path:
            raise OSError("parquet replace failed")
        real_replace(source, target)

    monkeypatch.setattr(index_module, "_atomic_replace", fail_parquet_replace)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(parquet_path),
                "--json",
            ]
        )
        == EXIT_UNAVAILABLE
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE
    assert index_db.is_file()
    assert not parquet_path.exists()


def test_index_text_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert "indexed 1 documents" in output
    assert str(index_db.resolve()) in output


def test_index_text_empty_corpus(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert (
        main(["index", "--config", str(config), "--parquet", str(parquet_path)]) == EXIT_EMPTY_BATCH
    )
    captured = capsys.readouterr()
    assert "no Markdown documents found in corpus" in captured.err
    assert not index_db.exists()
    assert not parquet_path.exists()


def test_index_text_all_invalid_does_not_claim_index_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    path = _write_doc(corpus_dir)
    path.write_text("not frontmatter\n", encoding="utf-8")
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["index", "--config", str(config)]) == EXIT_SCHEMA_ERROR
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "indexed 0 documents" not in captured.out
    assert not index_db.exists()


def test_index_text_missing_corpus(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=tmp_path / "missing-corpus", index_db=index_db)

    assert main(["index", "--config", str(config)]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert not index_db.exists()


def test_index_text_extension_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    monkeypatch.setattr(
        "doc_corpus.index._extension_directory", lambda: tmp_path / "missing-extensions"
    )

    assert main(["index", "--config", str(config)]) == EXIT_UNAVAILABLE
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert not index_db.exists()


def test_search_json_success_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", "F401", "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "query", "source", "hits"}
    assert payload["ok"] is True
    assert payload["exit_code"] == EXIT_SUCCESS
    assert payload["query"] == "F401"
    assert payload["source"] is None
    assert len(payload["hits"]) == 1
    hit = payload["hits"][0]
    assert set(hit) == _HIT_FIELDS
    assert hit["slug"] == "rule"
    assert hit["local_path"] == "uv/rule.md"
    assert isinstance(hit["score"], float)


def test_search_json_source_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "F401",
                "--source",
                "uv",
                "--config",
                str(config),
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["source"] == "uv"
    assert len(payload["hits"]) == 1


def test_search_disabled_manifest_source_is_known(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "F401",
                "--source",
                "ty",
                "--config",
                str(config),
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["source"] == "ty"
    assert payload["hits"] == []


@pytest.mark.parametrize("query", ["missingterm", "???"])
def test_search_json_zero_hits_and_punctuation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    query: str,
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", query, "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["query"] == query
    assert payload["hits"] == []


def test_search_dash_queries_after_separator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", "--config", str(config), "--json", "--", "---"]) == EXIT_SUCCESS
    punctuation = json.loads(capsys.readouterr().out)
    assert punctuation["query"] == "---"
    assert punctuation["hits"] == []

    assert main(["search", "--config", str(config), "--json", "--", "--no-index"]) == EXIT_SUCCESS
    technical = json.loads(capsys.readouterr().out)
    assert technical["query"] == "--no-index"
    assert len(technical["hits"]) == 1
    assert technical["hits"][0]["slug"] == "rule"


def test_search_unknown_flag_exits_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    assert (
        main(["search", "F401", "--definitely-not-a-flag", "--config", str(config)])
        == EXIT_EX_USAGE
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err.lower()


def test_search_whitespace_query_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", "   ", "--config", str(config), "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


@pytest.mark.parametrize("limit", ["0", "101"])
def test_search_limit_out_of_bounds_json_is_generic(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    limit: str,
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "F401",
                "--limit",
                limit,
                "--config",
                str(config),
                "--json",
            ]
        )
        == EXIT_EX_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_search_unknown_source_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "F401",
                "--source",
                "ruff",
                "--config",
                str(config),
                "--json",
            ]
        )
        == EXIT_EX_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_search_invalid_config_exits_schema_error(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")
    assert main(["search", "query", "--config", str(path), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR


@pytest.mark.parametrize("limit", ["1", "100"])
def test_search_limit_boundaries_are_accepted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    limit: str,
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "F401",
                "--limit",
                limit,
                "--config",
                str(config),
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )


def test_search_missing_index_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "missing.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["search", "F401", "--config", str(config), "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_search_corrupt_index_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    index_db.write_bytes(b"not a duckdb database")
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["search", "F401", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE


def test_search_without_fts_index_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    connection = duckdb.connect(str(index_db))
    try:
        connection.execute("CREATE TABLE sections (section_id VARCHAR)")
    finally:
        connection.close()
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)

    assert main(["search", "F401", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE


def test_search_invalid_limit_syntax_is_parser_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path, corpus_dir=tmp_path / "corpus", index_db=tmp_path / "index.duckdb"
    )
    assert (
        main(["search", "query", "--limit", "not-an-int", "--config", str(config)]) == EXIT_EX_USAGE
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err.lower()


def test_search_text_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", "F401", "--config", str(config)]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert "uv:rule:0000" in output
    assert "unused-import (F401)" in output


def test_search_text_zero_hits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    assert main(["index", "--config", str(config)]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["search", "missingterm", "--config", str(config)]) == EXIT_SUCCESS
    assert "no matches" in capsys.readouterr().out


def test_search_text_invalid_config(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")

    assert main(["search", "query", "--config", str(path)]) == EXIT_SCHEMA_ERROR
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_search_text_unknown_source(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )

    assert (
        main(["search", "query", "--source", "missing", "--config", str(config)]) == EXIT_EX_USAGE
    )
    captured = capsys.readouterr()
    assert "unknown source" in captured.err
    assert captured.out == ""


def test_search_text_missing_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "missing.duckdb",
    )

    assert main(["search", "query", "--config", str(config)]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_search_text_corrupt_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    (tmp_path / "index.duckdb").write_bytes(b"not duckdb")

    assert main(["search", "query", "--config", str(config)]) == EXIT_UNAVAILABLE
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_index_and_search_work_with_nonexistent_home(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _f401_doc(corpus_dir)
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    home = tmp_path / "nonexistent-home"
    env = {**os.environ, "HOME": str(home)}

    indexed = subprocess.run(
        [
            sys.executable,
            "-m",
            "doc_corpus",
            "index",
            "--config",
            str(config),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert indexed.returncode == EXIT_SUCCESS, indexed.stderr
    assert json.loads(indexed.stdout)["ok"] is True
    assert not home.exists()

    searched = subprocess.run(
        [
            sys.executable,
            "-m",
            "doc_corpus",
            "search",
            "F401",
            "--config",
            str(config),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert searched.returncode == EXIT_SUCCESS, searched.stderr
    assert len(json.loads(searched.stdout)["hits"]) == 1
    assert not home.exists()


def test_sync_json_success_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(monkeypatch, _sync_handler())

    assert main(["sync", "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {
        "ok",
        "exit_code",
        "dry_run",
        "indexed",
        "index_exit_code",
        "sources",
    }
    assert payload["ok"] is True
    assert payload["exit_code"] == EXIT_SUCCESS
    assert payload["dry_run"] is False
    assert payload["indexed"] is True
    assert payload["index_exit_code"] == EXIT_SUCCESS
    assert payload["sources"] == [
        {
            "source": "uv",
            "discovered": 1,
            "written": 1,
            "not_modified": 0,
            "unchanged": 0,
            "stale": 0,
            "pruned": 0,
            "errors": 0,
            "exit_code": EXIT_SUCCESS,
        }
    ]
    assert (corpus_dir / "uv" / "page.md").is_file()
    assert index_db.is_file()


def test_sync_dry_run_json_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return _sync_handler()(request)

    _install_sync_transport(monkeypatch, handler)

    assert (
        main(
            [
                "sync",
                "--config",
                str(config),
                "--dry-run",
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["indexed"] is False
    assert payload["index_exit_code"] is None
    assert payload["sources"][0]["discovered"] == 1
    assert payload["sources"][0]["written"] == 0
    assert payload["sources"][0]["not_modified"] == 0
    assert payload["sources"][0]["errors"] == 0
    assert requests == ["https://docs.astral.sh/uv/llms.txt"]
    assert not corpus_dir.exists()
    assert not (tmp_path / "state.db").exists()
    assert not index_db.exists()


def test_sync_dry_run_prune_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )

    assert (
        main(
            [
                "sync",
                "--config",
                str(config),
                "--dry-run",
                "--prune",
                "--json",
            ]
        )
        == EXIT_EX_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_sync_zero_enabled_sources_json_is_empty_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    config.write_text(
        config.read_text(encoding="utf-8").replace("enabled = true", "enabled = false", 1),
        encoding="utf-8",
    )

    assert main(["sync", "--config", str(config), "--json"]) == EXIT_EMPTY_BATCH
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": False,
        "exit_code": EXIT_EMPTY_BATCH,
        "dry_run": False,
        "indexed": False,
        "index_exit_code": None,
        "sources": [],
    }
    assert not (tmp_path / "corpus").exists()
    assert not (tmp_path / "state.db").exists()


def test_sync_unknown_source_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )

    assert main(["sync", "--config", str(config), "--source", "missing", "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_sync_page_failure_json_reports_index_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(
        monkeypatch,
        lambda request: (
            httpx.Response(
                200,
                content=_sync_llms("https://docs.astral.sh/uv/page.md").encode("utf-8"),
                headers={"content-type": "text/markdown"},
            )
            if str(request.url) == "https://docs.astral.sh/uv/llms.txt"
            else httpx.Response(404)
        ),
    )

    assert main(["sync", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == EXIT_UNAVAILABLE
    assert payload["index_exit_code"] == EXIT_EMPTY_BATCH
    assert payload["indexed"] is False
    assert payload["sources"][0]["errors"] == 1
    assert payload["sources"][0]["exit_code"] == EXIT_UNAVAILABLE


def test_sync_corrupt_state_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    (tmp_path / "state.db").write_bytes(b"not sqlite")

    assert main(["sync", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE


def test_sync_no_index_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(monkeypatch, _sync_handler())

    assert main(["sync", "--config", str(config), "--no-index", "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload["indexed"] is False
    assert payload["index_exit_code"] is None
    assert not index_db.exists()


def test_sync_text_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=tmp_path / "index.duckdb")
    _install_sync_transport(monkeypatch, _sync_handler())

    assert main(["sync", "--config", str(config), "--no-index"]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert "uv: discovered=1 written=1" in output


def test_sync_text_invalid_config(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")

    assert main(["sync", "--config", str(path)]) == EXIT_SCHEMA_ERROR
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_sync_text_zero_enabled_sources(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    config.write_text(
        config.read_text(encoding="utf-8").replace("enabled = true", "enabled = false", 1),
        encoding="utf-8",
    )

    assert main(["sync", "--config", str(config)]) == EXIT_EMPTY_BATCH
    captured = capsys.readouterr()
    assert "error: no enabled sources" in captured.err
    assert not (tmp_path / "corpus").exists()
    assert not (tmp_path / "state.db").exists()


def test_sync_text_unknown_source(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )

    assert main(["sync", "--config", str(config), "--source", "missing"]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert "unknown source" in captured.err
    assert captured.out == ""


def test_sync_text_page_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(
        monkeypatch,
        lambda request: (
            httpx.Response(
                200,
                content=_sync_llms("https://docs.astral.sh/uv/page.md").encode("utf-8"),
                headers={"content-type": "text/markdown"},
            )
            if str(request.url) == "https://docs.astral.sh/uv/llms.txt"
            else httpx.Response(404)
        ),
    )

    assert main(["sync", "--config", str(config)]) == EXIT_UNAVAILABLE
    output = capsys.readouterr().out
    assert "uv: discovered=1" in output
    assert "errors=1" in output
    assert "exit=69" in output


def test_sync_json_invalid_config_is_generic(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")

    assert main(["sync", "--config", str(path), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR


def test_status_json_missing_outputs_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "missing-corpus",
        index_db=tmp_path / "missing.duckdb",
    )

    assert main(["status", "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": True,
        "exit_code": EXIT_SUCCESS,
        "state_db_exists": False,
        "corpus_dir_exists": False,
        "index_db_exists": False,
        "total_sources": 0,
        "active_urls": 0,
        "stale_urls": 0,
        "error_urls": 0,
        "corpus_files": 0,
        "indexed_sections": 0,
        "last_sync_at": None,
    }


def test_status_json_after_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(monkeypatch, _sync_handler())
    assert main(["sync", "--config", str(config), "--json"]) == EXIT_SUCCESS
    capsys.readouterr()

    assert main(["status", "--config", str(config), "--json"]) == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["state_db_exists"] is True
    assert payload["corpus_dir_exists"] is True
    assert payload["index_db_exists"] is True
    assert payload["total_sources"] == 1
    assert payload["active_urls"] == 1
    assert payload["corpus_files"] == 1
    assert payload["indexed_sections"] == 1
    assert isinstance(payload["last_sync_at"], str)


def test_status_text_mode_missing_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "missing-corpus",
        index_db=tmp_path / "missing.duckdb",
    )

    assert main(["status", "--config", str(config)]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert "sources=0" in output
    assert "corpus_files=0" in output


def test_status_text_invalid_config(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")

    assert main(["status", "--config", str(path)]) == EXIT_SCHEMA_ERROR
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_status_text_missing_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["status", "--config", "missing.toml"]) == EXIT_EX_USAGE
    captured = capsys.readouterr()
    assert "config file not found" in captured.err
    assert captured.out == ""


def test_status_text_corrupt_state(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    (tmp_path / "state.db").write_bytes(b"not sqlite")

    assert main(["status", "--config", str(config)]) == EXIT_UNAVAILABLE
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert captured.out == ""


def test_status_missing_config_json_is_generic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["status", "--config", "missing.toml", "--json"]) == EXIT_EX_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_EX_USAGE


def test_status_invalid_config_json_is_generic(
    write_manifest: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_manifest("[settings\n")

    assert main(["status", "--config", str(path), "--json"]) == EXIT_SCHEMA_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_SCHEMA_ERROR


def test_status_corrupt_state_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    (tmp_path / "state.db").write_bytes(b"not sqlite")

    assert main(["status", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE


def test_status_corrupt_index_json_is_generic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_manifest(
        tmp_path,
        corpus_dir=tmp_path / "corpus",
        index_db=tmp_path / "index.duckdb",
    )
    (tmp_path / "index.duckdb").write_bytes(b"not duckdb")

    assert main(["status", "--config", str(config), "--json"]) == EXIT_UNAVAILABLE
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "exit_code", "error"}
    assert payload["exit_code"] == EXIT_UNAVAILABLE


def test_cli_round_trip_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(
        monkeypatch,
        _sync_handler(page_body="# Page\n\nF401 appears with --no-index and trust_env.\n"),
    )

    assert main(["sync", "--config", str(config)]) == EXIT_SUCCESS
    sync_output = capsys.readouterr().out
    assert "uv: discovered=1 written=1" in sync_output
    assert "index: exit=0 indexed=True" in sync_output
    assert (corpus_dir / "uv" / "page.md").is_file()
    assert index_db.is_file()

    assert main(["search", "F401", "--config", str(config)]) == EXIT_SUCCESS
    search_output = capsys.readouterr().out
    assert "uv:page:0000" in search_output
    assert "Page" in search_output

    assert main(["status", "--config", str(config)]) == EXIT_SUCCESS
    status_output = capsys.readouterr().out
    assert "sources=1" in status_output
    assert "active=1" in status_output
    assert "corpus_files=1" in status_output
    assert "indexed_sections=1" in status_output

    assert main(["index", "--config", str(config), "--parquet", str(parquet_path)]) == EXIT_SUCCESS
    index_output = capsys.readouterr().out
    assert "indexed 1 documents" in index_output
    assert f"exported parquet -> {parquet_path.resolve()}" in index_output
    assert parquet_path.is_file()


def test_cli_round_trip_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    index_db = tmp_path / "index.duckdb"
    parquet_path = tmp_path / "sections.parquet"
    config = _write_manifest(tmp_path, corpus_dir=corpus_dir, index_db=index_db)
    _install_sync_transport(
        monkeypatch,
        _sync_handler(page_body="# Page\n\nF401 appears with --no-index and trust_env.\n"),
    )

    assert main(["sync", "--config", str(config), "--json"]) == EXIT_SUCCESS
    sync_payload = json.loads(capsys.readouterr().out)
    assert sync_payload["ok"] is True
    assert sync_payload["indexed"] is True
    assert sync_payload["index_exit_code"] == EXIT_SUCCESS
    assert sync_payload["sources"][0]["written"] == 1

    assert main(["search", "F401", "--config", str(config), "--json"]) == EXIT_SUCCESS
    search_payload = json.loads(capsys.readouterr().out)
    assert set(search_payload) == {"ok", "exit_code", "query", "source", "hits"}
    assert len(search_payload["hits"]) == 1
    hit = search_payload["hits"][0]
    assert set(hit) == _HIT_FIELDS
    assert hit["section_id"] == "uv:page:0000"
    assert hit["slug"] == "page"
    assert hit["local_path"] == "uv/page.md"
    assert "F401" in hit["body"]

    assert main(["status", "--config", str(config), "--json"]) == EXIT_SUCCESS
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["state_db_exists"] is True
    assert status_payload["corpus_dir_exists"] is True
    assert status_payload["index_db_exists"] is True
    assert status_payload["total_sources"] == 1
    assert status_payload["active_urls"] == 1
    assert status_payload["corpus_files"] == 1
    assert status_payload["indexed_sections"] == 1
    assert isinstance(status_payload["last_sync_at"], str)

    assert (
        main(
            [
                "index",
                "--config",
                str(config),
                "--parquet",
                str(parquet_path),
                "--json",
            ]
        )
        == EXIT_SUCCESS
    )
    index_payload = json.loads(capsys.readouterr().out)
    assert index_payload["documents_indexed"] == 1
    assert index_payload["sections_indexed"] == 1
    assert index_payload["parquet_path"] == str(parquet_path.resolve())
    assert parquet_path.is_file()

    connection = duckdb.connect()
    try:
        description = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')"
        ).fetchall()
        rows = connection.execute(
            "SELECT section_id, source, slug, heading, heading_level, local_path "
            f"FROM read_parquet('{parquet_path}')"
        ).fetchall()
    finally:
        connection.close()

    assert [row[0] for row in description] == [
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
    ]
    assert rows == [("uv:page:0000", "uv", "page", "Page", 1, "uv/page.md")]
