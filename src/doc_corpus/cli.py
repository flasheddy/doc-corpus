"""Command-line entry point for doc-corpus."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn, cast

from pydantic import ValidationError

from doc_corpus import package_version
from doc_corpus.config import (
    CorpusConfig,
    load_config,
    resolve_cli_path,
    resolve_output_paths,
)
from doc_corpus.exit_codes import (
    EXIT_EMPTY_BATCH,
    EXIT_EX_USAGE,
    EXIT_SCHEMA_ERROR,
    EXIT_SUCCESS,
    EXIT_UNAVAILABLE,
)
from doc_corpus.index import IndexOperationError, IndexResult, build_index, search_index
from doc_corpus.models import StatusReport, SyncReport
from doc_corpus.sync import SyncOperationError, run_status, run_sync


class _UsageArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(EXIT_EX_USAGE)


def _build_parser() -> _UsageArgumentParser:
    parser = _UsageArgumentParser(
        prog="doc-corpus",
        description="Deterministic asynchronous documentation corpus builder.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", parser_class=_UsageArgumentParser)
    validate_parser = subparsers.add_parser(
        "validate",
        help="validate a sources.toml manifest without touching output or network",
        allow_abbrev=False,
    )
    validate_parser.add_argument("--config", default="sources.toml", metavar="PATH")
    validate_parser.add_argument("--json", action="store_true")

    sync_parser = subparsers.add_parser(
        "sync",
        help="discover, fetch, and atomically mirror Markdown documents",
        allow_abbrev=False,
    )
    sync_parser.add_argument("--config", default="sources.toml", metavar="PATH")
    sync_parser.add_argument("--source", action="append", default=None, metavar="NAME")
    sync_parser.add_argument("--dry-run", action="store_true")
    sync_parser.add_argument("--prune", action="store_true")
    sync_parser.add_argument("--no-index", action="store_true")
    sync_parser.add_argument("--json", action="store_true")

    status_parser = subparsers.add_parser(
        "status",
        help="inspect the read-only state, corpus, and index inventory",
        allow_abbrev=False,
    )
    status_parser.add_argument("--config", default="sources.toml", metavar="PATH")
    status_parser.add_argument("--json", action="store_true")

    index_parser = subparsers.add_parser(
        "index",
        help="rebuild the offline DuckDB FTS index from Markdown",
        allow_abbrev=False,
    )
    index_parser.add_argument("--config", default="sources.toml", metavar="PATH")
    index_parser.add_argument("--parquet", default=None, metavar="PATH")
    index_parser.add_argument("--json", action="store_true")

    search_parser = subparsers.add_parser(
        "search",
        help="run a read-only conjunctive BM25 query over the index",
        allow_abbrev=False,
    )
    search_parser.add_argument("query")
    search_parser.add_argument("--config", default="sources.toml", metavar="PATH")
    search_parser.add_argument("--source", default=None, metavar="NAME")
    search_parser.add_argument("--limit", type=int, default=10, metavar="N")
    search_parser.add_argument("--json", action="store_true")
    return parser


def _emit_error(exit_code: int, message: str, *, json_mode: bool) -> int:
    if json_mode:
        print(
            json.dumps(
                {"ok": False, "exit_code": exit_code, "error": message},
                ensure_ascii=False,
            )
        )
    else:
        sys.stderr.write(f"error: {message}\n")
    return exit_code


def _run_validate(config_value: str, *, json_mode: bool) -> int:
    config_path = resolve_cli_path(config_value, cwd=Path.cwd())
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        return _emit_error(
            EXIT_EX_USAGE,
            f"config file not found: {config_value}",
            json_mode=json_mode,
        )
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, ValidationError) as exc:
        return _emit_error(EXIT_SCHEMA_ERROR, str(exc), json_mode=json_mode)
    except OSError as exc:
        return _emit_error(EXIT_UNAVAILABLE, str(exc), json_mode=json_mode)

    sources_total = len(config.sources)
    sources_enabled = sum(1 for source in config.sources if source.enabled)
    if json_mode:
        print(
            json.dumps(
                {
                    "ok": True,
                    "exit_code": EXIT_SUCCESS,
                    "config_path": str(config_path),
                    "sources_total": sources_total,
                    "sources_enabled": sources_enabled,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"valid: {sources_total} sources ({sources_enabled} enabled)")
    return EXIT_SUCCESS


def _read_config(config_value: str) -> tuple[CorpusConfig, Path]:
    config_path = resolve_cli_path(config_value, cwd=Path.cwd())
    return load_config(config_path), config_path


def _load_config_with_error(
    config_value: str, *, json_mode: bool
) -> tuple[CorpusConfig, Path] | int:
    try:
        return _read_config(config_value)
    except FileNotFoundError:
        return _emit_error(
            EXIT_EX_USAGE,
            f"config file not found: {config_value}",
            json_mode=json_mode,
        )
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, ValidationError) as exc:
        return _emit_error(EXIT_SCHEMA_ERROR, str(exc), json_mode=json_mode)
    except OSError as exc:
        return _emit_error(EXIT_UNAVAILABLE, str(exc), json_mode=json_mode)


def _run_sync(
    config_value: str,
    *,
    source_names: tuple[str, ...] | None,
    dry_run: bool,
    prune: bool,
    no_index: bool,
    json_mode: bool,
) -> int:
    if dry_run and prune:
        return _emit_error(
            EXIT_EX_USAGE,
            "--dry-run cannot be combined with --prune",
            json_mode=json_mode,
        )
    loaded = _load_config_with_error(config_value, json_mode=json_mode)
    if isinstance(loaded, int):
        return loaded
    config, config_path = loaded
    paths = resolve_output_paths(config, config_path)
    try:
        report = run_sync(
            config,
            paths,
            sources=source_names,
            dry_run=dry_run,
            prune=prune,
            no_index=no_index,
        )
    except SyncOperationError as exc:
        return _emit_error(exc.exit_code, str(exc), json_mode=json_mode)
    return _emit_sync_report(report, json_mode=json_mode)


def _emit_sync_report(report: SyncReport, *, json_mode: bool) -> int:
    if json_mode:
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False))
        return report.exit_code
    if not report.sources and report.exit_code == EXIT_EMPTY_BATCH:
        sys.stderr.write("error: no enabled sources\n")
        return report.exit_code
    for source in report.sources:
        print(
            f"{source.source}: discovered={source.discovered} written={source.written} "
            f"not_modified={source.not_modified} unchanged={source.unchanged} "
            f"stale={source.stale} pruned={source.pruned} errors={source.errors} "
            f"exit={source.exit_code}"
        )
    if report.index_exit_code is not None:
        print(f"index: exit={report.index_exit_code} indexed={report.indexed}")
    return report.exit_code


def _run_status(config_value: str, *, json_mode: bool) -> int:
    loaded = _load_config_with_error(config_value, json_mode=json_mode)
    if isinstance(loaded, int):
        return loaded
    config, config_path = loaded
    paths = resolve_output_paths(config, config_path)
    try:
        report = run_status(paths)
    except SyncOperationError as exc:
        return _emit_error(exc.exit_code, str(exc), json_mode=json_mode)
    return _emit_status_report(report, json_mode=json_mode)


def _emit_status_report(report: StatusReport, *, json_mode: bool) -> int:
    if json_mode:
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False))
        return report.exit_code
    print(
        f"sources={report.total_sources} active={report.active_urls} "
        f"stale={report.stale_urls} error={report.error_urls} "
        f"corpus_files={report.corpus_files} indexed_sections={report.indexed_sections}"
    )
    print(
        f"state_db={'yes' if report.state_db_exists else 'no'} "
        f"corpus_dir={'yes' if report.corpus_dir_exists else 'no'} "
        f"index_db={'yes' if report.index_db_exists else 'no'}"
    )
    if report.last_sync_at is not None:
        print(f"last_sync_at={report.last_sync_at}")
    return report.exit_code


def _run_index(config_value: str, parquet_value: str | None, *, json_mode: bool) -> int:
    loaded = _load_config_with_error(config_value, json_mode=json_mode)
    if isinstance(loaded, int):
        return loaded
    config, config_path = loaded

    paths = resolve_output_paths(config, config_path)
    parquet_path = (
        resolve_cli_path(parquet_value, cwd=Path.cwd()) if parquet_value is not None else None
    )
    try:
        result = build_index(
            paths.corpus_dir.resolve(),
            paths.index_db.resolve(),
            parquet_path=parquet_path,
        )
    except IndexOperationError as exc:
        return _emit_error(exc.exit_code, str(exc), json_mode=json_mode)
    return _emit_index_result(result, json_mode=json_mode)


def _emit_index_result(result: IndexResult, *, json_mode: bool) -> int:
    if json_mode:
        print(
            json.dumps(
                {
                    "ok": result.exit_code == EXIT_SUCCESS,
                    "exit_code": result.exit_code,
                    "documents_indexed": result.documents_indexed,
                    "sections_indexed": result.sections_indexed,
                    "errors": result.errors,
                    "index_path": str(result.index_path),
                    "parquet_path": (
                        str(result.parquet_path) if result.parquet_path is not None else None
                    ),
                },
                ensure_ascii=False,
            )
        )
        return result.exit_code

    for message in result.error_messages:
        sys.stderr.write(f"error: {message}\n")
    if result.exit_code == EXIT_EMPTY_BATCH:
        sys.stderr.write("error: no Markdown documents found in corpus\n")
        return result.exit_code
    if result.documents_indexed == 0:
        return result.exit_code
    print(
        f"indexed {result.documents_indexed} documents in "
        f"{result.sections_indexed} sections -> {result.index_path}"
    )
    if result.parquet_path is not None:
        print(f"exported parquet -> {result.parquet_path}")
    return result.exit_code


def _run_search(
    query: str,
    *,
    config_value: str,
    source: str | None,
    limit: int,
    json_mode: bool,
) -> int:
    if not query.strip():
        return _emit_error(EXIT_EX_USAGE, "query must not be empty", json_mode=json_mode)
    if not 1 <= limit <= 100:
        return _emit_error(
            EXIT_EX_USAGE,
            "limit must be between 1 and 100",
            json_mode=json_mode,
        )

    loaded = _load_config_with_error(config_value, json_mode=json_mode)
    if isinstance(loaded, int):
        return loaded
    config, config_path = loaded

    known_sources = {source_config.name for source_config in config.sources}
    if source is not None and source not in known_sources:
        return _emit_error(
            EXIT_EX_USAGE,
            f"unknown source: {source}",
            json_mode=json_mode,
        )

    paths = resolve_output_paths(config, config_path)
    try:
        hits = search_index(
            paths.index_db.resolve(),
            query,
            source=source,
            limit=limit,
        )
    except IndexOperationError as exc:
        return _emit_error(exc.exit_code, str(exc), json_mode=json_mode)

    if json_mode:
        print(
            json.dumps(
                {
                    "ok": True,
                    "exit_code": EXIT_SUCCESS,
                    "query": query,
                    "source": source,
                    "hits": [hit.model_dump() for hit in hits],
                },
                ensure_ascii=False,
            )
        )
    elif not hits:
        print("no matches")
    else:
        for hit in hits:
            print(f"{hit.score:.6f}\t{hit.section_id}\t{hit.heading}\t{hit.url}")
    return EXIT_SUCCESS


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a canonical exit code."""
    parser = _build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if not raw_argv:
        parser.print_help()
        return EXIT_SUCCESS
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_EX_USAGE
    if args.command is None:
        parser.print_help()
        return EXIT_SUCCESS
    if args.command == "validate":
        return _run_validate(
            cast(str, args.config),
            json_mode=cast(bool, args.json),
        )
    if args.command == "sync":
        return _run_sync(
            cast(str, args.config),
            source_names=cast(tuple[str, ...] | None, args.source),
            dry_run=cast(bool, args.dry_run),
            prune=cast(bool, args.prune),
            no_index=cast(bool, args.no_index),
            json_mode=cast(bool, args.json),
        )
    if args.command == "status":
        return _run_status(
            cast(str, args.config),
            json_mode=cast(bool, args.json),
        )
    if args.command == "index":
        return _run_index(
            cast(str, args.config),
            cast(str | None, args.parquet),
            json_mode=cast(bool, args.json),
        )
    if args.command == "search":
        return _run_search(
            cast(str, args.query),
            config_value=cast(str, args.config),
            source=cast(str | None, args.source),
            limit=cast(int, args.limit),
            json_mode=cast(bool, args.json),
        )
    return EXIT_EX_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
