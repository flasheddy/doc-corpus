# doc-corpus

[![Verify](https://github.com/flasheddy/doc-corpus/actions/workflows/ci.yml/badge.svg)](https://github.com/flasheddy/doc-corpus/actions/workflows/ci.yml)

`doc-corpus` is a deterministic, manifest-driven documentation crawler. It mirrors discovered pages into canonical Markdown files, tracks crawl state in SQLite, and builds a rebuildable DuckDB full-text search index with optional Parquet export. Indexing and search are fully offline; only `sync` uses the network.

All configuration lives in `sources.toml`. v1 reads no environment variables or `.env` files.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- Docker (optional)

## Quick start

```bash
uv sync --frozen
uv run doc-corpus validate
uv run doc-corpus sync
uv run doc-corpus search "installation"
uv run doc-corpus status
uv run doc-corpus index --parquet out/sections.parquet
```

[`sources.toml`](sources.toml) defines the default sources and output paths. Relative output paths resolve from the manifest directory.

## Commands

| Command | Options |
| :--- | :--- |
| `doc-corpus` | Print help and exit `0`. |
| `doc-corpus --help` | Print help and exit `0`. |
| `doc-corpus --version` | Print `doc-corpus <version>` and exit `0`. |
| `validate` | `[--config PATH] [--json]` |
| `sync` | `[--config PATH] [--source NAME ...] [--dry-run] [--prune] [--no-index] [--json]` |
| `index` | `[--config PATH] [--parquet PATH] [--json]` |
| `search` | `<query> [--config PATH] [--source NAME] [--limit N] [--json]` |
| `status` | `[--config PATH] [--json]` |

`sync --dry-run` performs discovery and state comparison without writing files or databases. `sync --prune` removes stale corpus files after a successful state commit. `sync --no-index` skips the post-sync index rebuild.

An explicit `--source NAME` runs that source even when it is disabled in the manifest. `search --limit` defaults to `10` and accepts `1..100`.

## Outputs

| Path | Contents |
| :--- | :--- |
| `out/corpus/<source>/<slug>.md` | Canonical Markdown with JSON-quoted frontmatter. |
| `out/state.db` | SQLite crawl state and sync telemetry. |
| `out/index.duckdb` | Disposable DuckDB full-text search index. |
| `out/sections.parquet` | Optional Parquet export of the index sections. |

See [`data_dictionary.md`](data_dictionary.md) for the exact frontmatter, SQLite, DuckDB, Parquet, and JSON output schemas.

Every subcommand accepts `--json` and writes one UTF-8 JSON document to stdout. Parser syntax errors print usage to stderr and exit `64` without JSON.

## Exit codes

| Code | Meaning |
| :--- | :--- |
| `0` | Success. |
| `1` | Manifest, discovery, extraction, frontmatter, or hash validation error. |
| `3` | Empty batch: no enabled sources, zero discovered URLs, or no Markdown documents. |
| `64` | Usage error: invalid arguments, unknown source, unsafe output path, or missing required input. |
| `69` | Runtime unavailable: upstream HTTP failure, transport error, SQLite/DuckDB error, missing extension, or Parquet failure. |

## Container

```bash
docker build -t doc-corpus:latest .
docker run --rm --read-only doc-corpus:latest validate
mkdir -p out
docker run --rm --read-only -v "$PWD/out:/app/out" doc-corpus:latest sync
```

The image runs as the non-root `appuser` and includes `/app/sources.toml`, so `validate` and `sync` work against the default manifest and `/app/out`.

With `--read-only`, mount a writable volume at `/app/out` for `sync` and `index`. Mount it for `status` or `sync --dry-run` too when `/app/out/state.db` already exists: SQLite read-only WAL connections may create or map `-shm` files in the database directory. `immutable=1` is not used.

## Development

```bash
just check
just lint-md
just preview
just run
```

`just check` runs the offline verification suite. `just lint-md` checks Markdown on the host. `just preview` performs a dry-run sync. `just run` creates `out/` and performs a full sync.

## License

MIT — see [LICENSE](LICENSE).
