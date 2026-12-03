# Data Dictionary

`doc-corpus` produces four artifact types: canonical Markdown, SQLite crawl state, a DuckDB full-text search index, and an optional Parquet export. Markdown files are the canonical corpus; the databases are operational or derived artifacts.

| Artifact | Path | Role |
| :--- | :--- | :--- |
| Canonical Markdown | `<corpus_dir>/<source>/<slug>.md` | Source of truth for document content. |
| Crawl state | `<state_db>` | SQLite cache, URL lifecycle, and sync telemetry. |
| Search index | `<index_db>` | Rebuildable DuckDB FTS index. |
| Parquet export | `--parquet <path>` | Optional section export from the index. |

## Canonical Markdown

Each document starts at byte `0` with `---\n` and uses a strict JSON-quoted scalar frontmatter header. The five keys appear in this exact order. Comments, duplicate keys, unknown keys, out-of-order keys, and unquoted scalars are invalid.

| Key | Type | Constraint |
| :--- | :--- | :--- |
| `source` | string | Source identifier matching `^[a-z0-9][a-z0-9_]{0,62}$`. |
| `url` | string | Canonical HTTPS URL. |
| `title` | string | Single line, stripped length `1..500`. |
| `fetched_at` | string | UTC ISO-8601 timestamp. |
| `content_hash` | string | Lowercase `sha256(body.encode("utf-8")).hexdigest()`, 64 hex characters. |

```markdown
---
source: "uv"
url: "https://docs.astral.sh/uv/getting-started/installation.md"
title: "Installation"
fetched_at: "2026-12-02T12:00:00Z"
content_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
---

# Installation
```

The body is normalized Markdown that ends with one trailing newline and contains at least 20 non-whitespace characters. Runs of three or more newlines outside fenced code blocks collapse to two; fenced code content is preserved.

## SQLite `state.db`

Write initialization uses `PRAGMA user_version = 1`, `PRAGMA foreign_keys = ON`, and WAL mode. Read-only commands open `file:<path>?mode=ro` and never set `journal_mode = WAL` or `immutable=1`.

```sql
CREATE TABLE IF NOT EXISTS sources (
    name TEXT PRIMARY KEY CHECK (length(name) > 0),
    discovery TEXT NOT NULL CHECK (discovery IN ('llms_txt', 'sitemap', 'seed_links')),
    entry_url TEXT NOT NULL CHECK (entry_url LIKE 'https://%'),
    format TEXT NOT NULL CHECK (format IN ('markdown', 'html')),
    last_synced_at TEXT NOT NULL CHECK (length(last_synced_at) > 0)
) STRICT;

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

CREATE UNIQUE INDEX IF NOT EXISTS idx_urls_active_source_slug
    ON urls (source, slug)
    WHERE status = 'active';

CREATE INDEX IF NOT EXISTS idx_urls_source_status
    ON urls (source, status);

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
```

`http_status`, `etag`, `last_modified`, `content_hash`, `local_path`, and `error_message` are nullable. All other columns are `NOT NULL`. `local_path` is relative to `corpus_dir` (for example, `uv/page.md`). `sources_requested` is a JSON array of source names.

`sync_runs.exit_code` records the pre-index crawl outcome. The process exit code from `sync` may differ when the post-sync index step runs.

## DuckDB `index.duckdb`

The index is disposable and rebuilt offline from Markdown. The `sections` table is:

```sql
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
```

`section_id` has the form `<source>:<slug>:<ordinal>`, where `ordinal` is a zero-padded four-digit sequence such as `0000`.

FTS indexes `doc_title`, `heading`, and `body` with `stemmer = 'none'`, `stopwords = 'none'`, `ignore = '[^a-z0-9_]+'`, and `lower = 1`. Search is conjunctive BM25, ordered by `score DESC, section_id ASC`.

The Parquet export contains the same ten columns in this order: `section_id`, `source`, `slug`, `url`, `doc_title`, `heading`, `heading_level`, `body`, `local_path`, `content_hash`. `heading_level` is an integer; all other columns are strings. The export is ordered by `source, slug, section_id` and compressed with ZSTD.

```sql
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
) TO '<escaped_temp_parquet_path>' (FORMAT PARQUET, COMPRESSION ZSTD);
```

The index file is replaced atomically before the Parquet step. A Parquet failure leaves the newly built index in place and returns exit `69` with the common error object (no index report is produced).

## JSON output

With `--json`, every subcommand writes one UTF-8 JSON document to stdout. Parser syntax errors before option binding print usage to stderr and exit `64` without JSON.

Preflight and fatal runtime failures use the common error object only when no command report exists. Once a command produces a report, the report object is emitted even when its `exit_code` is non-zero; `index` therefore emits its report object for isolated per-file failures, including exit `69`.

| Error field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Always `false`. |
| `exit_code` | integer | Canonical exit code. |
| `error` | string | Human-readable failure detail. |

### `validate`

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Validation succeeded. |
| `exit_code` | integer | Process exit code. |
| `config_path` | string | Absolute manifest path. |
| `sources_total` | integer | Number of manifest sources. |
| `sources_enabled` | integer | Number of enabled sources. |

### `sync`

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Final process exit code is `0`. |
| `exit_code` | integer | Final process exit code, including any index step. |
| `dry_run` | boolean | Dry-run mode. |
| `indexed` | boolean | A post-sync index build completed. |
| `index_exit_code` | integer or null | Post-sync index exit code, or null when not attempted. |
| `sources` | array | Per-source results. |

Each `sources` entry:

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `source` | string | Source name. |
| `discovered` | integer | URLs discovered. |
| `written` | integer | Markdown files written. |
| `not_modified` | integer | Conditional `304` responses. |
| `unchanged` | integer | Fetched documents identical to disk. |
| `stale` | integer | Previously active URLs no longer discovered. |
| `pruned` | integer | Stale rows pruned. |
| `errors` | integer | Per-page failures. |
| `exit_code` | integer | Source batch exit code. |

### `index`

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Index build exit code is `0`. |
| `exit_code` | integer | Process exit code. |
| `documents_indexed` | integer | Valid Markdown documents indexed. |
| `sections_indexed` | integer | Sections written to `sections`. |
| `errors` | integer | Per-document read or validation failures. |
| `index_path` | string | Absolute index path. |
| `parquet_path` | string or null | Absolute Parquet path, or null when no file was written. |

### `search`

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Query completed. |
| `exit_code` | integer | Process exit code. |
| `query` | string | Query text as supplied. |
| `source` | string or null | Source filter, or null when unfiltered. |
| `hits` | array | Matching sections ordered by `score DESC, section_id ASC`. |

Each hit has exactly these fields:

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `section_id` | string | Section identity. |
| `source` | string | Source name. |
| `slug` | string | Document slug. |
| `url` | string | Canonical HTTPS URL. |
| `doc_title` | string | Document title. |
| `heading` | string | Section heading. |
| `heading_level` | integer | Heading level `1..3`. |
| `body` | string | Section body. |
| `local_path` | string | Relative Markdown path. |
| `score` | number | BM25 score. |

### `status`

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `ok` | boolean | Inventory completed. |
| `exit_code` | integer | Process exit code. |
| `state_db_exists` | boolean | `state.db` is present. |
| `corpus_dir_exists` | boolean | Corpus directory is present. |
| `index_db_exists` | boolean | `index.duckdb` is present. |
| `total_sources` | integer | Sources recorded in state. |
| `active_urls` | integer | Active URL rows. |
| `stale_urls` | integer | Stale URL rows. |
| `error_urls` | integer | Error URL rows. |
| `corpus_files` | integer | Non-hidden Markdown files. |
| `indexed_sections` | integer | Sections in the index. |
| `last_sync_at` | string or null | Last recorded sync finish time, or null when no run exists. |

Path fields are resolved absolute strings. `search` reports `ok: true` and exit `0` when a valid query returns zero hits. `status` reports `ok: true` and exit `0` when output artifacts are missing, with zero counts.
