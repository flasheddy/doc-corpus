# `doc-corpus` v1 Specification

## 1. Overview & Design Goals

`doc-corpus` v1 is a deterministic, manifest-driven asynchronous documentation crawler, atomic local Markdown mirror, and rebuildable DuckDB full-text search (FTS) corpus builder.

Core architectural invariants:

- **Canonical disk truth**: Normalized Markdown files on disk (`<corpus_dir>/<source>/<slug>.md`) with a deterministic, strict JSON-quoted scalar frontmatter header are the canonical corpus artifact.
- **Durable crawl state**: Standard-library SQLite (`state.db`) tracks conditional HTTP caching (`ETag`, `Last-Modified`), URL lifecycle (`active`, `stale`, `error`), and sync run telemetry.
- **Disposable derived index**: DuckDB (`index.duckdb`) and optional Parquet exports are purely derived offline artifacts rebuilt deterministically from disk Markdown without network or SQLite access.
- **Single-writer + concurrent-readers concurrency**: `doc-corpus` supports one active writer (`sync` or `index`) alongside concurrent read-only readers (`search`, `status`, `sync --dry-run`). Concurrent overlapping writers targeting the same output paths are unsupported operationally (SQLite `BEGIN IMMEDIATE` + `busy_timeout = 5000` serializes brief overlaps and fails closed with `EXIT_UNAVAILABLE = 69` on sustained lock contention).
- **Fail-closed boundaries**: All network inputs, redirects, manifest configs, filesystem paths, and extracted documents are validated before disk or database mutation (no environment variables or `.env` files are consumed in v1). Partial item failures are isolated per item, never overwrite healthy `.md` files, and resolve batch exit codes strictly via `doc_corpus.exit_codes.resolve_batch_exit` paired with explicit empty-batch pre-checks.

### Non-Goals (v1)

- Browser automation, JavaScript rendering, or anti-bot/CAPTCHA solving.
- Heuristic boilerplate guessing (`trafilatura`, `readability`, `markdownify`, `beautifulsoup4`).
- Vector embeddings, chunk overlap heuristics, or external search servers.
- Environment-variable configuration or `.env` secret loading (all v1 anchor sources are public HTTPS endpoints).
- Unrequested CSV or preview dataset outputs.

## 2. Package Layout & Dependencies

### 2.1 Locked Dependencies

Runtime dependencies to add in `pyproject.toml` (`[project.dependencies]`, Python `>=3.13`, public PyPI only):

| Package | Role |
| :--- | :--- |
| `httpx` | Async HTTP/1.1 client with manual redirect validation and streaming byte caps |
| `selectolax` | Fast deterministic HTML5 parsing and DOM walking via Lexbor (`LexborHTMLParser`) |
| `pydantic` | Strict frozen v2 models (`extra="forbid"`, `frozen=True`, `strict=True`) for config and domain records |
| `duckdb` | Embedded `sections` table, BM25 FTS query engine, and native `PARQUET` export (pinned to `duckdb==2.0.1` in exact version parity with `duckdb-core-ext-fts==2.0.1`) |
| `duckdb-core-ext-fts` | Verified offline-FTS target pair (`duckdb-core-ext-fts==2.0.1` matching `duckdb==2.0.1`); repackages DuckDB's official signed `fts` extension binary into a PyPI wheel so `fts` ships inside `uv.lock` with zero Git-vendored binaries and zero runtime network downloads |

Version policy: `duckdb==2.0.1` and `duckdb-core-ext-fts==2.0.1` are pinned exactly. `httpx`, `selectolax`, and `pydantic` use `>=` lower bounds in `pyproject.toml`; `uv.lock` records the exact resolved versions. `pytest-asyncio>=0.24.0` uses a lower bound in the `dev` group.

Standard library modules used directly: `sqlite3`, `tomllib`, `xml.etree.ElementTree`, `hashlib`, `asyncio`, `argparse`, `json`, `re`, `sysconfig`, `datetime` (timezone-aware `UTC`), and `urllib.parse`.

Development dependency group (`[dependency-groups].dev`):

- Existing: `basedpyright>=1.18.0`, `pytest>=8.3.0`, `ruff>=0.6.0`
- Add: `pytest-asyncio>=0.24.0` for async unit and fault-injection tests

### 2.2 Module Architecture (`src/doc_corpus/`)

Every module owns a concrete runtime responsibility with zero placeholder stubs or unused exports:

| Module | Responsibility |
| :--- | :--- |
| `__init__.py` | Package version metadata (`package_version`) |
| `__main__.py` | `python -m doc_corpus` entry point |
| `boundary.py` | Existing vendored stdlib guards (`validate_https_url`, `normalize_host`, `atomic_write_text`, `atomic_write_bytes`, `load_dotenv`, `BoundaryError`) — **reused unmodified** (`validate_https_url`, `normalize_host`, `atomic_write_text`, and `BoundaryError` are called by runtime modules; `load_dotenv` is not invoked by the CLI since v1 consumes zero environment variables). v1 is keyless: `boundary.py` remains untouched and no `.env.example` ships. |
| `exit_codes.py` | Existing canonical exit codes (`0`, `1`, `3`, `64`, `69`) and `resolve_batch_exit` — **reused unmodified** |
| `config.py` | `tomllib` manifest loader, path resolution, and strict frozen Pydantic `CorpusConfig` models |
| `models.py` | Strict frozen Pydantic domain records (`DiscoveredPage`, `ExtractedDocument`, `CorpusDocument`, `IndexedSection`, `SearchHit`, `SourceSyncResult`, `SyncReport`, `StatusReport`); report and search field lists are frozen in §7.3 |
| `http.py` | `AsyncHttpClient` with per-host semaphore + monotonic rate pacing, manual validated redirects, streaming byte limit, conditional GETs, strict UTF-8 decode, and bounded retry |
| `discovery.py` | `llms_txt`, `sitemap`, and `seed_links` discovery engines, URL canonicalization, prefix/regex filtering, deterministic slug derivation, and `min_pages`/`max_pages` guards |
| `extract.py` | Track A fence-aware Markdown normalization, Track B `selectolax` HTML-to-Markdown walker, strict JSON-quoted scalar frontmatter codec, and `H1`–`H3` section chunker |
| `state.py` | SQLite `state.db` schema bootstrap (`PRAGMA user_version = 1`), single-transaction post-I/O write batching, and `?mode=ro` read-only inspection |
| `sync.py` | Batch sync orchestrator (startup `.tmp` sweep, atomic in-place `.md` writes, post-I/O SQLite commit, post-commit `--prune` sweep, and `--dry-run`) |
| `index.py` | Pure offline Markdown scanner (skipping hidden dotfiles/directories), offline `.duckdb_extensions` FTS loader, atomic DuckDB builder, conjunctive BM25 searcher, and atomic Parquet exporter |
| `cli.py` | `_UsageArgumentParser` subcommands (`validate`, `sync`, `index`, `search`, `status`), pre-flight path and flag guards, and human/JSON formatters |

## 3. Configuration Contract (`sources.toml`)

Manifest files are UTF-8 TOML parsed with `tomllib.loads` and validated by frozen Pydantic v2 models configured with `ConfigDict(frozen=True, extra="forbid", strict=True)`. Because `tomllib.loads` materializes TOML arrays as Python `list` instances, every `tuple[str, ...]` field (and `CorpusConfig.sources: tuple[SourceConfig, ...]`) sets `Field(strict=False)` on the outer `tuple` container while keeping element types strict (`StrictStr` / strict `SourceConfig`). Unknown keys at top-level, `[settings]`, or `[[sources]]` fail validation closed (`EXIT_SCHEMA_ERROR = 1`).

### 3.1 `[settings]` Schema

| Field | Type | Default | Constraints |
| :--- | :--- | :--- | :--- |
| `user_agent` | `str` | *(required)* | Stripped length `1..256`; must not contain `\r` or `\n` |
| `allowed_hosts` | `tuple[StrictStr, ...]` | *(required)* | `Field(strict=False)` on outer `tuple`; non-empty; every item normalized via `boundary.normalize_host(..., reject_private=True)` |
| `timeout_seconds` | `StrictFloat \| StrictInt` | `15.0` | Normalized to `float`; `1.0 <= value <= 120.0` |
| `max_concurrency_per_host` | `int` | `4` | `1 <= value <= 16` |
| `min_interval_seconds` | `StrictFloat \| StrictInt` | `0.25` | Normalized to `float`; `0.0 <= value <= 60.0` |
| `max_response_bytes` | `int` | `5_242_880` | `1_024 <= value <= 10_485_760` (1 KiB to 10 MiB; default 5 MiB) |
| `corpus_dir` | `str` | `"out/corpus"` | Non-empty path string |
| `state_db` | `str` | `"out/state.db"` | Non-empty path string |
| `index_db` | `str` | `"out/index.duckdb"` | Non-empty path string |

**Path resolution rule**: Relative `corpus_dir`, `state_db`, and `index_db` values resolve relative to `config_path.resolve().parent`. Absolute paths are used directly. CLI path flags (`--config`, `--parquet`) resolve relative to the process current working directory (`Path.cwd()`).

### 3.2 `[[sources]]` Schema

`CorpusConfig.sources` (`Annotated[tuple[SourceConfig, ...], Field(strict=False)]`) is a non-empty tuple of `SourceConfig` entries with unique `name` values. All `tuple[StrictStr, ...]` fields below set `Field(strict=False)` on the outer `tuple` so `tomllib` lists validate under `strict=True`:

| Field | Type | Default | Constraints |
| :--- | :--- | :--- | :--- |
| `name` | `str` | *(required)* | Matches `^[a-z0-9][a-z0-9_]{0,62}$`; unique across `sources` |
| `enabled` | `bool` | `True` | Controls inclusion in default `doc-corpus sync` |
| `discovery` | `Literal["llms_txt", "sitemap", "seed_links"]` | *(required)* | Discovery strategy |
| `entry_url` | `str` | *(required)* | Validated via `boundary.validate_https_url(..., allowed_hosts=settings.allowed_hosts)` |
| `include_prefixes` | `tuple[StrictStr, ...]` | *(required)* | `Field(strict=False)`; non-empty; each prefix validated against `settings.allowed_hosts` |
| `exclude_prefixes` | `tuple[StrictStr, ...]` | `()` | `Field(strict=False)`; optional HTTPS URL prefixes validated against `settings.allowed_hosts` |
| `exclude_regex` | `str \| None` | `None` | Optional valid Python regex (`re.compile` checked at config validation) |
| `link_selector` | `str \| None` | `None` | Required non-empty CSS selector iff `discovery == "seed_links"`; must be `None` otherwise |
| `format` | `Literal["markdown", "html"]` | *(required)* | Extraction track |
| `min_pages` | `int` | *(required)* | `1 <= min_pages <= max_pages` |
| `max_pages` | `int` | *(required)* | `min_pages <= max_pages <= 5_000` |
| `content_selector` | `str \| None` | `None` | Required non-empty CSS selector iff `format == "html"`; must be `None` when `format == "markdown"` |
| `unwrap_selectors` | `tuple[StrictStr, ...]` | `()` | `Field(strict=False)`; allowed only when `format == "html"`; must be `()` when `format == "markdown"` |
| `strip_selectors` | `tuple[StrictStr, ...]` | `()` | `Field(strict=False)`; allowed only when `format == "html"`; must be `()` when `format == "markdown"` |

### 3.3 v1 Anchor Sources Manifest

Default enabled v1 corpus (~198 pages across 5 sources) plus 1 opt-in source (`ruff_rules`, 977 HTML pages):

| Source | Enabled | Discovery | `entry_url` | Format | Expected Pages | Bounds (`min`..`max`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `uv` | `true` | `llms_txt` | `https://docs.astral.sh/uv/llms.txt` | `markdown` | ~55 | `25..200` |
| `ruff` | `true` | `llms_txt` | `https://docs.astral.sh/ruff/llms.txt` | `markdown` | ~15 | `10..200` |
| `ty` | `true` | `llms_txt` | `https://docs.astral.sh/ty/llms.txt` | `markdown` | ~28 | `5..150` |
| `helix` | `true` | `seed_links` | `https://docs.helix-editor.com/toc.html` | `html` | ~27 | `15..150` |
| `opencode` | `true` | `sitemap` | `https://opencode.ai/docs/sitemap.xml` | `html` | 73 | `50..250` |
| `ruff_rules` | `false` | `seed_links` | `https://docs.astral.sh/ruff/rules/` | `html` | 977 | `800..1500` |

Canonical `sources.toml` manifest (verified by unit test against `doc-corpus validate`):

```toml
[settings]
user_agent = "doc-corpus/0.1.0"
allowed_hosts = [
    "docs.astral.sh",
    "docs.helix-editor.com",
    "opencode.ai",
]
timeout_seconds = 15.0
max_concurrency_per_host = 4
min_interval_seconds = 0.25
max_response_bytes = 5242880
corpus_dir = "out/corpus"
state_db = "out/state.db"
index_db = "out/index.duckdb"

[[sources]]
name = "uv"
enabled = true
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/uv/llms.txt"
include_prefixes = ["https://docs.astral.sh/uv/"]
format = "markdown"
min_pages = 25
max_pages = 200

[[sources]]
name = "ruff"
enabled = true
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/ruff/llms.txt"
include_prefixes = ["https://docs.astral.sh/ruff/"]
exclude_prefixes = ["https://docs.astral.sh/ruff/rules/"]
format = "markdown"
min_pages = 10
max_pages = 200

[[sources]]
name = "ty"
enabled = true
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/ty/llms.txt"
include_prefixes = ["https://docs.astral.sh/ty/"]
format = "markdown"
min_pages = 5
max_pages = 150

[[sources]]
name = "helix"
enabled = true
discovery = "seed_links"
entry_url = "https://docs.helix-editor.com/toc.html"
include_prefixes = ["https://docs.helix-editor.com/"]
exclude_prefixes = ["https://docs.helix-editor.com/toc.html"]
link_selector = "ol.chapter a"
format = "html"
min_pages = 15
max_pages = 150
content_selector = "main"
unwrap_selectors = ["a.header"]
strip_selectors = ["nav"]

[[sources]]
name = "opencode"
enabled = true
discovery = "sitemap"
entry_url = "https://opencode.ai/docs/sitemap.xml"
include_prefixes = ["https://opencode.ai/docs/"]
exclude_prefixes = [
    "https://opencode.ai/docs/ar/",
    "https://opencode.ai/docs/bs/",
    "https://opencode.ai/docs/da/",
    "https://opencode.ai/docs/de/",
    "https://opencode.ai/docs/es/",
    "https://opencode.ai/docs/fr/",
    "https://opencode.ai/docs/it/",
    "https://opencode.ai/docs/ja/",
    "https://opencode.ai/docs/ko/",
    "https://opencode.ai/docs/nb/",
    "https://opencode.ai/docs/pl/",
    "https://opencode.ai/docs/pt-br/",
    "https://opencode.ai/docs/ru/",
    "https://opencode.ai/docs/th/",
    "https://opencode.ai/docs/tr/",
    "https://opencode.ai/docs/zh-cn/",
    "https://opencode.ai/docs/zh-tw/",
]
format = "html"
min_pages = 50
max_pages = 250
content_selector = "article"
unwrap_selectors = ['button[data-slot="heading-link"]']
strip_selectors = [
    'footer[data-slot="article-footer"]',
    'div[data-slot="code-head"]',
    'button[data-slot="code-copy"]',
    'span[data-slot="heading-copied"]',
]

[[sources]]
name = "ruff_rules"
enabled = false
discovery = "seed_links"
entry_url = "https://docs.astral.sh/ruff/rules/"
include_prefixes = ["https://docs.astral.sh/ruff/rules/"]
exclude_regex = '^https://docs\.astral\.sh/ruff/rules/?$'
link_selector = "article a[href]"
format = "html"
min_pages = 800
max_pages = 1500
content_selector = "article"
unwrap_selectors = ["a.toclink"]
strip_selectors = ["a.headerlink"]
```

### 3.4 Discovery Mechanics & Deterministic Slug Derivation

1. **Candidate extraction**:
   - `llms_txt`: Scan `entry_url` response line-by-line outside fenced code blocks (` ``` ` / `~~~`) using a balanced-parenthesis Markdown inline link scanner (`[label](destination)` where `destination` allows balanced `(...)` pairs without unescaped whitespace or ASCII control characters). Strip inline Markdown formatting markers (`**`, `*`, `` ` ``) and collapse internal whitespace when capturing `discovered_title` fallback.
   - `sitemap`: Reject raw XML bodies containing `<!DOCTYPE` or `<!ENTITY` (case-insensitive defense-in-depth; `EXIT_SCHEMA_ERROR = 1`). Parse via `xml.etree.ElementTree.fromstring` ignoring optional XML namespaces (`{*}urlset`, `{*}sitemapindex`). For `<urlset>`, collect `<url><loc>` values. For `<sitemapindex>`, fail closed with `EXIT_SCHEMA_ERROR = 1` if child `<sitemap><loc>` count exceeds `32` or if a child document is itself a nested `<sitemapindex>` (depth capped at `1`); validate each child URL against `boundary.validate_https_url(..., allowed_hosts=settings.allowed_hosts)` (`BoundaryError` -> `EXIT_SCHEMA_ERROR = 1`) and fetch child `<urlset>` documents.
   - `seed_links`: Parse `entry_url` HTML via `LexborHTMLParser`, query `source.link_selector`, read `href`, resolve via `urljoin(entry_url, href)`, and discard candidates whose normalized hostname differs from `entry_url`'s normalized hostname. Strip inline Markdown markers (`**`, `*`, `` ` ``) and collapse whitespace on anchor text when capturing `discovered_title` fallback.
2. **Canonicalization & filtering**:
   - Resolve relative URLs against `entry_url`, strip `#fragment`, skip candidates with non-`https` schemes or non-empty `?query` components.
   - Normalize scheme and hostname to lowercase, eliding explicit `:443` port.
   - Filter: candidate must start with at least one `source.include_prefixes` entry, must not start with any `source.exclude_prefixes` entry, and must not match `source.exclude_regex` (`re.search`) when set.
   - Validate surviving URLs via `boundary.validate_https_url(url, allowed_hosts=settings.allowed_hosts)` (`BoundaryError` -> `EXIT_SCHEMA_ERROR = 1`).
   - Deduplicate preserving first-seen discovery order.
3. **Deterministic flat `slug` derivation**:
   - Strip the longest matching prefix from `source.include_prefixes` from the canonical URL.
   - URL-decode percent-encoded path bytes via `urllib.parse.unquote(..., errors="strict")` (`UnicodeDecodeError` -> `EXIT_SCHEMA_ERROR = 1`). Reject decoded strings containing NUL or `\` characters (`EXIT_SCHEMA_ERROR = 1`).
   - Strip leading and trailing `/`. Split any non-empty remainder on `/` **after** `unquote` so `%2F`-encoded slashes and `%2E%2E` segments are exposed as path segments; if any raw segment is an empty mid-path segment (`//`), `"."`, or `".."` (traversal attempt), fail the **entire source** closed (`EXIT_SCHEMA_ERROR = 1`) **at discovery time** (not isolated per-item).
   - On the final segment, strip trailing `.md`, `.html`, or `.htm` suffix; if the final segment is `"index"`, drop it.
   - If zero segments remain, `slug = "index"`. Otherwise lowercase every segment, validate each segment strictly against `^[a-z0-9][a-z0-9._-]*$` (failing closed with `EXIT_SCHEMA_ERROR = 1` on any invalid character or leading non-alphanumeric character such as `.foo` or `-foo`), and join segments with `--` (e.g., `getting-started/installation.md` -> `getting-started--installation`).
   - Enforce `1 <= len(slug.encode("utf-8")) <= 200` (failing closed with `EXIT_SCHEMA_ERROR = 1` if exceeded) so `boundary.atomic_write_text` temp filenames (`.<slug>.md.<rand>.tmp`) never exceed POSIX `NAME_MAX` (255 bytes).
   - **Collision guard**: If two distinct canonical URLs in a source produce the same `slug`, fail that source closed (`EXIT_SCHEMA_ERROR = 1`).
4. **Cardinality guard**:
   - Explicit empty pre-check: `len(pages) == 0` -> source fails with `EXIT_EMPTY_BATCH` (`3`).
   - `0 < len(pages) < source.min_pages` or `len(pages) > source.max_pages` -> source fails closed with `EXIT_SCHEMA_ERROR` (`1`). No URLs for that source are marked `stale` or pruned when discovery fails.

## 4. Async HTTP Ingress & Conditional Caching (`http.py`)

### 4.1 Client & Transport Boundary

- Instantiate `httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(settings.timeout_seconds), headers={"User-Agent": settings.user_agent})`.
- Every outbound request URL and every redirect hop (`301`, `302`, `303`, `307`, `308`) is validated via `boundary.validate_https_url(..., allowed_hosts=settings.allowed_hosts)` before sending bytes.
- Any `3xx` redirect status (`301`, `302`, `303`, `307`, `308`) missing a non-empty `Location` header—or any other unexpected `3xx` status—fails closed without retry as `EXIT_UNAVAILABLE` (`69`).
- Maximum **3 redirect hops** per fetch; exceeding 3 hops fails with `EXIT_UNAVAILABLE` (`69`), and redirecting to a non-HTTPS, private, or non-allowlisted target fails with `EXIT_SCHEMA_ERROR` (`1` via `BoundaryError`).
- Per-host concurrency and rate pacing (keyed by normalized hostname):
  - `asyncio.Semaphore(settings.max_concurrency_per_host)` limits concurrent in-flight requests per host.
  - Per-host `asyncio.Lock` + monotonic timestamp (`time.monotonic()`) spaces request starts by at least `settings.min_interval_seconds`.

### 4.2 Streaming Size Cap, Magic-Byte Guard, & Strict UTF-8

- Inspect `Content-Length` header if present: if it parses cleanly as a non-negative integer (`content_length.strip().isdigit()`) and exceeds `settings.max_response_bytes`, abort immediately before reading the body (`EXIT_UNAVAILABLE = 69`). If `Content-Length` is absent or non-numeric, skip the declared-size pre-check and rely on the streamed byte cap below.
- Stream response chunks via `response.aiter_bytes()` into a bounded buffer; abort the stream immediately if accumulated bytes exceed `settings.max_response_bytes` (`EXIT_UNAVAILABLE = 69`).
- Reject binary payloads before decoding: fail closed (`EXIT_SCHEMA_ERROR = 1`) if body contains NUL bytes (`\x00`), starts with binary magic bytes (`%PDF-`, `\x89PNG`, `GIF8`, `\xff\xd8\xff`, `PK\x03\x04`, `\x1f\x8b`), or returns an incompatible media type. Media-type checks compare the case-insensitive essence before `;` against these allowlists:
  - `llms_txt` discovery and `format = "markdown"` pages: `text/markdown`, `text/x-markdown`, `text/plain`.
  - `seed_links` discovery and `format = "html"` pages: `text/html`, `application/xhtml+xml`.
  - `sitemap` discovery (including child sitemaps): `application/xml`, `text/xml`, `application/xhtml+xml`, `text/plain` **without** requiring `; charset=utf-8` on the `Content-Type` header.
  - Missing or other media types fail closed (`EXIT_SCHEMA_ERROR = 1`).
- Decode response bytes strictly with `raw_bytes.decode("utf-8", errors="strict")` (stripping optional leading UTF-8 BOM `\ufeff`). Invalid UTF-8 sequences fail closed (`EXIT_SCHEMA_ERROR = 1`).

### 4.3 Conditional GETs & Weak ETag Preservation

- Discovery endpoints (`entry_url` and child sitemaps) always issue unconditional `GET` requests. Any unexpected `304 Not Modified` returned for an unconditional request (including discovery endpoints or uncached page fetches) fails closed as an upstream protocol error (`EXIT_UNAVAILABLE = 69`).
- Page fetches attach conditional headers keyed by canonical `url` from SQLite **only when** a prior row exists AND `row.local_path` is non-null AND `(corpus_dir / row.local_path).is_file()` is `True` (forcing an unconditional `GET` to self-heal if a local `.md` file was deleted out-of-band):
  - Send `If-None-Match: <row.etag>` when `row.etag` is non-empty (including weak validators `W/"..."` verbatim).
  - Send `If-Modified-Since: <row.last_modified>` when `row.last_modified` is non-empty.
- On `304 Not Modified` (in response to a conditional page fetch):
  - Existing `<corpus_dir>/<source>/<slug>.md` is untouched on disk.
  - SQLite updates `http_status = 304`, `status = 'active'`, `last_fetched_at = <now_utc>`, `error_message = NULL`, `etag = response.headers.get("etag") or row.etag` (**preserving stored weak/strong `ETag` when upstream omits `ETag` on `304`**), and `last_modified = response.headers.get("last-modified") or row.last_modified`.

### 4.4 Bounded Retries

- Maximum `3` attempts total (1 initial + 2 retries) per HTTP hop.
- Retryable errors:
  - Transient transport exceptions: `httpx.TimeoutException`, `httpx.ConnectError`, `httpx.ReadError`, `httpx.RemoteProtocolError` (backoff `0.5s`, `1.0s`).
  - HTTP `429` and `503`:
    - If `Retry-After` is absent: backoff `0.5s`, `1.0s`.
    - If `Retry-After` is a numeric value (`float`/`int` seconds) with `0.0 <= value <= 10.0`: sleep `max(value, settings.min_interval_seconds)` before retrying.
    - If `Retry-After` is non-numeric or `> 10.0`: fail immediately without sleeping (`EXIT_UNAVAILABLE = 69`).
- All other non-`200` (and non-conditional `304`) statuses fail immediately without retry (`EXIT_UNAVAILABLE = 69`).

## 5. Two-Track Extraction & Validation (`extract.py`)

### 5.1 Track A (`format = "markdown"`)

1. Normalize line endings (`\r\n` and `\r` -> `\n`).
2. Walk lines with a CommonMark fenced-code state machine (`3+` leading backticks `` ``` `` or tildes `~~~` with up to 3 leading spaces; closing fence requires matching character and length `>=` opening fence).
3. **Outside fenced code blocks only**:
   - Rewrite link-wrapped ATX headings matching `^(#{1,6}) \[(.+?)\]\(#[^)]+\)\s*$` to `\1 \2`.
   - Strip trailing horizontal whitespace on lines.
4. **Inside fenced code blocks**: preserve lines byte-for-byte (apart from `\r\n` -> `\n`).
5. **No HTML stripping**: never invoke an HTML parser or angle-bracket tag regex on Track A content so literal placeholders (`<RULE_CODE>`, `<PATH>`, `Vec<T>`) survive untouched.
6. **Title resolution**: first `H1` (`^# (.+)$`) outside fences -> `discovered_title` from `llms.txt` -> first `H2`/`H3` outside fences -> else fail validation.

### 5.2 Track B (`format = "html"`)

Deterministic DOM-to-Markdown conversion via `selectolax.lexbor.LexborHTMLParser`:

1. Parse HTML string; capture `<head><title>` text fallback before DOM mutation.
2. Select content root with `parser.css_first(source.content_selector)`; if `None`, raise `ExtractionError` (`EXIT_SCHEMA_ERROR = 1`).
3. **Subtree pruning**:
   - Always `decompose()` built-in non-content elements inside root: `script`, `style`, `noscript`, `template`, `svg`, `iframe`.
   - For each selector in `source.strip_selectors`, `decompose()` all matching nodes inside root.
   - For each selector in `source.unwrap_selectors`, `unwrap()` all matching nodes inside root (preserving inner children and text nodes in place).
4. **AST walk rules**:
   - `h1`–`h6`: emit `\n\n{"#" * level} {inline_text}\n\n` with internal newlines collapsed to spaces.
   - `p`: emit `\n\n{inline_markdown}\n\n`.
   - `pre` / `pre > code`: extract raw text inside `code` (or `pre`). Resolve language hint from `data-language` / `data-lang` on `code`, `pre`, or parent wrapper, else `(?:language-|lang-|highlight-)([a-zA-Z0-9_+#.-]+)` class token on `code`, `pre`, or parent `.highlight` wrapper. Fence with `max(3, longest_backtick_run_in_code + 1)` backticks.
   - Inline `code` (not inside `pre`): wrap raw text with `N + 1` backticks (padded with single spaces when text contains backticks or starts/ends with space). Literal `<...>` tokens are preserved unstripped.
   - `ul` / `ol` / `li`: emit `"- "` or sequential `"1. "`, `"2. "` prefixes with `2 * depth` leading spaces for nested lists and multi-block list items.
   - `table`: emit compact GFM pipe tables (`| h1 | h2 |`, `| --- | --- |`, `| c1 | c2 |`) padded to uniform column width across rows, escaping literal `|` in cell content as `\|` and collapsing `<br>`/newlines in cells to single spaces.
   - `blockquote`: prefix inner lines with `"> "`.
   - `dl` / `dt` / `dd`: render `dt` as `**term**` and `dd` as `: description` paragraphs; `details` / `summary` render `**summary**` followed by inner blocks; `hr` renders `\n\n---\n\n`.
   - `strong`/`b` -> `**...**`; `em`/`i` -> `*...*`; `del`/`s` -> `~~...~~`; `a[href]` -> `[text](resolved_https_or_fragment_href)` (unwrap to plain `text` if `href` is non-HTTPS/non-fragment such as `javascript:`); `img[alt][src]` -> `![alt](resolved_src)` when `alt` is non-empty.
   - Container tags (`div`, `section`, `article`, `main`, `header`, `span`) recurse into child nodes without emitting HTML markup.
5. **Title resolution**: first `H1` inside content root -> first `H2` inside content root -> `<head><title>` -> `discovered_title` -> else fail validation.

### 5.3 Canonical Body Normalization, Frontmatter Subset, & Document Validation

Both tracks apply canonical whitespace normalization outside fenced code blocks: collapse 3+ consecutive newlines (`\n{3,}`) to `\n\n`, strip leading/trailing blank lines, and append a single trailing `\n`.

`ExtractedDocument` (`ConfigDict(frozen=True, extra="forbid", strict=True)`):

- `source`: valid source identifier
- `slug`: valid flat slug (`1..200` UTF-8 bytes)
- `url`: canonical URL validated via `boundary.validate_https_url`
- `title`: stripped single-line string (no `\r` or `\n`), `1 <= len(title) <= 500`
- `body`: normalized Markdown string ending with `\n`, `len(body.strip()) >= 20`
- `content_hash`: lowercase 64-char hex `sha256(body.encode("utf-8")).hexdigest()`

**Strict JSON-Quoted Frontmatter Subset**:

Rather than claiming generic YAML support, `doc-corpus` writes and parses a deterministic, strict JSON-quoted scalar frontmatter grammar:

- **Serialization**: Emit `"---\n"`, followed by the 5 keys in exact order (`source`, `url`, `title`, `fetched_at`, `content_hash`) formatted as `f'{key}: {json.dumps(value, ensure_ascii=False)}\n'`, followed by `"---\n\n"` and `body`.
- **Anchored splitting & parsing**:
  1. Require the file to begin at byte `0` with exact `"---\n"`.
  2. Locate the **first** closing `"\n---\n"` in `raw_text[4:]` (`header_block, sep, after = raw_text[4:].partition("\n---\n")`). Require `sep == "\n---\n"` and `after.startswith("\n")`, extracting `body = after[1:]`. Because splitting anchors exclusively to the first `"\n---\n"` after byte `0`, horizontal rules (`<hr>` rendered as `"\n\n---\n\n"`) anywhere inside `body` never corrupt body boundaries or `sha256(body.encode("utf-8")).hexdigest() == content_hash`.
  3. Parse `header_block.split("\n")`: every line must match `^([a-z_]+): (".*")$` with `json.loads` producing a `str` free of `\r`/`\n`. Duplicate keys, missing keys, unknown keys, out-of-order keys, comments, or unquoted scalars fail closed with `EXIT_SCHEMA_ERROR = 1`.

If extraction or Pydantic validation fails during `sync`, an existing healthy `.md` file on disk is **never** modified or deleted.

## 6. Storage Architecture & Crash-Safe Write Ordering

### 6.1 Filesystem Path Guards

Before opening SQLite/DuckDB in write mode or creating output directories (`AGENTS.md` Filesystem Safety):

- **Writable file target** (`state_db`, `index_db`, `--parquet <path>`): `target.parent.is_dir()` must be `True` and `target.is_dir()` must be `False` (otherwise fail before I/O with `EXIT_EX_USAGE = 64`).
- **Writable directory target** (`corpus_dir`): `corpus_dir.parent.is_dir()` must be `True` and if `corpus_dir.exists()`, `corpus_dir.is_dir()` must be `True` (not a regular file; otherwise fail before I/O with `EXIT_EX_USAGE = 64`).

### 6.2 SQLite Crawl State (`state.db`)

- **Write initialization (`sync` without `--dry-run`)**:
  - Open `sqlite3.connect(state_db, isolation_level=None)` (manual `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`); close immediately in `except BaseException` if initialization fails.
  - Execute `PRAGMA busy_timeout = 5000;`, `PRAGMA foreign_keys = ON;`, `PRAGMA journal_mode = WAL;`.
  - Inspect `PRAGMA user_version;`: if `0`, execute schema DDL + `PRAGMA user_version = 1;` inside a transaction; if `1`, verify required tables exist; if any other value, close and fail with `EXIT_UNAVAILABLE` (`69`).
- **Read-only inspection (`status`, `sync --dry-run`)**:
  - If `state_db` does not exist yet on disk (`not state_db.is_file()`), treat crawl state as empty without opening SQLite (do **not** fail with `sqlite3.OperationalError`; `sync --dry-run` plans all discovered URLs as new/unfetched and exits `0` if discovery succeeds).
  - When `state_db.is_file()` is `True`, open strictly with `sqlite3.connect(f"file:{uri_escaped_path}?mode=ro", uri=True)` (escaping `%`, `?`, `#` in path).
  - **Never** execute `PRAGMA journal_mode = WAL` and **never** pass `immutable=1`.

Exact SQLite DDL (`state.py`):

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

`sync_runs.exit_code` records the pre-index crawl outcome. When the post-sync index step runs, the CLI process exit for `sync` is `resolve_batch_exit([sync_exit_code, index_exit_code])`.

### 6.3 Markdown Corpus Format & Crash-Safe Write/Prune Ordering

**Authoritative ordering:** in-place atomic `.md` writes → single post-I/O SQLite commit → post-commit `--prune` sweep. This ordering overrides generic staging/rollback expectations: a commit failure never rewrites or removes already written valid `.md` files. Fault-injection tests assert no partial/`.tmp` files, atomic DB rollback, and preserved last-known-good files on extraction errors.

Each file at `<corpus_dir>/<source>/<slug>.md` uses the strict JSON-quoted frontmatter subset defined in `§5.3`:

```markdown
---
source: "uv"
url: "https://docs.astral.sh/uv/getting-started/installation.md"
title: "Installation"
fetched_at: "2026-12-02T12:00:00Z"
content_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
---

# Installation
...
```

**Idempotent write rule**: On `200 OK`, if `<corpus_dir>/<source>/<slug>.md` already exists on disk with identical `(source, url, title, content_hash)`, preserve the existing file (and its `fetched_at` frontmatter) untouched on disk while updating SQLite cache metadata.

**Crash-Safe Write & Prune Ordering (`sync` without `--dry-run`)**:

1. **Startup `.tmp` sweep**: If `corpus_dir.is_dir()`, scan `corpus_dir` and `<corpus_dir>/<source>/` and unlink any stray `*.tmp` files left behind by a prior hard crash (`SIGKILL` / power loss).
2. **Crawl & atomic in-place `.md` writes**: Run async discovery, conditional HTTP fetches, and two-track extraction/validation. Write new or changed valid Markdown documents directly in place to `<corpus_dir>/<source>/<slug>.md` via `boundary.atomic_write_text` (same-directory `.tmp` write + `fsync` + `os.replace`, cleaning up `.tmp` on `BaseException`). No staging directory or multi-file rollback journal is used.
3. **Single post-I/O SQLite commit**: After all crawl and `.md` file writes finish, open `BEGIN IMMEDIATE` on `state.db`, apply all `sources`, `urls` (`active`, `stale`, `error` — keeping `local_path` intact on `status = 'error'` rows whenever a prior last-known-good `.md` exists on disk, clearing `local_path = NULL` on any `stale` row superseded by an `active` `(source, slug)`, and under `--prune` deleting **only** `status = 'stale'` rows belonging to sources whose discovery succeeded in the current run while keeping `status = 'error'` rows and their `local_path` intact), and `sync_runs` rows, then execute `conn.commit()` (calling `conn.rollback()` and closing `conn` on `BaseException`). Upsert the configured `sources` row for every requested source even when discovery fails, without touching that source's `urls` rows.
4. **Post-commit `--prune` disk sweep**: Only **after** `conn.commit()` succeeds, if `--prune` is enabled, compute the unlink set for each source synced in the current run whose discovery succeeded strictly from: (a) the unshared `local_path` files of the `status = 'stale'` rows belonging to those sources that were pruned in Step 3, plus (b) true orphans on disk in `<corpus_dir>/<source>/` (`*.md` files not referenced by any `active` or `error` row in SQLite). Last-known-good `.md` files belonging to `status = 'error'` rows are **never** deleted, and unsynced sources or sources whose discovery failed are never swept.

### 6.4 Disposable DuckDB FTS Index & Opt-In Parquet Export (`index.py`)

**Offline FTS Extension Resolution**:

At DuckDB connection time (both during `index` build and `search` queries), resolve the wheel-installed `site-packages/.duckdb_extensions` directory (`Path(sysconfig.get_path("purelib")) / ".duckdb_extensions"`), pass `config={"extension_directories": [str(ext_dir)], "autoinstall_known_extensions": False}` (or execute `SET extension_directories = ['...']; SET autoinstall_known_extensions = false;`), and run explicit `LOAD fts;` (never `INSTALL fts`). Missing `.duckdb_extensions` or `LOAD fts` failure raises an error mapped to `EXIT_UNAVAILABLE = 69`.

**Index Build & Optional Parquet Export**:

`doc-corpus index` (and the post-sync index step when `--no-index` is not passed) scans `<corpus_dir>` with zero network or SQLite access:

1. **Hidden-entry skip & empty pre-check**: Traverse `<corpus_dir>/<source>/<slug>.md` in sorted `(source, slug)` order, **skipping all hidden dotfiles and dot-directories** (`path.name.startswith(".")`) at both `<corpus_dir>` and `<source>` levels. If `0` candidate `.md` files exist, return `EXIT_EMPTY_BATCH = 3` immediately before creating a temp DuckDB file.
2. **Frontmatter & hash verification**: Parse each `.md` file with the anchored strict JSON-quoted frontmatter parser (`§5.3`); verify `source == file.parent.name`, `slug == file.stem`, valid URL via `boundary.validate_https_url` (`BoundaryError` -> `EXIT_SCHEMA_ERROR = 1`), and `sha256(body.encode("utf-8")).hexdigest() == frontmatter.content_hash` via `CorpusDocument`. Per-file validation errors are isolated and recorded as `EXIT_SCHEMA_ERROR = 1`. If `0` valid documents remain after per-file errors, leave any existing `index_db` untouched and return `resolve_batch_exit(codes)`.
3. **Section chunking (`H1`–`H3`)**:
   - Split `body` outside fenced code blocks: preamble prose before the first `H1`–`H3` heading emits `(heading=doc_title, heading_level=1, body=preamble)`.
   - Each `H1`–`H3` heading (`^(#{1,3})\s+(.+?)\s*$`) starts a candidate section; `H4`–`H6` subheadings remain inside their enclosing `H1`–`H3` body.
   - Omit empty parent-heading stubs when immediately followed by a child `H1`–`H3`, emitting a single fallback `(heading=doc_title, heading_level=1, body=doc.body.strip())` chunk only if a document would otherwise emit `0` sections. Every valid document yields `>= 1` section with non-empty `body`.
   - Assign deterministic `section_id = f"{source}:{slug}:{ordinal:04d}"` (`0000`, `0001`, ...).
4. **Atomic `index.duckdb` handoff, then atomic `--parquet` handoff**:
   - Build the index in `<index_db.parent>/.<index_db.name>.<pid>.<rand>.tmp.duckdb`, run `CHECKPOINT;`, close the connection so DuckDB flushes and removes `<temp_db>.wal`, and atomically `os.replace(temp_db, index_db)` **first** (cleaning up `<temp_db>` and `<temp_db>.wal` on `BaseException`).
   - Next, if `--parquet <parquet_path>` was requested, open `index_db` (`read_only=True`), escape single quotes on the temp output path (`escaped_temp_parquet = str(temp_parquet_path).replace("'", "''")`), export `sections` to `<parquet_path.parent>/.<parquet_path.name>.<pid>.<rand>.tmp` via `COPY (...) TO '<escaped_temp_parquet>' (FORMAT PARQUET, COMPRESSION ZSTD)`, close the connection, and atomically `os.replace(temp_parquet, parquet_path)`. If the `--parquet` step fails, unlink `temp_parquet` on `BaseException`, **keep the newly replaced `index.duckdb`**, and exit `EXIT_UNAVAILABLE = 69` (no `index.duckdb` backup/restore).

Exact DuckDB `sections` DDL:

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

Offline FTS index build (`stemmer = 'none'`, `stopwords = 'none'`, `ignore = '[^a-z0-9_]+'`, `lower = 1`):

```sql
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
```

Conjunctive BM25 search query (`read_only=True` connection with `.duckdb_extensions` + `LOAD fts;`, mandating `conjunctive := 1` and wrapping `match_bm25` in a subquery because DuckDB `2.0.1` rejects `WHERE score IS NOT NULL` on a same-level `SELECT` alias with `BinderException: expression has side effects`):

```sql
SELECT sq.section_id, sq.source, sq.slug, sq.url, sq.doc_title, sq.heading, sq.heading_level, sq.body, sq.local_path, sq.score
FROM (
    SELECT *, fts_main_sections.match_bm25(section_id, ?, conjunctive := 1) AS score
    FROM sections
) sq
WHERE sq.score IS NOT NULL AND (? IS NULL OR sq.source = ?)
ORDER BY sq.score DESC, sq.section_id ASC
LIMIT ?
```

Parquet export query (`--parquet <parquet_path>`, interpolating `str(temp_parquet_path).replace("'", "''")`):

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

## 7. CLI Surface & Canonical Exit Codes (`cli.py`)

### 7.1 Subcommands & Options

- `doc-corpus` (no arguments) and `doc-corpus --help`: print usage to `stdout` and exit `0`.
- `doc-corpus --version`: print `doc-corpus <version>` to `stdout` and exit `0`.
- No `.env` file or environment variable is read by any subcommand.

| Command | Arguments & Options | Behavior |
| :--- | :--- | :--- |
| `validate` | `[--config PATH] [--json]` | Parse and validate `sources.toml` (`default: sources.toml`) without touching output directories or network. |
| `sync` | `[--config PATH] [--source NAME ...] [--dry-run] [--prune] [--no-index] [--json]` | Run startup `.tmp` sweep, async discovery, conditional fetch, two-track extraction, in-place atomic `.md` writes, post-I/O SQLite commit, optional post-commit `--prune` sweep, and (unless `--no-index` or `--dry-run`) offline DuckDB index rebuild. Explicit `--source NAME` runs named source(s) even when `enabled = false`. `--dry-run` performs live discovery + `?mode=ro` state comparison (treating missing `state.db` as empty state where all discovered URLs are planned as new/unfetched, exiting `0` if discovery succeeds) with zero disk/DB writes. Combining `--dry-run` and `--prune` is rejected immediately with `EXIT_EX_USAGE = 64`. |
| `index` | `[--config PATH] [--parquet PATH] [--json]` | Pure offline rebuild of `index.duckdb` from non-hidden `<corpus_dir>/<source>/<slug>.md` files, followed by optional atomic native Parquet export of `sections`. |
| `search` | `<query> [--config PATH] [--source NAME] [--limit N] [--json]` | Read-only (`read_only=True`) conjunctive DuckDB BM25 query over `sections` (`default --limit: 10`, bounded `1..100`), ordered by `score DESC, section_id ASC`. |
| `status` | `[--config PATH] [--json]` | Read-only inventory combining `?mode=ro` SQLite `state.db` (if present), non-hidden `<corpus_dir>` `.md` file counts, and `read_only=True` DuckDB `sections` counts (if present). |

**`--json` output contract**: When `--json` is passed on any subcommand, `stdout` emits a single UTF-8 JSON document for all execution outcomes (`0`, `1`, `3`, `69`, and post-parse `64` errors). The exact per-command objects are frozen in §7.3. Parser-level flag syntax errors before option binding emit usage on `stderr` and exit `64`.

### 7.2 Failure Modes, Pre-Checks, & `BoundaryError` Exit-Code Matrix

**Explicit `EXIT_EMPTY_BATCH = 3` pre-checks**: Because `resolve_batch_exit([])` returns `EXIT_SUCCESS` (`0`), batch entry points enforce explicit empty-batch guards before or into `resolve_batch_exit`:

1. Default `doc-corpus sync` (without `--source`) when `0` sources have `enabled = true` -> return `EXIT_EMPTY_BATCH` (`3`).
2. Per-source discovery returning `0` candidate URLs -> append `EXIT_EMPTY_BATCH` (`3`) to the batch exit codes passed to `resolve_batch_exit`.
3. `doc-corpus index` when `<corpus_dir>` contains `0` non-hidden `.md` files -> return `EXIT_EMPTY_BATCH` (`3`).

**`BoundaryError` call-site mapping**:

- **CLI / filesystem path pre-flight (`64`)**: invalid CLI arguments or invalid writable output path topology (`parent` not a directory or file target is a directory).
- **Config / discovery / redirect / frontmatter URL validation (`1`)**: `BoundaryError` raised by `normalize_host` or `validate_https_url` while validating `sources.toml`, discovered URLs, HTTP redirect `Location` targets, or disk `.md` frontmatter URLs.
- **Runtime transport / storage / filesystem I/O (`69`)**: runtime `OSError` during `atomic_write_text`, SQLite errors, DuckDB/extension-load/Parquet errors, or upstream HTTP/transport failures.

Batch commands (`sync`, `index`) resolve collected item/source codes strictly through `resolve_batch_exit` (`64 > 1 > 69 > 3 > 0`):

| Exit Code | Constant | Precedence | Mapped Failure Modes |
| :--- | :--- | :--- | :--- |
| `64` | `EXIT_EX_USAGE` | 1 (highest) | Unknown subcommand/flag; `sync --dry-run --prune`; whitespace-only `<query>`; `--limit` outside `1..100`; unknown `--source`; missing `--config` file; writable path parent not a directory or file target is a directory; missing `corpus_dir` on `index`; missing `index.duckdb` on `search`. |
| `1` | `EXIT_SCHEMA_ERROR` | 2 | Invalid TOML or `CorpusConfig` Pydantic/`BoundaryError` validation failure; redirect `Location` failing `validate_https_url`; binary magic bytes or invalid UTF-8 response; malformed sitemap XML, `<!DOCTYPE`/`<!ENTITY`, nested `<sitemapindex>`, or `> 32` child sitemaps; invalid slug characters, `%2F`/`%2E%2E` traversal segments, empty mid-path segments (`//`), slug `> 200` bytes, or slug collision; discovery cardinality violation (`0 < count < min_pages` or `count > max_pages`); missing `content_selector` or `ExtractedDocument` validation failure; non-conformant frontmatter syntax, unknown/missing frontmatter keys, frontmatter URL `BoundaryError`, or `content_hash` mismatch during `index`. |
| `69` | `EXIT_UNAVAILABLE` | 3 | Upstream HTTP `4xx`/`5xx`, `3xx` without `Location`, unexpected `304` on discovery or unconditional `GET`, transport timeout/connection error after bounded retries, non-numeric or `> 10s` `Retry-After`, redirect loop (`> 3` hops), or response exceeding `max_response_bytes` (`Content-Length` or streamed); local `OSError`, `sqlite3.Error` (including unsupported `user_version` or lock/commit failure), or `duckdb.Error` (including missing `.duckdb_extensions`, `LOAD fts` failure, or `--parquet` write/replace failure). |
| `3` | `EXIT_EMPTY_BATCH` | 4 | Zero enabled sources in default `sync`; discovery returning `0` candidate URLs for a source; `index` invoked on an empty `corpus_dir` (`0` non-hidden `.md` files). |
| `0` | `EXIT_SUCCESS` | 5 (lowest) | All targeted operations succeeded (including `304 Not Modified` conditional page syncs, `sync --dry-run` and `status` when `state.db` does not exist yet, and `search` returning `0` matching hits on a valid index). |

**Degraded vs. total failure resolution via `resolve_batch_exit`**:

- **Partial page extraction error** (197 pages `0`, 1 page `1`): `resolve_batch_exit([0, 1]) == 1`, while the 197 healthy `.md` files and SQLite rows commit cleanly and the failed page's prior `.md` (if any) stays intact.
- **Partial upstream outage** (4 sources `0`, 1 source `503` -> `69`): `resolve_batch_exit([0, 69]) == 69`.
- **Mixed upstream outage + schema error** (`[0, 69, 1]`): `resolve_batch_exit([0, 69, 1]) == 1`.

### 7.3 Frozen Report Models & JSON Outputs

All report models are strict frozen Pydantic models in `models.py` (`extra="forbid"`, `frozen=True`, `strict=True`). Fields are exactly:

`SourceSyncResult`:

| Field | Type |
| :--- | :--- |
| `source` | `str` |
| `discovered` | `int` |
| `written` | `int` |
| `not_modified` | `int` |
| `unchanged` | `int` |
| `stale` | `int` |
| `pruned` | `int` |
| `errors` | `int` |
| `exit_code` | `int` |

`SyncReport`:

| Field | Type |
| :--- | :--- |
| `ok` | `bool` |
| `exit_code` | `int` |
| `dry_run` | `bool` |
| `indexed` | `bool` |
| `index_exit_code` | `int \| None` |
| `sources` | `tuple[SourceSyncResult, ...]` |

`StatusReport`:

| Field | Type |
| :--- | :--- |
| `ok` | `bool` |
| `exit_code` | `int` |
| `state_db_exists` | `bool` |
| `corpus_dir_exists` | `bool` |
| `index_db_exists` | `bool` |
| `total_sources` | `int` |
| `active_urls` | `int` |
| `stale_urls` | `int` |
| `error_urls` | `int` |
| `corpus_files` | `int` |
| `indexed_sections` | `int` |
| `last_sync_at` | `str \| None` |

`SearchHit` fields are exactly the selected §6.4 search columns plus score: `section_id`, `source`, `slug`, `url`, `doc_title`, `heading`, `heading_level`, `body`, `local_path`, `score`.

Exact `--json` top-level objects:

| Command | Fields |
| :--- | :--- |
| `validate` | `ok`, `exit_code`, `config_path`, `sources_total`, `sources_enabled` |
| `sync` | the `SyncReport` fields above |
| `index` | `ok`, `exit_code`, `documents_indexed`, `sections_indexed`, `errors`, `index_path`, `parquet_path` |
| `search` | `ok`, `exit_code`, `query`, `source`, `hits` |
| `status` | the `StatusReport` fields above |
| post-parse errors | `ok: false`, `exit_code`, `error` |

`config_path`, `index_path`, and `parquet_path` are resolved absolute path strings; `parquet_path` is `null` when not requested. `source` in the search object is `null` when no source filter is supplied. `hits` is a tuple of `SearchHit` objects. `last_sync_at` is `null` when no `sync_runs` row exists.

Edge-case rules:

- `sync_runs.exit_code` records the pre-index crawl exit code. When the post-sync index step runs, the CLI process exit is `resolve_batch_exit([sync_exit_code, index_exit_code])`, while the persisted `sync_runs.exit_code` remains the crawl code.
- The configured `sources` row is upserted even when discovery fails; that source's `urls` rows are not touched.
- `status` treats a missing `corpus_dir` as `corpus_dir_exists: false`, `corpus_files: 0`, and exit `0`.

## 8. Offline Verification & Test Plan

All automated tests under `tests/` run 100% offline (`httpx.MockTransport` for HTTP ingress; zero real sockets). Fault-injection tests follow §6.3: assert no partial/`.tmp` files, atomic DB rollback, and preserved last-known-good `.md` files; they do not require rolling back valid `.md` files already atomically written before commit.

### 8.1 Minimal Representative Fixtures (`tests/fixtures/`)

Hand-authored minimal representative fixtures covering all features below (no live capture, no external sanitizer):

1. `astral_llms.txt` + `astral_page.md` — Astral `llms.txt` index (including balanced-parenthesis link destinations and inline code/bold link labels) and raw `.md` page containing link-wrapped headings (`## [Setting](#setting)`), fenced code blocks containing `## [Not unwrapped](#inside-fence)`, and literal `<RULE_CODE>` placeholders.
2. `ruff_rules_index.html` + `ruff_rule_page.html` — Material for MkDocs rule listing and rule page exercising `a.toclink` unwrapping, `a.headerlink` stripping, inline code, and Pygments fenced code blocks.
3. `helix_toc.html` + `helix_chapter.html` — mdBook `ol.chapter a` seed TOC and chapter page exercising `a.header` unwrapping, GFM keymap tables, nested lists, and `language-toml` code blocks.
4. `opencode_sitemap.xml` + `opencode_article.html` — XML `<urlset>` containing English `/docs/...` URLs plus localized `/docs/<locale>/...` URLs, and article HTML exercising `button[data-slot="heading-link"]` unwrapping, `footer[data-slot="article-footer"]` / `div[data-slot="code-head"]` / `button[data-slot="code-copy"]` / `span[data-slot="heading-copied"]` stripping, `<hr>` (`\n\n---\n\n`) inside body, and fenced code blocks with embedded triple backticks.

### 8.2 Required Test Suites

- **Config & Manifest Validation (`test_config.py`)**:
  - Assert the literal `§3.3` `sources.toml` manifest parses via `tomllib` and passes `doc-corpus validate` (`EXIT_SUCCESS = 0`), verifying `Field(strict=False)` tuple coercion under `strict=True`.
  - `@pytest.mark.parametrize` over `extra="forbid"` violations, non-string list elements, private/loopback/single-label hosts, `max_response_bytes` (`1023`, `1024`, `10_485_760`, `10_485_761`), and invalid selector/format combinations.
- **HTTP Ingress & Conditional Cache (`test_http.py`)**: redirect validation up to 3 hops, rejection of 4th hop (`69`), `3xx` without `Location` (`69`), unexpected `304` on discovery (`69`), `https -> http` downgrade redirect (`1`), non-numeric `Content-Length` falling through to streamed byte-cap enforcement (`69` when exceeded, `0` when within cap), XML without `; charset=utf-8`, invalid UTF-8 rejection (`1`), weak `ETag` (`W/"..."`) preservation across headerless `304`, unconditional self-heal `GET` when local `.md` is missing, and `429`/`503` `Retry-After` (`<= 10s` retried, `> 10s` aborted).
- **Discovery, Two-Track Extraction, & Strict Frontmatter (`test_discovery.py`, `test_extract.py`)**:
  - `llms_txt` balanced parentheses in link URLs and stripping of `**`, `*`, `` ` `` from `discovered_title`; `sitemap` `<urlset>`, `<sitemapindex>`, `> 32` children rejection (`1`), and `<!ENTITY` rejection (`1`); `seed_links` same-host scoping.
  - Slug derivation, invalid slug character rejection (`1`), empty mid-path `//` and `%2F`/`%2E%2E` decoded traversal segment source-level rejection (`1`), and slug collision failure (`1`); `0`-URL `EXIT_EMPTY_BATCH` (`3`) and `min_pages`/`max_pages` fail-closed bounds (`1`).
  - Track A fence-aware heading unwrapping + `<RULE_CODE>` preservation; Track B DOM pruning, tables, lists, nested backtick code fences, `<hr>` (`\n\n---\n\n`) round-trip through anchored frontmatter splitting without corrupting `sha256(body) == content_hash`, and rejection (`1`) of unknown frontmatter keys or unquoted YAML scalars.
- **SQLite `?mode=ro`, Startup Sweep, & Crash-Safe Write/Prune Ordering (`test_state.py`, `test_sync.py`)**:
  - Assert every declared `sources`, `urls`, and `sync_runs` column, type, nullability, `CHECK` constraint (without `length(sources_requested) >= 2`), and `PRAGMA user_version = 1`.
  - Verify `status` and `sync --dry-run` treat a missing `state.db` as empty state (`0`), and when `state.db` exists connect strictly via `file:<path>?mode=ro` without `PRAGMA journal_mode=WAL` or `immutable=1`.
  - Verify startup `*.tmp` sweep cleans leftover temp files before `sync`; force `atomic_write_text` (`os.replace`) and `sqlite3.Connection.commit` failures (`OSError` / `OperationalError` / `KeyboardInterrupt`) asserting zero partial files, zero `.tmp` files, and zero leaked handles; verify post-commit `--prune` unlinks pruned `stale` files plus true disk orphans not referenced by any `active` or `error` SQLite row while keeping `status = 'error'` last-known-good files and `local_path` intact and never touching unsynced sources.
- **Offline DuckDB FTS, Conjunctive Search, & Parquet Handoff (`test_index.py`)**:
  - Verify offline FTS loading from `site-packages/.duckdb_extensions` with `autoinstall_known_extensions = false` and `LOAD fts;`, skipping hidden dotfiles/directories (`.tmp`, `.DS_Store`, `.hidden/`) and returning `3` on an empty `corpus_dir`.
  - Assert all 10 `sections` columns and `CHECK` constraints, plus conjunctive (`conjunctive := 1`, `stemmer = 'none'`) search hits and non-false-positive filtering on exact technical queries `F401`, `--no-index`, `trust_env`, and `pyproject.toml`, plus `0`-hit exit `0`.
  - Verify `index.duckdb` is atomically replaced before `--parquet` runs, and fault injection on `--parquet` cleans up `temp_parquet`, preserves the newly built `index.duckdb`, and returns `EXIT_UNAVAILABLE = 69`; verify Parquet round-trip column order, types, and values.
- **End-to-End CLI & Exit-Code Precedence (`test_cli.py`)**: end-to-end invocations of no-arg (`0`), `--help` (`0`), `validate`, `sync` (including `sync --dry-run --prune` -> `64` and `0` enabled sources -> `3`), `index`, `search`, and `status` in both text and `--json` modes across `{0, 1, 3, 64, 69}`.

## 9. Post-Approval Deliverable & Container Updates

### 9.1 Repository & Build Deliverables

Once this specification is approved (during implementation phase):

1. Pin `duckdb==2.0.1` and `duckdb-core-ext-fts==2.0.1` exactly; declare `httpx`, `selectolax`, and `pydantic` with `>=` lower bounds (plus `pytest-asyncio` in `dev`), lock with `uv lock`, sync with `uv sync --frozen`, and ignore `*.duckdb*` in `.gitignore`.
2. Ship root `sources.toml` with the 6 v1 sources (`5` enabled, `ruff_rules` opt-in).
3. Implement `src/doc_corpus/` modules and `tests/` suites via TDD.
4. Add `preview` (`doc-corpus sync --dry-run`) and `run` (`mkdir -p out` + `doc-corpus sync`) recipes to `justfile`, and include `docs/specs/doc-corpus-v1.md` in `just lint-md`.
5. Replace placeholder `README.md` (~60–120 lines matching `--help` and exit codes) and `data_dictionary.md` (exact JSON-quoted frontmatter, SQLite `state.db`, and DuckDB/Parquet `sections` schemas).
6. Pass `just check` and `just lint-md`.

### 9.2 Container & Read-Only Runtime Notes

1. Update `Dockerfile` to copy the default manifest (`COPY sources.toml ./`) into `/app/` alongside package metadata so `docker run ... doc-corpus validate` and `sync` work out-of-the-box against `/app/sources.toml` and `/app/out`.
2. `uv sync --frozen --no-dev` inside the image installs `duckdb-core-ext-fts` directly under `/app/.venv/lib/python3.13/site-packages/.duckdb_extensions`, enabling completely offline `LOAD fts;` under `USER appuser` with `--read-only` rootfs.
3. Document in `README.md` that running the container with `--read-only` requires mounting a writable volume at `/app/out` not only for `sync` and `index`, but also when `status` or `sync --dry-run` inspects an existing WAL-mode `/app/out/state.db` via `file:/app/out/state.db?mode=ro` (SQLite WAL read-only connections still map/create `-shm` in the database directory, and `immutable=1` remains forbidden).
