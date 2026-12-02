# Standalone Python Package

A reproducible Python CLI package for client deliverables. It uses only public PyPI dependencies, pins the environment with `uv.lock`, and ships a non-root container image.

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [just](https://github.com/casey/just)
- [gitleaks](https://github.com/gitleaks/gitleaks)
- Docker (optional)

## Quick start

```bash
uv sync --frozen
just check
```

`just check` verifies the lockfile, Ruff formatting and linting, basedpyright, secrets, and pytest. `just lint-md` is an optional host-only Markdown check.

## CLI

```bash
uv run doc-corpus --help
uv run doc-corpus --version
uv run doc-corpus
```

`--help` and `--version` exit `0`. A no-argument invocation also exits `0`; invalid arguments exit `64`.

## Exit codes

| Exit Code | Symbol | Meaning |
| :--- | :--- | :--- |
| `0` | `SUCCESS` | Command completed successfully. |
| `1` | `SCHEMA_ERROR` | Record failed strict schema validation. |
| `3` | `EMPTY_BATCH` | Zero records extracted. |
| `64` | `EX_USAGE` | Invalid CLI arguments or missing target inputs. |
| `69` | `EX_UNAVAILABLE` | Required runtime dependency unavailable. |

## Development

1. Add the approved feature spec under `docs/specs/`.
2. Add sanitized fixtures and tests under `tests/`.
3. Run `just check` before handoff.

Output schemas are documented in [`data_dictionary.md`](data_dictionary.md). Replace the placeholder entries there when the package starts emitting datasets.

## Container

```bash
docker build -t doc-corpus:latest .
docker run --rm --read-only doc-corpus:latest --help
```

The image runs as a non-root user. Mount a writable volume at `/app/out` when the CLI writes output files.

## License

MIT — see [LICENSE](LICENSE).
