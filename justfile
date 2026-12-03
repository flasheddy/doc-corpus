set shell := ["bash", "-uc"]

# Default recipe: runs the canonical verification gate.
[group("gate")]
default: check

# Run full canonical verification
[group("gate")]
check: lock lint typecheck secrets test

# Run offline test suite
[group("test")]
test *args:
    uv run --frozen --no-sync pytest {{ args }}

# Verify that uv.lock matches pyproject.toml without touching the environment
[group("toolchain")]
lock:
    uv lock --check

# Sync the exact locked environment (cold start)
[group("toolchain")]
sync:
    uv sync --frozen

# Auto-format source code
[group("toolchain")]
fmt:
    uv run --frozen --no-sync ruff format .

# Fast linter check
[group("verify")]
lint:
    just --fmt --check
    uv run --frozen --no-sync ruff check .
    uv run --frozen --no-sync ruff format --check .

# Strict typechecking
[group("verify")]
typecheck:
    uv run --frozen --no-sync basedpyright

# Secret scan using gitleaks
[group("verify")]
secrets:
    gitleaks dir . --no-banner --redact --log-level warn

# Host-only markdown lint; intentionally excluded from `check` for CI parity
[group("verify")]
lint-md:
    rumdl check README.md data_dictionary.md docs/specs/doc-corpus-v1.md
    rumdl fmt --check README.md data_dictionary.md docs/specs/doc-corpus-v1.md

# Preview discovery without writing outputs
[group("corpus")]
preview:
    uv run --frozen --no-sync doc-corpus sync --dry-run

# Sync the default manifest into out/
[group("corpus")]
run:
    mkdir -p out
    uv run --frozen --no-sync doc-corpus sync
