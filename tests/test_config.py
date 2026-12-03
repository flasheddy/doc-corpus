"""Unit tests for strict manifest parsing and path resolution."""

from __future__ import annotations

import copy
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from doc_corpus.config import (
    CorpusConfig,
    load_config,
    resolve_cli_path,
    resolve_output_paths,
)

EXPECTED_MANIFEST: dict[str, Any] = {
    "settings": {
        "user_agent": "doc-corpus/0.1.0",
        "allowed_hosts": [
            "docs.astral.sh",
            "docs.helix-editor.com",
            "opencode.ai",
        ],
        "timeout_seconds": 15.0,
        "max_concurrency_per_host": 4,
        "min_interval_seconds": 0.25,
        "max_response_bytes": 5_242_880,
        "corpus_dir": "out/corpus",
        "state_db": "out/state.db",
        "index_db": "out/index.duckdb",
    },
    "sources": [
        {
            "name": "uv",
            "enabled": True,
            "discovery": "llms_txt",
            "entry_url": "https://docs.astral.sh/uv/llms.txt",
            "include_prefixes": ["https://docs.astral.sh/uv/"],
            "format": "markdown",
            "min_pages": 25,
            "max_pages": 200,
        },
        {
            "name": "ruff",
            "enabled": True,
            "discovery": "llms_txt",
            "entry_url": "https://docs.astral.sh/ruff/llms.txt",
            "include_prefixes": ["https://docs.astral.sh/ruff/"],
            "exclude_prefixes": ["https://docs.astral.sh/ruff/rules/"],
            "format": "markdown",
            "min_pages": 10,
            "max_pages": 200,
        },
        {
            "name": "ty",
            "enabled": True,
            "discovery": "llms_txt",
            "entry_url": "https://docs.astral.sh/ty/llms.txt",
            "include_prefixes": ["https://docs.astral.sh/ty/"],
            "format": "markdown",
            "min_pages": 5,
            "max_pages": 150,
        },
        {
            "name": "helix",
            "enabled": True,
            "discovery": "seed_links",
            "entry_url": "https://docs.helix-editor.com/toc.html",
            "include_prefixes": ["https://docs.helix-editor.com/"],
            "exclude_prefixes": ["https://docs.helix-editor.com/toc.html"],
            "link_selector": "ol.chapter a",
            "format": "html",
            "min_pages": 15,
            "max_pages": 150,
            "content_selector": "main",
            "unwrap_selectors": ["a.header"],
            "strip_selectors": ["nav"],
        },
        {
            "name": "opencode",
            "enabled": True,
            "discovery": "sitemap",
            "entry_url": "https://opencode.ai/docs/sitemap.xml",
            "include_prefixes": ["https://opencode.ai/docs/"],
            "exclude_prefixes": [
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
            ],
            "format": "html",
            "min_pages": 50,
            "max_pages": 250,
            "content_selector": "article",
            "unwrap_selectors": ['button[data-slot="heading-link"]'],
            "strip_selectors": [
                'footer[data-slot="article-footer"]',
                'div[data-slot="code-head"]',
                'button[data-slot="code-copy"]',
                'span[data-slot="heading-copied"]',
            ],
        },
        {
            "name": "ruff_rules",
            "enabled": False,
            "discovery": "seed_links",
            "entry_url": "https://docs.astral.sh/ruff/rules/",
            "include_prefixes": ["https://docs.astral.sh/ruff/rules/"],
            "exclude_regex": r"^https://docs\.astral\.sh/ruff/rules/?$",
            "link_selector": "article a[href]",
            "format": "html",
            "min_pages": 800,
            "max_pages": 1500,
            "content_selector": "article",
            "unwrap_selectors": ["a.toclink"],
            "strip_selectors": ["a.headerlink"],
        },
    ],
}


def _source(data: dict[str, Any], name: str) -> dict[str, Any]:
    for source in data["sources"]:
        if source["name"] == name:
            return source
    raise AssertionError(f"missing source {name}")


def _validate(data: dict[str, Any]) -> CorpusConfig:
    return CorpusConfig.model_validate(copy.deepcopy(data))


def test_root_manifest_matches_spec_literal(root_manifest_text: str) -> None:
    assert tomllib.loads(root_manifest_text) == EXPECTED_MANIFEST


def test_root_manifest_validates(manifest_data: dict[str, Any]) -> None:
    config = _validate(manifest_data)
    assert len(config.sources) == 6
    assert [source.name for source in config.sources] == [
        "uv",
        "ruff",
        "ty",
        "helix",
        "opencode",
        "ruff_rules",
    ]
    assert [source.enabled for source in config.sources] == [True, True, True, True, True, False]


def test_toml_lists_coerce_to_strict_tuples(manifest_data: dict[str, Any]) -> None:
    config = _validate(manifest_data)
    assert isinstance(config.settings.allowed_hosts, tuple)
    assert isinstance(config.sources, tuple)
    assert all(isinstance(source.include_prefixes, tuple) for source in config.sources)
    assert isinstance(config.settings.timeout_seconds, float)
    assert isinstance(config.settings.min_interval_seconds, float)


def test_non_string_tuple_elements_are_rejected(manifest_data: dict[str, Any]) -> None:
    manifest_data["settings"]["allowed_hosts"] = [1]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["include_prefixes"] = [1]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_unknown_keys_are_rejected(manifest_data: dict[str, Any]) -> None:
    manifest_data["unexpected"] = True
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["settings"]["unexpected"] = True
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["unexpected"] = True
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_sources_must_be_non_empty_unique_and_valid(manifest_data: dict[str, Any]) -> None:
    manifest_data["sources"] = []
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][1]["name"] = "uv"
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["name"] = "Bad-Name"
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


@pytest.mark.parametrize(
    "host",
    ["localhost", "127.0.0.1", "169.254.169.254", "::1", "intranet", "foo.local"],
)
def test_unsafe_allowed_hosts_are_rejected(manifest_data: dict[str, Any], host: str) -> None:
    manifest_data["settings"]["allowed_hosts"] = [host]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_empty_allowed_hosts_are_rejected(manifest_data: dict[str, Any]) -> None:
    manifest_data["settings"]["allowed_hosts"] = []
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", 0.9),
        ("timeout_seconds", 120.1),
        ("max_concurrency_per_host", 0),
        ("max_concurrency_per_host", 17),
        ("min_interval_seconds", -0.1),
        ("min_interval_seconds", 60.1),
        ("max_response_bytes", 1_023),
        ("max_response_bytes", 10_485_761),
        ("corpus_dir", ""),
        ("state_db", ""),
        ("index_db", ""),
    ],
)
def test_out_of_range_settings_are_rejected(
    manifest_data: dict[str, Any], field: str, value: object
) -> None:
    manifest_data["settings"][field] = value
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", 1),
        ("timeout_seconds", 120.0),
        ("max_concurrency_per_host", 1),
        ("max_concurrency_per_host", 16),
        ("min_interval_seconds", 0),
        ("min_interval_seconds", 60.0),
        ("max_response_bytes", 1_024),
        ("max_response_bytes", 10_485_760),
    ],
)
def test_boundary_settings_are_accepted(
    manifest_data: dict[str, Any], field: str, value: float | int
) -> None:
    manifest_data["settings"][field] = value
    config = CorpusConfig.model_validate(manifest_data)
    actual: float | int = {
        "timeout_seconds": config.settings.timeout_seconds,
        "max_concurrency_per_host": config.settings.max_concurrency_per_host,
        "min_interval_seconds": config.settings.min_interval_seconds,
        "max_response_bytes": config.settings.max_response_bytes,
    }[field]
    expected: float | int = (
        float(value) if field in {"timeout_seconds", "min_interval_seconds"} else value
    )
    assert actual == expected


@pytest.mark.parametrize("user_agent", ["", "   ", "a" * 257, "agent\r\ninjected", "agent\n"])
def test_invalid_user_agents_are_rejected(manifest_data: dict[str, Any], user_agent: str) -> None:
    manifest_data["settings"]["user_agent"] = user_agent
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_user_agent_and_hosts_are_normalized(manifest_data: dict[str, Any]) -> None:
    manifest_data["settings"]["user_agent"] = "  agent/1.0  "
    manifest_data["settings"]["allowed_hosts"] = [
        "DOCS.ASTRAL.SH",
        "opencode.ai",
        "docs.helix-editor.com",
    ]
    config = CorpusConfig.model_validate(manifest_data)
    assert config.settings.user_agent == "agent/1.0"
    assert config.settings.allowed_hosts == (
        "docs.astral.sh",
        "opencode.ai",
        "docs.helix-editor.com",
    )


def test_invalid_prefixes_are_rejected(manifest_data: dict[str, Any]) -> None:
    manifest_data["sources"][0]["include_prefixes"] = []
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["include_prefixes"] = ["https://example.com/docs/"]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["include_prefixes"] = ["http://docs.astral.sh/uv/"]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)

    manifest_data = copy.deepcopy(EXPECTED_MANIFEST)
    manifest_data["sources"][0]["exclude_prefixes"] = ["https://example.com/"]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_invalid_regex_is_rejected(manifest_data: dict[str, Any]) -> None:
    _source(manifest_data, "ruff_rules")["exclude_regex"] = "("
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


@pytest.mark.parametrize(
    ("source_name", "field", "value"),
    [
        ("uv", "link_selector", "a"),
        ("uv", "content_selector", "main"),
        ("uv", "unwrap_selectors", ["a"]),
        ("uv", "strip_selectors", ["a"]),
    ],
)
def test_format_and_selector_mismatches_are_rejected(
    manifest_data: dict[str, Any], *, source_name: str, field: str, value: object
) -> None:
    _source(manifest_data, source_name)[field] = value
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_seed_links_requires_link_selector(manifest_data: dict[str, Any]) -> None:
    del _source(manifest_data, "helix")["link_selector"]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_html_requires_content_selector(manifest_data: dict[str, Any]) -> None:
    del _source(manifest_data, "helix")["content_selector"]
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


@pytest.mark.parametrize(
    ("min_pages", "max_pages"),
    [(0, 200), (201, 200), (1, 5_001), (5_001, 5_001)],
)
def test_page_bounds_are_rejected(
    manifest_data: dict[str, Any], min_pages: int, max_pages: int
) -> None:
    _source(manifest_data, "uv")["min_pages"] = min_pages
    _source(manifest_data, "uv")["max_pages"] = max_pages
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_exact_page_bounds_are_accepted(manifest_data: dict[str, Any]) -> None:
    _source(manifest_data, "uv")["min_pages"] = 200
    _source(manifest_data, "uv")["max_pages"] = 200
    config = CorpusConfig.model_validate(manifest_data)
    assert config.sources[0].min_pages == 200
    assert config.sources[0].max_pages == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("discovery", "crawl"),
        ("format", "text"),
        ("entry_url", "http://docs.astral.sh/uv/llms.txt"),
        ("entry_url", "https://example.com/llms.txt"),
    ],
)
def test_invalid_source_literals_and_urls_are_rejected(
    manifest_data: dict[str, Any], field: str, value: str
) -> None:
    manifest_data["sources"][0][field] = value
    with pytest.raises(ValidationError):
        CorpusConfig.model_validate(manifest_data)


def test_max_length_source_name_is_accepted(manifest_data: dict[str, Any]) -> None:
    manifest_data["sources"][0]["name"] = "a" * 63
    config = CorpusConfig.model_validate(manifest_data)
    assert config.sources[0].name == "a" * 63


def test_path_resolution_uses_config_parent_and_cwd(
    tmp_path: Path, write_manifest: Callable[..., Path]
) -> None:
    absolute_index = tmp_path / "absolute" / "index.duckdb"
    manifest = f"""
[settings]
user_agent = "doc-corpus/0.1.0"
allowed_hosts = ["docs.astral.sh"]
corpus_dir = "corpus"
state_db = "state/state.db"
index_db = "{absolute_index.as_posix()}"

[[sources]]
name = "uv"
discovery = "llms_txt"
entry_url = "https://docs.astral.sh/uv/llms.txt"
include_prefixes = ["https://docs.astral.sh/uv/"]
format = "markdown"
min_pages = 1
max_pages = 2
"""
    manifest_path = write_manifest(manifest, "config/sources.toml")
    config = load_config(manifest_path)
    paths = resolve_output_paths(config, manifest_path)
    config_parent = (tmp_path / "config").resolve()

    assert paths.corpus_dir == config_parent / "corpus"
    assert paths.state_db == config_parent / "state" / "state.db"
    assert paths.index_db == absolute_index

    cwd = tmp_path / "work"
    assert resolve_cli_path("sources.toml", cwd=cwd) == (cwd / "sources.toml").resolve()
    assert resolve_cli_path(str(manifest_path), cwd=cwd) == manifest_path.resolve()
