"""Strict TOML manifest loading and path resolution."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from doc_corpus.boundary import normalize_host, validate_https_url

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid", strict=True)
_SOURCE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,62}$")


class SettingsConfig(BaseModel):
    """Validated `[settings]` table."""

    model_config = _STRICT_CONFIG

    user_agent: str
    allowed_hosts: Annotated[tuple[StrictStr, ...], Field(strict=False)]
    timeout_seconds: StrictFloat | StrictInt = 15.0
    max_concurrency_per_host: int = Field(default=4, ge=1, le=16)
    min_interval_seconds: StrictFloat | StrictInt = 0.25
    max_response_bytes: int = Field(default=5_242_880, ge=1_024, le=10_485_760)
    corpus_dir: str = "out/corpus"
    state_db: str = "out/state.db"
    index_db: str = "out/index.duckdb"

    @field_validator("user_agent")
    @classmethod
    def _validate_user_agent(cls, value: str) -> str:
        if "\r" in value or "\n" in value:
            raise ValueError("user_agent must not contain CR or LF characters")
        stripped = value.strip()
        if not 1 <= len(stripped) <= 256:
            raise ValueError("user_agent must contain 1..256 stripped characters")
        return stripped

    @field_validator("allowed_hosts")
    @classmethod
    def _validate_allowed_hosts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("allowed_hosts must not be empty")
        return tuple(
            normalize_host(item, context="allowed_hosts", reject_private=True) for item in value
        )

    @field_validator("timeout_seconds")
    @classmethod
    def _validate_timeout_seconds(cls, value: float | int) -> float:
        timeout = float(value)
        if not 1.0 <= timeout <= 120.0:
            raise ValueError("timeout_seconds must be between 1.0 and 120.0")
        return timeout

    @field_validator("min_interval_seconds")
    @classmethod
    def _validate_min_interval_seconds(cls, value: float | int) -> float:
        interval = float(value)
        if not 0.0 <= interval <= 60.0:
            raise ValueError("min_interval_seconds must be between 0.0 and 60.0")
        return interval

    @field_validator("corpus_dir", "state_db", "index_db")
    @classmethod
    def _validate_path_string(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("path values must be non-empty strings")
        return value


class SourceConfig(BaseModel):
    """Validated `[[sources]]` entry."""

    model_config = _STRICT_CONFIG

    name: str
    enabled: bool = True
    discovery: Literal["llms_txt", "sitemap", "seed_links"]
    entry_url: str
    include_prefixes: Annotated[tuple[StrictStr, ...], Field(strict=False)]
    exclude_prefixes: Annotated[tuple[StrictStr, ...], Field(strict=False)] = ()
    exclude_regex: str | None = None
    link_selector: str | None = None
    format: Literal["markdown", "html"]
    min_pages: int = Field(ge=1)
    max_pages: int = Field(ge=1, le=5_000)
    content_selector: str | None = None
    unwrap_selectors: Annotated[tuple[StrictStr, ...], Field(strict=False)] = ()
    strip_selectors: Annotated[tuple[StrictStr, ...], Field(strict=False)] = ()

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if _SOURCE_NAME_RE.fullmatch(value) is None:
            raise ValueError("source name must match ^[a-z0-9][a-z0-9_]{0,62}$")
        return value

    @field_validator("entry_url")
    @classmethod
    def _validate_entry_url(cls, value: str) -> str:
        validate_https_url(value, context="entry_url")
        return value

    @field_validator("include_prefixes")
    @classmethod
    def _validate_include_prefixes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("include_prefixes must not be empty")
        for prefix in value:
            validate_https_url(prefix, context="include_prefix")
        return value

    @field_validator("exclude_prefixes")
    @classmethod
    def _validate_exclude_prefixes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for prefix in value:
            validate_https_url(prefix, context="exclude_prefix")
        return value

    @field_validator("exclude_regex")
    @classmethod
    def _validate_exclude_regex(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"exclude_regex is not a valid Python regex: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _validate_cross_field_contract(self) -> Self:
        if self.min_pages > self.max_pages:
            raise ValueError("min_pages must be less than or equal to max_pages")
        if self.discovery == "seed_links":
            if self.link_selector is None or not self.link_selector.strip():
                raise ValueError("link_selector is required for seed_links discovery")
        elif self.link_selector is not None:
            raise ValueError("link_selector is only allowed for seed_links discovery")
        if self.format == "html":
            if self.content_selector is None or not self.content_selector.strip():
                raise ValueError("content_selector is required for html format")
        else:
            if self.content_selector is not None:
                raise ValueError("content_selector is only allowed for html format")
            if self.unwrap_selectors:
                raise ValueError("unwrap_selectors is only allowed for html format")
            if self.strip_selectors:
                raise ValueError("strip_selectors is only allowed for html format")
        return self


class CorpusConfig(BaseModel):
    """Validated root manifest."""

    model_config = _STRICT_CONFIG

    settings: SettingsConfig
    sources: Annotated[tuple[SourceConfig, ...], Field(strict=False)]

    @model_validator(mode="after")
    def _validate_sources(self) -> Self:
        if not self.sources:
            raise ValueError("sources must not be empty")
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError("source names must be unique")
        for source in self.sources:
            validate_https_url(
                source.entry_url,
                context=f"source {source.name} entry_url",
                allowed_hosts=self.settings.allowed_hosts,
            )
            for prefix in source.include_prefixes:
                validate_https_url(
                    prefix,
                    context=f"source {source.name} include_prefix",
                    allowed_hosts=self.settings.allowed_hosts,
                )
            for prefix in source.exclude_prefixes:
                validate_https_url(
                    prefix,
                    context=f"source {source.name} exclude_prefix",
                    allowed_hosts=self.settings.allowed_hosts,
                )
        return self


@dataclass(frozen=True)
class OutputPaths:
    """Resolved output paths for one manifest."""

    corpus_dir: Path
    state_db: Path
    index_db: Path


def load_config(config_path: Path) -> CorpusConfig:
    """Read and validate a UTF-8 TOML manifest."""
    text = Path(config_path).read_text(encoding="utf-8")
    payload = tomllib.loads(text)
    return CorpusConfig.model_validate(payload)


def resolve_cli_path(value: str, *, cwd: Path) -> Path:
    """Resolve a CLI path flag relative to the process working directory."""
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    return (cwd / candidate).resolve()


def resolve_output_paths(config: CorpusConfig, config_path: Path) -> OutputPaths:
    """Resolve manifest output paths relative to the config file parent."""
    base = Path(config_path).resolve().parent

    def resolve(value: str) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        return (base / candidate).resolve()

    return OutputPaths(
        corpus_dir=resolve(config.settings.corpus_dir),
        state_db=resolve(config.settings.state_db),
        index_db=resolve(config.settings.index_db),
    )


__all__ = [
    "CorpusConfig",
    "OutputPaths",
    "SettingsConfig",
    "SourceConfig",
    "load_config",
    "resolve_cli_path",
    "resolve_output_paths",
]
