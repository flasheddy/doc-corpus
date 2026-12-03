"""Strict frozen domain records shared by discovery, extraction, and indexing."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from doc_corpus.boundary import BoundaryError, validate_https_url

_STRICT_MODEL = ConfigDict(frozen=True, extra="forbid", strict=True)
_SOURCE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,62}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_source(value: str) -> str:
    if _SOURCE_NAME_RE.fullmatch(value) is None:
        raise ValueError("source must match ^[a-z0-9][a-z0-9_]{0,62}$")
    return value


def _validate_slug(value: str) -> str:
    if _SLUG_RE.fullmatch(value) is None:
        raise ValueError("slug must match ^[a-z0-9][a-z0-9._-]*$")
    if not 1 <= len(value.encode("utf-8")) <= 200:
        raise ValueError("slug must contain 1..200 UTF-8 bytes")
    return value


def _validate_url(value: str) -> str:
    try:
        validate_https_url(value, context="url")
    except BoundaryError as exc:
        raise ValueError(str(exc)) from exc
    return value


def _validate_title(value: str) -> str:
    if "\r" in value or "\n" in value:
        raise ValueError("title must be a single line")
    stripped = value.strip()
    if not 1 <= len(stripped) <= 500:
        raise ValueError("title must contain 1..500 stripped characters")
    return stripped


def _validate_body(value: str) -> str:
    if not value.endswith("\n"):
        raise ValueError("body must end with a single newline")
    if len(value.strip()) < 20:
        raise ValueError("body must contain at least 20 non-whitespace characters")
    return value


def _validate_hash(value: str) -> str:
    if _HASH_RE.fullmatch(value) is None:
        raise ValueError("content_hash must be 64 lowercase hexadecimal characters")
    return value


def _hash_matches(value: str, body: str) -> str:
    if hashlib.sha256(body.encode("utf-8")).hexdigest() != value:
        raise ValueError("content_hash does not match sha256(body)")
    return value


def _validate_fetched_at(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError("fetched_at must be a non-empty UTC ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("fetched_at must be a valid UTC ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("fetched_at must use UTC")
    return value


def _validate_discovered_title(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", value.replace("**", "").replace("*", "").replace("`", ""))
    cleaned = cleaned.strip()
    if not cleaned:
        return None
    if len(cleaned) > 500:
        raise ValueError("discovered_title must contain at most 500 characters")
    return cleaned


def _validate_heading(value: str) -> str:
    if "\r" in value or "\n" in value:
        raise ValueError("heading must be a single line")
    stripped = value.strip()
    if not 1 <= len(stripped) <= 500:
        raise ValueError("heading must contain 1..500 stripped characters")
    return stripped


def _validate_section_body(value: str) -> str:
    if not value.strip():
        raise ValueError("section body must not be empty")
    return value


def _validate_local_path(value: str) -> str:
    if not value or not value.endswith(".md"):
        raise ValueError("local_path must be a non-empty .md path")
    return value


def _validate_section_id(section_id: str, *, source: str, slug: str) -> str:
    prefix = f"{source}:{slug}:"
    if not section_id.startswith(prefix):
        raise ValueError("section_id must start with source:slug:")
    ordinal = section_id.removeprefix(prefix)
    if len(ordinal) < 4 or not ordinal.isdigit():
        raise ValueError("section_id must end with a four-or-more digit ordinal")
    return section_id


class DiscoveredPage(BaseModel):
    """One canonical page discovered for a source."""

    model_config = _STRICT_MODEL

    url: str
    slug: str
    discovered_title: str | None = None

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_url(value)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        return _validate_slug(value)

    @field_validator("discovered_title")
    @classmethod
    def _check_discovered_title(cls, value: str | None) -> str | None:
        return _validate_discovered_title(value)


class ExtractedDocument(BaseModel):
    """A normalized, validated document produced by either extraction track."""

    model_config = _STRICT_MODEL

    source: str
    slug: str
    url: str
    title: str
    body: str
    content_hash: str

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_source(value)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        return _validate_slug(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_url(value)

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str) -> str:
        return _validate_title(value)

    @field_validator("body")
    @classmethod
    def _check_body(cls, value: str) -> str:
        return _validate_body(value)

    @field_validator("content_hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        return _validate_hash(value)

    @model_validator(mode="after")
    def _check_hash_matches_body(self) -> Self:
        _hash_matches(self.content_hash, self.body)
        return self


class CorpusDocument(BaseModel):
    """A parsed on-disk Markdown document with its strict frontmatter metadata."""

    model_config = _STRICT_MODEL

    source: str
    slug: str
    url: str
    title: str
    fetched_at: str
    body: str
    content_hash: str

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_source(value)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        return _validate_slug(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_url(value)

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str) -> str:
        return _validate_title(value)

    @field_validator("fetched_at")
    @classmethod
    def _check_fetched_at(cls, value: str) -> str:
        return _validate_fetched_at(value)

    @field_validator("body")
    @classmethod
    def _check_body(cls, value: str) -> str:
        return _validate_body(value)

    @field_validator("content_hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        return _validate_hash(value)

    @model_validator(mode="after")
    def _check_hash_matches_body(self) -> Self:
        _hash_matches(self.content_hash, self.body)
        return self


class SearchHit(BaseModel):
    """One conjunctive BM25 search result returned from the DuckDB index."""

    model_config = _STRICT_MODEL

    section_id: str
    source: str
    slug: str
    url: str
    doc_title: str
    heading: str
    heading_level: int = Field(ge=1, le=3)
    body: str
    local_path: str
    score: float

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_source(value)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        return _validate_slug(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_url(value)

    @field_validator("doc_title")
    @classmethod
    def _check_doc_title(cls, value: str) -> str:
        return _validate_title(value)

    @field_validator("heading")
    @classmethod
    def _check_heading(cls, value: str) -> str:
        return _validate_heading(value)

    @field_validator("body")
    @classmethod
    def _check_body(cls, value: str) -> str:
        return _validate_section_body(value)

    @field_validator("local_path")
    @classmethod
    def _check_local_path(cls, value: str) -> str:
        return _validate_local_path(value)

    @model_validator(mode="after")
    def _check_section_identity(self) -> Self:
        _validate_section_id(self.section_id, source=self.source, slug=self.slug)
        return self


class IndexedSection(BaseModel):
    """One chunk ready for insertion into the DuckDB ``sections`` table."""

    model_config = _STRICT_MODEL

    section_id: str
    source: str
    slug: str
    url: str
    doc_title: str
    heading: str
    heading_level: int = Field(ge=1, le=3)
    body: str
    local_path: str
    content_hash: str

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_source(value)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        return _validate_slug(value)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_url(value)

    @field_validator("doc_title")
    @classmethod
    def _check_doc_title(cls, value: str) -> str:
        return _validate_title(value)

    @field_validator("heading")
    @classmethod
    def _check_heading(cls, value: str) -> str:
        return _validate_heading(value)

    @field_validator("body")
    @classmethod
    def _check_body(cls, value: str) -> str:
        return _validate_section_body(value)

    @field_validator("local_path")
    @classmethod
    def _check_local_path(cls, value: str) -> str:
        return _validate_local_path(value)

    @field_validator("content_hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        return _validate_hash(value)

    @model_validator(mode="after")
    def _check_section_identity(self) -> Self:
        _validate_section_id(self.section_id, source=self.source, slug=self.slug)
        return self


class SourceSyncResult(BaseModel):
    """Per-source outcome of one ``sync`` run."""

    model_config = _STRICT_MODEL

    source: str
    discovered: int = Field(ge=0)
    written: int = Field(ge=0)
    not_modified: int = Field(ge=0)
    unchanged: int = Field(ge=0)
    stale: int = Field(ge=0)
    pruned: int = Field(ge=0)
    errors: int = Field(ge=0)
    exit_code: int = Field(ge=0)

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_source(value)


class SyncReport(BaseModel):
    """Frozen report for one ``sync`` invocation."""

    model_config = _STRICT_MODEL

    ok: bool
    exit_code: int = Field(ge=0)
    dry_run: bool
    indexed: bool
    index_exit_code: int | None = Field(default=None, ge=0)
    sources: tuple[SourceSyncResult, ...]


class StatusReport(BaseModel):
    """Frozen read-only inventory returned by ``status``."""

    model_config = _STRICT_MODEL

    ok: bool
    exit_code: int = Field(ge=0)
    state_db_exists: bool
    corpus_dir_exists: bool
    index_db_exists: bool
    total_sources: int = Field(ge=0)
    active_urls: int = Field(ge=0)
    stale_urls: int = Field(ge=0)
    error_urls: int = Field(ge=0)
    corpus_files: int = Field(ge=0)
    indexed_sections: int = Field(ge=0)
    last_sync_at: str | None


__all__ = [
    "CorpusDocument",
    "DiscoveredPage",
    "ExtractedDocument",
    "IndexedSection",
    "SearchHit",
    "SourceSyncResult",
    "StatusReport",
    "SyncReport",
]
