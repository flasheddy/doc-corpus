"""Shared offline test fixtures."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from doc_corpus.config import SettingsConfig

ROOT = Path(__file__).resolve().parents[1]


class RequestRecorder:
    """Record every request sent through a synchronous MockTransport handler."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler
        self.transport = httpx.MockTransport(self._respond)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


@pytest.fixture
def make_settings() -> Callable[..., SettingsConfig]:
    def factory(**overrides: Any) -> SettingsConfig:
        payload: dict[str, Any] = {
            "user_agent": "doc-corpus-tests/0.1.0",
            "allowed_hosts": ["docs.astral.sh", "opencode.ai"],
            "timeout_seconds": 15.0,
            "max_concurrency_per_host": 4,
            "min_interval_seconds": 0.0,
            "max_response_bytes": 5_242_880,
            "corpus_dir": "out/corpus",
            "state_db": "out/state.db",
            "index_db": "out/index.duckdb",
        }
        payload.update(overrides)
        return SettingsConfig.model_validate(payload)

    return factory


@pytest.fixture
def fixtures_dir() -> Path:
    return ROOT / "tests" / "fixtures"


@pytest.fixture
def root_manifest_path() -> Path:
    return ROOT / "sources.toml"


@pytest.fixture
def root_manifest_text(root_manifest_path: Path) -> str:
    return root_manifest_path.read_text(encoding="utf-8")


@pytest.fixture
def manifest_data(root_manifest_text: str) -> dict[str, Any]:
    return tomllib.loads(root_manifest_text)


@pytest.fixture
def write_manifest(tmp_path: Path) -> Callable[..., Path]:
    def write(text: str, name: str = "sources.toml") -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return write
