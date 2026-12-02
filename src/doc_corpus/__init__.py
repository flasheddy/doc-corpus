"""Domain-neutral standalone Python package harness."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["package_version"]

_DISTRIBUTION_NAME = "doc-corpus"
_FALLBACK_VERSION = "0.0.0+unknown"


def package_version() -> str:
    """Return the installed distribution version, or a fallback when uninstalled."""
    try:
        return version(_DISTRIBUTION_NAME)
    except PackageNotFoundError:
        return _FALLBACK_VERSION
