"""Command-line entry point for the domain-neutral package harness."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import NoReturn

from doc_corpus import package_version
from doc_corpus.exit_codes import EXIT_EX_USAGE, EXIT_SUCCESS


class _UsageArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(EXIT_EX_USAGE)


def _build_parser() -> _UsageArgumentParser:
    parser = _UsageArgumentParser(
        prog="doc-corpus",
        description="Standalone Python package harness.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version()}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the harness CLI and return a canonical exit code."""
    parser = _build_parser()
    try:
        parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_EX_USAGE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
