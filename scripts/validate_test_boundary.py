#!/usr/bin/env python3
"""Fail the data/report export workflow if final-test metadata is disclosed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.test_boundary import (  # noqa: E402
    FinalTestBoundaryViolation,
    validate_test_boundary,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Generated evidence directory to scan (default: data/processed).",
    )
    parser.add_argument(
        "--require-core-artifacts",
        action="store_true",
        help="Require the canonical split and data-quality export set.",
    )
    args = parser.parse_args()

    try:
        result = validate_test_boundary(
            args.root,
            require_core_artifacts=args.require_core_artifacts,
        )
    except FinalTestBoundaryViolation as error:
        print(str(error), file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2, sort_keys=True))
    print(
        "PASS: generated evidence contains no final-test outcome summaries "
        "or row-level identifiers."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
