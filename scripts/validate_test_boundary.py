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
from common.test_boundary_manifest import create_test_boundary_manifest  # noqa: E402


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
    parser.add_argument(
        "--exclude-prepared-boundary-manifest",
        action="store_true",
        help=(
            "Do not rescan the generated MR-11 attestation JSON as payload; "
            "its source revision and evidence hashes are checked separately."
        ),
    )
    parser.add_argument(
        "--scope",
        choices=("prepared", "complete"),
        help="Write a source/hash-bound MR-11 manifest for this evidence scope.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination for a source/hash-bound MR-11 manifest (requires --scope).",
    )
    args = parser.parse_args()

    try:
        if args.scope:
            if args.output is None:
                parser.error("--output is required when --scope is set")
            result = create_test_boundary_manifest(
                PROJECT_ROOT,
                args.output,
                scope=args.scope,
            )
        else:
            if args.output is not None:
                parser.error("--output requires --scope")
            result = validate_test_boundary(
                args.root,
                require_core_artifacts=args.require_core_artifacts,
                exclude_prepared_boundary_manifest=args.exclude_prepared_boundary_manifest,
            )
    except (FinalTestBoundaryViolation, OSError, ValueError) as error:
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
