#!/usr/bin/env python3
"""Validate generated shareable evidence against the MR-11 test-data boundary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.test_boundary import TestBoundaryViolation, write_boundary_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--scope", choices=("prepared", "complete"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = write_boundary_manifest(args.root, args.output, scope=args.scope)
    except (OSError, ValueError, TestBoundaryViolation) as error:
        print(f"BLOCKED: MR-11 test-boundary check failed: {error}", file=sys.stderr)
        return 2
    print(
        f"MR-11 test-boundary PASS: {manifest['checked_file_count']} files "
        f"checked for scope {args.scope}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
