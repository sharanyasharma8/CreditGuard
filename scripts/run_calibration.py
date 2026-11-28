"""Run validation-only calibration from the protected GitHub Actions workflow."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = str(PROJECT_ROOT / "src")
if SOURCE_PATH not in sys.path:
    sys.path.insert(0, SOURCE_PATH)
from development.calibrate import run_calibration_from_artifacts  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run calibration using the fixed supervisor-signed training handoff."
    )
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    outputs = run_calibration_from_artifacts(n_splits=args.n_splits)
    for name, path in outputs.items():
        logging.info("%s: %s", name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
