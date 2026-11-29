"""Run independent model validation from a locally supplied manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from validation.runner import ValidationRunnerError, run_independent_validation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Local validation input JSON manifest.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="New/empty directory for validation evidence.",
    )
    args = parser.parse_args()
    try:
        result = run_independent_validation(args.manifest, args.output_dir)
    except (ValidationRunnerError, OSError, ValueError) as error:
        print(
            json.dumps(
                {"status": "blocked", "error": str(error), "test_data_loaded": False},
                indent=2,
            )
        )
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
