"""Generate train/validation sidecars and training-only DQ-01 evidence."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from development.data import load_and_split_data  # noqa: E402
from development.dq01 import export_dq01_training_evidence  # noqa: E402
from development.sidecars import export_training_validation_sidecars  # noqa: E402
from common.test_boundary import write_preparation_boundary_manifest  # noqa: E402

LOGGER = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "validation_sidecars",
        help="Directory for the row-keyed sidecars and DQ-01 training evidence.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    splits = load_and_split_data()
    LOGGER.info("Train/validation-only split distribution; test outcomes are not exported.")
    LOGGER.info("\n%s", splits.summary.to_string(index=False))
    if splits.seed_diagnostics_path is not None:
        LOGGER.info(
            "Train/validation-only seed diagnostics:\n%s",
            splits.seed_diagnostics_path.read_text(encoding="utf-8"),
        )

    manifest_path = export_training_validation_sidecars(
        splits,
        args.output_dir,
    )
    profile_path, summary_path = export_dq01_training_evidence(
        splits,
        args.output_dir,
    )
    LOGGER.info("Sidecar manifest: %s", manifest_path)
    LOGGER.info("DQ-01 group profiles: %s", profile_path)
    LOGGER.info("DQ-01 training summary: %s", summary_path)
    boundary = write_preparation_boundary_manifest(PROJECT_ROOT)
    LOGGER.info(
        "MR-11 test-boundary PASS: %d prepared artifacts checked.",
        boundary["checked_file_count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
