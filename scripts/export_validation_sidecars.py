"""Generate train/validation sidecars and training-only DQ-01 evidence."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.test_boundary import validate_test_boundary  # noqa: E402
from common.test_boundary_manifest import create_test_boundary_manifest  # noqa: E402
from development.data import load_and_split_data  # noqa: E402
from development.dq01 import export_dq01_training_evidence  # noqa: E402
from development.sidecars import export_training_validation_sidecars  # noqa: E402

LOGGER = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "validation_sidecars",
        help="Directory for the row-keyed sidecars and DQ-01 training evidence.",
    )
    parser.add_argument(
        "--report-table-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "tables",
        help="Generated report-table directory to boundary-scan before publishing.",
    )
    parser.add_argument(
        "--report-figure-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "figures",
        help="Generated report-figure directory to boundary-scan before publishing.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    splits = load_and_split_data()
    # Keep partition and seed diagnostics in the validated files, not workflow
    # console output. Only the permitted final-test row count is logged.
    LOGGER.info(
        "Split export prepared; final-test row count retained in manifest: %d",
        len(splits.X_test),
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

    # Enforce the boundary after all upstream split/sidecar/DQ exporters have
    # written their outputs and before CI can upload a shareable artifact.
    boundary = validate_test_boundary(
        PROJECT_ROOT / "data" / "processed",
        require_core_artifacts=True,
    )
    report_boundary = validate_test_boundary(args.report_table_dir)
    figure_boundary = validate_test_boundary(args.report_figure_dir)
    LOGGER.info("Final-test data-export boundary passed: %s", boundary)
    LOGGER.info("Final-test report-table boundary passed: %s", report_boundary)
    LOGGER.info("Final-test report-figure boundary passed: %s", figure_boundary)

    # Bind the prepared data and EDA exports to a source revision and file hashes.
    # Training refuses to proceed if this attestation is missing, stale or altered.
    boundary_manifest = create_test_boundary_manifest(
        PROJECT_ROOT,
        Path("data/processed/test_boundary_validation.json"),
        scope="prepared",
    )
    LOGGER.info(
        "MR-11 prepared export boundary PASS: %d files hash-checked at %s.",
        len(boundary_manifest["files"]),
        boundary_manifest["source_revision"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
