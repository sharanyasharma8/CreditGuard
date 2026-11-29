"""Generate train/validation sidecars and training-only DQ-01 evidence."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.test_boundary import validate_test_boundary  # noqa: E402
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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    splits = load_and_split_data()
    print("SPLIT_DISTRIBUTION")
    # Do not write target-derived split columns to CI logs; the shareable
    # DQ JSON and manifest preserve train/validation aggregates separately.
    printable_summary = splits.summary.drop(
        columns=[
            "default_count",
            "non_default_count",
            "default_rate",
            "conflicting_target_groups",
            "conflicting_target_rows",
        ],
        errors="ignore",
    )
    print(printable_summary.to_string(index=False))
    print("MULTI_SEED_DIAGNOSTICS")
    if splits.seed_diagnostics_path is not None:
        print(pd.read_csv(splits.seed_diagnostics_path).to_string(index=False))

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
    report_boundary = validate_test_boundary(PROJECT_ROOT / "reports" / "tables")
    figure_boundary = validate_test_boundary(PROJECT_ROOT / "reports" / "figures")
    LOGGER.info("Final-test data-export boundary passed: %s", boundary)
    LOGGER.info("Final-test report-table boundary passed: %s", report_boundary)
    LOGGER.info("Final-test report-figure boundary passed: %s", figure_boundary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
