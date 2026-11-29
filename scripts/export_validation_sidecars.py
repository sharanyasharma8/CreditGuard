"""Generate train/validation sidecars and training-only DQ-01 evidence."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    splits = load_and_split_data()
    print("SPLIT_DISTRIBUTION")
    print(splits.summary.to_string(index=False))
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

    # Re-scan all prepared, sidecar, DQ-01 and non-outcome EDA exports after
    # generation. The deterministic manifest is required by the training gate.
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
