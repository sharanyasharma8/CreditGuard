"""Run independent validation preflight checks without opening test data.

The current command is preflight-only. It checks input lineage and available model
artifact integrity; it does not run model validation or read the reserved test split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from validation.data_checks import (
    DataValidationError,
    validate_artifact_integrity,
    validate_split_indices_file,
)
from validation.gates import TestEvaluationBlocked, authorize_final_test_evaluation


def run_preflight(project_root: Path) -> dict[str, Any]:
    """Verify split lineage and available candidate artifact checksums only."""
    processed = project_root / "data" / "processed"
    models = project_root / "models"
    split_manifest = processed / "split_manifest.json"
    split_indices = processed / "split_indices.csv"
    results: dict[str, Any] = {
        "mode": "preflight",
        "test_data_loaded": False,
        "checks": {},
        "unavailable": [],
    }
    if not split_manifest.is_file():
        results["unavailable"].append("data/processed/split_manifest.json")
    else:
        if not split_indices.is_file():
            results["unavailable"].append("data/processed/split_indices.csv")
        else:
            results["checks"]["split_artifacts"] = validate_split_indices_file(
                split_manifest, split_indices
            )
    model_manifests = sorted(models.glob("*.manifest.json"))
    if not model_manifests:
        results["unavailable"].append("models/*.manifest.json")
    for manifest_path in model_manifests:
        artifact_name = manifest_path.name.removesuffix(".manifest.json") + ".joblib"
        artifact_path = models / artifact_name
        results["checks"][artifact_name] = validate_artifact_integrity(
            artifact_path, manifest_path
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--check-final-test-gate",
        action="store_true",
        help="Check final-test eligibility without consuming authorization or loading test data.",
    )
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument(
        "--authorization-record",
        type=Path,
        help="Path to the signed supervisor authorization JSON record.",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    try:
        if args.check_final_test_gate:
            if args.freeze_manifest is None:
                raise TestEvaluationBlocked(
                    "--freeze-manifest is required with --check-final-test-gate."
                )
            freeze_path = (
                args.freeze_manifest
                if args.freeze_manifest.is_absolute()
                else root / args.freeze_manifest
            )
            if args.authorization_record is None:
                raise TestEvaluationBlocked(
                    "--authorization-record is required with --check-final-test-gate."
                )
            authorization_path = (
                args.authorization_record
                if args.authorization_record.is_absolute()
                else root / args.authorization_record
            )
            result = authorize_final_test_evaluation(
                root / "config" / "validation_criteria.yaml",
                freeze_path,
                authorization_path=authorization_path,
                consume_authorization=False,
            )
            output = {
                "mode": "final-test-eligibility-preflight",
                "authorized_for_later_execution": result["authorized"],
                "authorization_consumed": False,
                "test_data_loaded": False,
                "note": (
                    "Eligibility checked only. A separate approved final evaluator must "
                    "consume authorization immediately before loading the test split."
                ),
                "gate": result,
            }
        else:
            output = run_preflight(root)
    except (DataValidationError, TestEvaluationBlocked, OSError, ValueError) as error:
        output = {"status": "blocked", "test_data_loaded": False, "reason": str(error)}
        print(json.dumps(output, indent=2, sort_keys=True))
        return 2
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
