"""Run the independent validation artifact preflight without opening test data.

The current command is intentionally preflight-only. Real performance reporting
requires frozen model/calibration artifacts and the persisted feature/label interface
documented in docs/VALIDATION_ARTIFACT_INTERFACE.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from validation.data_checks import (
    DataValidationError,
    validate_artifact_integrity,
    validate_split_manifest,
)
from validation.gates import TestEvaluationBlocked, authorize_final_test_evaluation


def run_preflight(project_root: Path) -> dict[str, Any]:
    """Verify split lineage and available candidate artifact checksums only."""
    processed = project_root / "data" / "processed"
    models = project_root / "models"
    split_manifest = processed / "split_manifest.json"
    results: dict[str, Any] = {
        "mode": "preflight",
        "test_data_loaded": False,
        "checks": {},
        "unavailable": [],
    }
    if not split_manifest.is_file():
        results["unavailable"].append("data/processed/split_manifest.json")
    else:
        results["checks"]["split_manifest"] = validate_split_manifest(split_manifest)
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
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--supervisor-authorized", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    try:
        if args.final_test:
            if args.freeze_manifest is None:
                raise TestEvaluationBlocked("--freeze-manifest is required with --final-test.")
            result = authorize_final_test_evaluation(
                root / "config" / "validation_criteria.yaml",
                args.freeze_manifest if args.freeze_manifest.is_absolute()
                else root / args.freeze_manifest,
                supervisor_authorized=args.supervisor_authorized,
            )
            output = {
                "mode": "final-test-gate",
                "authorized": result["authorized"],
                "test_data_loaded": False,
                "note": (
                    "Authorization consumed; evaluation must be started by "
                    "the approved test runner."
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
