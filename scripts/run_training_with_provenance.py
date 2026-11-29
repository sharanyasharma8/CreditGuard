"""Run the existing model-training CLI and seal its local output provenance.

This wrapper does not implement model logic. It verifies the artifacts emitted by
scripts/train_models.py and records hashes, lineage, runtime versions and the
existing test-data safeguards in one machine-readable run record.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from train_models import main as run_training  # noqa: E402

from common.test_boundary import (  # noqa: E402
    FinalTestBoundaryViolation,
    validate_test_boundary,
)
from common.test_boundary_manifest import sha256_file, source_revision  # noqa: E402

LOGGER = logging.getLogger(__name__)
CANDIDATE_MODELS = ("logistic_regression", "random_forest", "xgboost")
PROVENANCE_PATH = Path("reports/training_run_provenance.json")


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object and reject other top-level values."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _git_revision(root: Path) -> str | None:
    """Return the checkout revision when Git metadata is available."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(distribution: str) -> str | None:
    """Return an installed package version, or None when it is not installed."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def verify_prepared_boundary(project_root: Path) -> tuple[Path, dict[str, Any]]:
    """Require the preparation-stage MR-11 attestation before training can start."""
    root = project_root.resolve()
    boundary_path = root / "data/processed/test_boundary_validation.json"
    if not boundary_path.is_file():
        raise FileNotFoundError(
            "MR-11 prepared boundary manifest is missing; model training is blocked."
        )
    boundary = _read_json(boundary_path)
    revision = source_revision(root)
    if boundary.get("status") != "PASS" or boundary.get("scope") != "prepared":
        raise RuntimeError("MR-11 prepared export boundary has not passed.")
    if boundary.get("source_revision") != revision:
        raise RuntimeError(
            "Prepared MR-11 boundary manifest is tied to a different source revision."
        )
    checks = boundary.get("checks")
    required_scopes = {"data/processed", "reports/eda"}
    if not isinstance(checks, dict) or not required_scopes.issubset(checks):
        raise RuntimeError("Prepared MR-11 manifest is missing required boundary scan results.")
    for scope in required_scopes:
        result = checks.get(scope)
        if (
            not isinstance(result, dict)
            or result.get("passed") is not True
            or result.get("final_test_outcomes_found") is not False
            or result.get("final_test_row_identifiers_found") is not False
        ):
            raise RuntimeError(f"Prepared MR-11 boundary scan did not pass for {scope}.")
    for flag in (
        "final_test_outcomes_exported",
        "final_test_row_identifiers_exported",
        "test_data_accessed_for_performance",
        "strict_untouched_test_attestation",
    ):
        if boundary.get(flag) is not False:
            raise RuntimeError(f"Prepared MR-11 manifest does not preserve {flag}=false.")
    test_partition = boundary.get("test_partition")
    if not isinstance(test_partition, dict) or test_partition.get(
        "outcome_summary_withheld"
    ) is not True:
        raise RuntimeError("Prepared MR-11 manifest must retain withheld test-outcome status.")
    evidence = boundary.get("files")
    if not isinstance(evidence, dict) or not evidence:
        raise RuntimeError("Prepared MR-11 boundary manifest has no evidence hash map.")
    for relative, record in evidence.items():
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or not isinstance(record, dict):
            raise RuntimeError("Prepared MR-11 manifest contains an unsafe evidence path.")
        path = root / rel
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise RuntimeError(f"Prepared MR-11 evidence hash mismatch: {relative}")

    validate_test_boundary(
        root / "data/processed",
        require_core_artifacts=True,
        exclude_prepared_boundary_manifest=True,
    )
    validate_test_boundary(root / "reports/eda")
    return boundary_path, boundary


def capture_training_provenance(
    project_root: Path,
    *,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Validate model lineage and return a hash-complete training provenance record."""
    root = project_root.resolve()
    boundary_path, boundary = verify_prepared_boundary(root)
    raw_path = root / "data/raw/default of credit card clients.xls"
    acquisition_path = root / "data/raw/dataset_manifest.json"
    params_path = root / "params.yaml"
    split_path = root / "data/processed/split_manifest.json"
    predictions_path = root / "data/processed/validation_predictions.parquet"
    comparison_path = root / "reports/tables/model_cv_comparison.csv"

    required_paths = (
        raw_path,
        acquisition_path,
        params_path,
        split_path,
        boundary_path,
        root / "data/processed/data_quality_summary.json",
        predictions_path,
        comparison_path,
    )
    missing = [str(path.relative_to(root)) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot seal training provenance; required pipeline outputs are missing: "
            + ", ".join(missing)
        )

    acquisition = _read_json(acquisition_path)
    split = _read_json(split_path)
    raw_sha256 = sha256_file(raw_path)
    if acquisition.get("dataset_sha256") != raw_sha256:
        raise RuntimeError("The acquired workbook SHA256 does not match its acquisition manifest.")

    source_dataframe_sha256 = split.get("source_dataframe_sha256")
    if not isinstance(source_dataframe_sha256, str) or not source_dataframe_sha256:
        raise RuntimeError("The split manifest has no source_dataframe_sha256 lineage value.")

    model_records: list[dict[str, Any]] = []
    output_hashes: dict[str, str] = {
        "data/processed/validation_predictions.parquet": sha256_file(predictions_path),
        "reports/tables/model_cv_comparison.csv": sha256_file(comparison_path),
    }
    for model_name in CANDIDATE_MODELS:
        artifact_path = root / "models" / f"{model_name}.joblib"
        manifest_path = root / "models" / f"{model_name}.manifest.json"
        if not artifact_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Training output for {model_name} is incomplete; expected "
                f"{artifact_path.relative_to(root)} and {manifest_path.relative_to(root)}."
            )

        manifest = _read_json(manifest_path)
        artifact_sha256 = sha256_file(artifact_path)
        if manifest.get("model_name") != model_name:
            raise RuntimeError(f"Unexpected model name in {manifest_path}.")
        if manifest.get("artifact_sha256") != artifact_sha256:
            raise RuntimeError(f"Artifact checksum mismatch for {model_name}.")
        if manifest.get("dataset_sha256") != source_dataframe_sha256:
            raise RuntimeError(f"Source dataset lineage mismatch for {model_name}.")
        if manifest.get("test_data_accessed") is not False:
            raise RuntimeError(f"{model_name} manifest does not preserve the test-data boundary.")
        if manifest.get("validation_used_for_search") is not False:
            raise RuntimeError(f"{model_name} manifest does not preserve the search boundary.")

        artifact_rel = str(artifact_path.relative_to(root))
        manifest_rel = str(manifest_path.relative_to(root))
        artifact_manifest_sha256 = sha256_file(manifest_path)
        output_hashes[artifact_rel] = artifact_sha256
        output_hashes[manifest_rel] = artifact_manifest_sha256
        model_records.append(
            {
                "model_name": model_name,
                "artifact": artifact_rel,
                "artifact_sha256": artifact_sha256,
                "manifest": manifest_rel,
                "manifest_sha256": artifact_manifest_sha256,
                "training_run_id": manifest.get("mlflow_run_id"),
                "test_data_accessed": False,
                "validation_used_for_search": False,
            }
        )

    split_records = split.get("splits", {})
    split_hashes: dict[str, dict[str, Any]] = {}
    for name, record in split_records.items():
        if not isinstance(record, dict):
            continue
        split_hashes[name] = {
            "membership_sha256": record.get("membership_sha256"),
            "row_count": record.get("row_count"),
        }
        if name in {"train", "validation"}:
            split_hashes[name]["row_key_sha256"] = record.get("row_key_sha256")
    if set(split_hashes.get("test", {})) != {"membership_sha256", "row_count"}:
        raise RuntimeError(
            "Test split provenance must contain only its membership digest and row count."
        )
    package_names = (
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "mlflow",
        "joblib",
        "pyarrow",
        "PyYAML",
    )
    timestamp = generated_at_utc or datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": 1,
        "status": "completed",
        "stage": "model_training",
        "generated_at_utc": timestamp,
        "source_revision": _git_revision(root),
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "dependencies": {
                name: _package_version(name) for name in package_names
            },
        },
        "parameters": {
            "path": "params.yaml",
            "sha256": sha256_file(params_path),
        },
        "dataset": {
            "source": acquisition.get("source"),
            "source_url": acquisition.get("source_url"),
            "file_name": acquisition.get("file_name"),
            "raw_file_sha256": raw_sha256,
            "source_dataframe_sha256": source_dataframe_sha256,
            "checksum_note": acquisition.get("checksum_note"),
        },
        "test_boundary": {
            "path": str(boundary_path.relative_to(root)),
            "sha256": sha256_file(boundary_path),
            "status": boundary.get("status"),
            "source_revision": boundary.get("source_revision"),
            "files_checked": len(boundary.get("files", {})),
            "final_test_outcomes_exported": False,
            "final_test_row_identifiers_exported": False,
            "strict_untouched_test_attestation": False,
        },
        "split": {
            "random_seed": split.get("random_seed"),
            "strategy": split.get("strategy"),
            "row_count": split.get("row_count"),
            "split_hashes": split_hashes,
        },
        "training": {
            "candidate_models": list(CANDIDATE_MODELS),
            "test_data_accessed": False,
            "validation_used_for_search": False,
            "selection_or_champion_declared": False,
        },
        "outputs": {
            **output_hashes,
            "data/processed/test_boundary_validation.json": sha256_file(boundary_path),
            "data/processed/data_quality_summary.json": sha256_file(
                root / "data/processed/data_quality_summary.json"
            ),
        },
        "models": model_records,
    }


def main() -> int:
    """Run model training, then fail closed if the output evidence is incomplete."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        verify_prepared_boundary(PROJECT_ROOT)
    except (
        FileNotFoundError,
        FinalTestBoundaryViolation,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        LOGGER.error("Training blocked by MR-11 prepared evidence boundary: %s", error)
        return 2

    status: int = run_training()
    if status != 0:
        return status

    try:
        provenance = capture_training_provenance(PROJECT_ROOT)
        destination = PROJECT_ROOT / PROVENANCE_PATH
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        LOGGER.error("Training completed but provenance validation failed: %s", error)
        return 1

    LOGGER.info("Training provenance: %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
