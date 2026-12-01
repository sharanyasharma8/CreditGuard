#!/usr/bin/env python3
"""Verify and index the complete CreditGuard data-to-assessment evidence chain.

This command only reads source/configuration metadata and generated artifacts.
It does not read final-test outcomes, train models, calculate performance,
select candidates, fit calibration, or set operating thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.data_schemas import MODEL_FEATURE_COLUMNS  # noqa: E402
from common.test_boundary import validate_test_boundary  # noqa: E402
from common.test_boundary_manifest import (  # noqa: E402
    source_revision,
    validate_markdown_artifact,
)

CANDIDATES = ("logistic_regression", "random_forest", "xgboost")
SIDECARS = {
    "features": ("train_features.csv", "validation_features.csv"),
    "labels": ("train_labels.csv", "validation_labels.csv"),
    "sensitive": (
        "train_sensitive_attributes.csv",
        "validation_sensitive_attributes.csv",
    ),
    "groups": (
        "train_duplicate_groups.csv",
        "validation_duplicate_groups.csv",
    ),
}
SOURCE_FILES = {
    "scripts/download_data.py": "official source acquisition and checksum verification",
    "scripts/run_eda.py": "exploratory data analysis implementation",
    "scripts/export_validation_sidecars.py": "prepared split and sidecar export",
    "scripts/run_training_with_provenance.py": "training boundary and provenance wrapper",
    "scripts/train_models.py": "existing candidate-training entry point",
    "scripts/run_validation_pipeline.py": "local independent assessment orchestration",
    "scripts/create_validation_manifest.py": "independent validation input manifest",
    "scripts/build_validation_report.py": "hash-verified Markdown/PDF assessment report",
    "scripts/validate_test_boundary.py": "MR-11 validator command-line interface",
    "scripts/build_evidence_manifest.py": "cross-layer evidence manifest builder",
    "src/common/data_schemas.py": "source and canonical feature schemas",
    "src/common/test_boundary.py": "recursive JSON/CSV/PNG metadata boundary checks",
    "src/common/test_boundary_manifest.py": "hash-bound MR-11 evidence manifests",
    "src/development/data.py": "canonical preparation, recoding and split logic",
    "src/development/features.py": "candidate preprocessing",
    "src/development/sidecars.py": "row-keyed train/validation sidecars",
    "src/development/train.py": "group-aware candidate search and fitting protocol",
    "src/validation/runner.py": "independent train/validation assessment",
}
CONFIG_FILES = {
    "params.yaml": "source, split, candidate search and validation configuration",
    "config/validation_criteria.yaml": "registered independent validation criteria",
    "dvc.yaml": "DVC stage graph and dependency declarations",
    "Makefile": "documented project workflow entry points",
    ".dvc/config": "DVC local configuration and remote declarations",
    "requirements-dev.txt": "development and test dependency declarations",
    "requirements-serve.txt": "shared inference/runtime dependencies",
    "requirements-validation.txt": "validation dependency pins",
    "requirements-reporting.txt": "report-generation dependency pins",
}
PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "mlflow",
    "joblib",
    "pyarrow",
    "PyYAML",
    "dvc",
    "pytest",
    "ruff",
    "mypy",
    "pandera",
    "fairlearn",
    "statsmodels",
    "matplotlib",
    "Pillow",
    "mistune",
    "weasyprint",
)


class EvidenceManifestError(ValueError):
    """Raised when current outputs do not form a consistent evidence chain."""


def _path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or not relative:
        raise EvidenceManifestError(f"Unsafe evidence path: {relative!r}")
    resolved = (root / candidate).resolve()
    if root.resolve() not in resolved.parents:
        raise EvidenceManifestError(f"Evidence path escapes the checkout: {relative}")
    return resolved


def _json(root: Path, relative: str) -> dict[str, Any]:
    try:
        value = json.loads(_path(root, relative).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceManifestError(f"Missing or invalid JSON evidence: {relative}") from error
    if not isinstance(value, dict):
        raise EvidenceManifestError(f"Expected a JSON object: {relative}")
    return value


def _yaml(root: Path, relative: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(_path(root, relative).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise EvidenceManifestError(f"Missing or invalid YAML configuration: {relative}") from error
    if not isinstance(value, dict):
        raise EvidenceManifestError(f"Expected a YAML mapping: {relative}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _false(mapping: dict[str, Any], field: str, label: str) -> None:
    if mapping.get(field) is not False:
        raise EvidenceManifestError(f"{label} must explicitly record {field}=false.")


def _hash(root: Path, relative: str, expected: Any, label: str) -> str:
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise EvidenceManifestError(f"{label} has an invalid SHA256.")
    path = _path(root, relative)
    if not path.is_file():
        raise EvidenceManifestError(f"{label} is missing: {relative}")
    actual = _sha256(path)
    if actual != expected:
        raise EvidenceManifestError(f"{label} SHA256 mismatch: {relative}")
    return actual


def _record(root: Path, relative: str, purpose: str) -> dict[str, Any]:
    path = _path(root, relative)
    if not path.is_file():
        raise EvidenceManifestError(f"Required artifact is missing: {relative}")
    return {
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "purpose": purpose,
    }


def _tree_records(
    root: Path,
    artifacts: dict[str, dict[str, Any]],
    directory: str,
    purpose: str,
) -> None:
    target = _path(root, directory)
    if not target.is_dir():
        raise EvidenceManifestError(f"Required output directory is missing: {directory}")
    paths = sorted(path for path in target.rglob("*") if path.is_file())
    if not paths:
        raise EvidenceManifestError(f"Required output directory is empty: {directory}")
    for path in paths:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        artifacts[relative] = _record(root, relative, purpose)


def _verify_manifest_records(
    root: Path,
    records: Any,
    *,
    label: str,
) -> dict[str, str]:
    if not isinstance(records, dict) or not records:
        raise EvidenceManifestError(f"{label} file records are missing.")
    result: dict[str, str] = {}
    for relative, record in sorted(records.items()):
        if not isinstance(relative, str) or not isinstance(record, dict):
            raise EvidenceManifestError(f"{label} contains a malformed file record.")
        path_value = record.get("path", relative)
        if path_value != relative:
            raise EvidenceManifestError(f"{label} path is not canonical: {relative!r}")
        result[relative] = _hash(
            root, relative, record.get("sha256"), f"{label} {relative}"
        )
        size = record.get("size_bytes")
        if isinstance(size, int) and _path(root, relative).stat().st_size != size:
            raise EvidenceManifestError(f"{label} file size mismatch: {relative}")
    return result


def _environment() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise EvidenceManifestError(
                f"Required runtime package is not installed: {name}"
            ) from error
    inventory = sorted(
        {
            (item.name, item.version)
            for item in importlib.metadata.distributions()
            if item.name
        }
    )
    result = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "selected_package_versions": packages,
        "resolved_distribution_inventory": inventory,
    }
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    result["inventory_sha256"] = hashlib.sha256(canonical).hexdigest()
    return result


def _dvc_state(root: Path) -> dict[str, Any]:
    version = subprocess.run(
        ["dvc", "--version"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    remotes = subprocess.run(
        ["dvc", "remote", "list"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if version.returncode != 0 or remotes.returncode != 0:
        raise EvidenceManifestError("Could not inspect the installed DVC configuration.")
    names = [line.split()[0] for line in remotes.stdout.splitlines() if line.strip()]
    return {
        "version": version.stdout.strip(),
        "configured_remote_names": names,
        "remote_configured": bool(names),
        "storage_scope": "shared_remote" if names else "local_cache_only",
    }


def _verify_sidecar_contents(
    root: Path,
    manifest: dict[str, Any],
    split: dict[str, Any],
) -> dict[str, str]:
    """Read only train/validation sidecars and verify key, schema and group alignment."""
    base = "data/processed/validation_sidecars"
    records = manifest.get("files")
    expected_files = {
        filename for members in SIDECARS.values() for filename in members
    }
    if not isinstance(records, dict) or set(records) != expected_files:
        raise EvidenceManifestError("Sidecar manifest file set is incomplete or unexpected.")

    expected_features = list(MODEL_FEATURE_COLUMNS)
    result_hashes: dict[str, str] = {}
    partition_group_ids: dict[str, set[str]] = {}
    for partition in ("train", "validation"):
        expected_keys: list[str] | None = None
        frames: dict[str, pd.DataFrame] = {}
        expected_columns = {
            "features": ["row_key", *expected_features],
            "labels": ["row_key", "target"],
            "sensitive": ["row_key", "SEX", "MARRIAGE"],
            "groups": ["row_key", "duplicate_group_id"],
        }
        for category, members in SIDECARS.items():
            filename = next(name for name in members if name.startswith(partition + "_"))
            record = records[filename]
            if not isinstance(record, dict) or record.get("path") != filename:
                raise EvidenceManifestError(f"Malformed sidecar record: {filename}")
            relative = f"{base}/{filename}"
            result_hashes[relative] = _hash(
                root, relative, record.get("sha256"), f"Sidecar {filename}"
            )
            if record.get("key_column") != "row_key" or record.get("unique_row_keys") is not True:
                raise EvidenceManifestError(f"Unique row-key contract not attested: {filename}")
            frame = pd.read_csv(_path(root, relative))
            if frame.columns.tolist() != expected_columns[category]:
                raise EvidenceManifestError(f"Unexpected sidecar schema: {filename}")
            if len(frame) != record.get("row_count"):
                raise EvidenceManifestError(f"Sidecar row count mismatch: {filename}")
            keys = frame["row_key"]
            if (
                keys.isna().any()
                or not keys.is_unique
                or not keys.map(lambda item: isinstance(item, str) and bool(item.strip())).all()
            ):
                raise EvidenceManifestError(f"Invalid row keys in {filename}")
            values = keys.tolist()
            if expected_keys is None:
                expected_keys = values
            elif values != expected_keys:
                raise EvidenceManifestError(
                    f"Row-key order differs across {partition} sidecars."
                )
            frames[category] = frame
        if expected_keys is None:
            raise EvidenceManifestError(f"No sidecar rows found for {partition}.")
        digest = hashlib.sha256(
            "\n".join(sorted(expected_keys)).encode("utf-8")
        ).hexdigest()
        partition_meta = manifest.get("partitions", {}).get(partition)
        split_meta = split.get("splits", {}).get(partition)
        if not isinstance(partition_meta, dict) or not isinstance(split_meta, dict):
            raise EvidenceManifestError(f"Missing {partition} split metadata.")
        if len(expected_keys) != split_meta.get("row_count"):
            raise EvidenceManifestError(f"{partition} sidecar count differs from split manifest.")
        if digest != partition_meta.get("row_key_membership_sha256"):
            raise EvidenceManifestError(f"{partition} row-key membership hash mismatch.")
        if partition_meta.get("source_index_membership_sha256") != split_meta.get(
            "membership_sha256"
        ):
            raise EvidenceManifestError(f"{partition} source-index membership mismatch.")

        features = frames["features"].drop(columns=["row_key"])
        groups = frames["groups"]["duplicate_group_id"]
        if groups.isna().any() or not groups.map(
            lambda item: isinstance(item, str) and bool(item.strip())
        ).all():
            raise EvidenceManifestError(f"{partition} duplicate-group IDs are invalid.")
        feature_to_group: dict[tuple[Any, ...], str] = {}
        group_to_feature: dict[str, tuple[Any, ...]] = {}
        partition_group_ids[partition] = set(groups.astype(str))
        for row, group_id in zip(
            features.itertuples(index=False, name=None), groups.tolist(), strict=True
        ):
            feature_key = tuple(row)
            group_key = str(group_id)
            if feature_key in feature_to_group and feature_to_group[feature_key] != group_key:
                raise EvidenceManifestError(
                    f"{partition} repeated feature vectors have different group IDs."
                )
            if group_key in group_to_feature and group_to_feature[group_key] != feature_key:
                raise EvidenceManifestError(
                    f"{partition} group ID is assigned to different feature vectors."
                )
            feature_to_group[feature_key] = group_key
            group_to_feature[group_key] = feature_key
    if partition_group_ids["train"].intersection(partition_group_ids["validation"]):
        raise EvidenceManifestError(
            "A duplicate-feature group crosses the train/validation boundary."
        )
    return result_hashes


def build_evidence_manifest(
    project_root: str | Path,
    output_path: str | Path = "reports/evidence_manifest.json",
) -> dict[str, Any]:
    """Verify and index the completed acquisition-to-assessment evidence."""
    root = Path(project_root).resolve()
    output = Path(output_path)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    if root not in output.parents:
        raise EvidenceManifestError("Evidence manifest output must be inside the checkout.")
    revision = source_revision(root)

    params = _yaml(root, "params.yaml")
    acquisition = _json(root, "data/raw/dataset_manifest.json")
    split = _json(root, "data/processed/split_manifest.json")
    quality = _json(root, "data/processed/data_quality_summary.json")
    sidecar = _json(
        root, "data/processed/validation_sidecars/validation_sidecar_manifest.json"
    )
    training = _json(root, "reports/training_run_provenance.json")
    boundary = _json(root, "reports/validation/test_boundary_validation.json")
    report = _json(root, "reports/validation_report_manifest.json")

    raw_relative = "data/raw/default of credit card clients.xls"
    raw_sha = sha256_file(_path(root, raw_relative))
    if acquisition.get("dataset_sha256") != raw_sha:
        raise EvidenceManifestError("Raw UCI workbook hash differs from acquisition manifest.")
    source_sha = split.get("source_dataframe_sha256")
    if not isinstance(source_sha, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha) is None:
        raise EvidenceManifestError("Prepared source dataframe hash is invalid.")
    if training.get("status") != "completed" or training.get("source_revision") != revision:
        raise EvidenceManifestError(
            "Training provenance is incomplete or belongs to another revision."
        )
    dataset_record = training.get("dataset", {})
    if dataset_record.get("raw_file_sha256") != raw_sha:
        raise EvidenceManifestError("Training provenance references another raw workbook.")
    if dataset_record.get("source_dataframe_sha256") != source_sha:
        raise EvidenceManifestError("Training provenance references another prepared dataframe.")
    _false(training.get("training", {}), "test_data_accessed", "Training provenance")
    _false(training.get("training", {}), "validation_used_for_search", "Training provenance")
    _false(
        training.get("training", {}),
        "selection_or_champion_declared",
        "Training provenance",
    )

    partitions = split.get("splits")
    if not isinstance(partitions, dict) or not {
        "train", "validation", "test"
    }.issubset(partitions):
        raise EvidenceManifestError("Split manifest is missing a partition.")
    test_partition = partitions["test"]
    allowed_test_fields = {
        "row_count", "requested_share", "actual_share",
        "membership_sha256", "outcome_summary_withheld",
    }
    if not isinstance(test_partition, dict) or set(test_partition) != allowed_test_fields:
        raise EvidenceManifestError("Reserved-test metadata violates its allowlist.")
    if test_partition.get("outcome_summary_withheld") is not True:
        raise EvidenceManifestError("Reserved-test outcomes are not attested as withheld.")
    quality_test = quality.get("partitions", {}).get("test")
    if not isinstance(quality_test, dict) or set(quality_test) != {
        "row_count", "membership_sha256", "outcome_summary_withheld"
    }:
        raise EvidenceManifestError("Data-quality test record violates its allowlist.")
    if quality_test.get("outcome_summary_withheld") is not True:
        raise EvidenceManifestError("Data-quality summary does not withhold test outcomes.")
    _false(
        quality.get("test_boundary", {}),
        "final_test_outcomes_exported",
        "Data-quality boundary",
    )
    _false(
        quality.get("test_boundary", {}),
        "final_test_row_identifiers_exported",
        "Data-quality boundary",
    )

    features = list(MODEL_FEATURE_COLUMNS)
    feature_schema = sidecar.get("feature_schema")
    if (
        not isinstance(feature_schema, dict)
        or feature_schema.get("column_count") != 21
        or feature_schema.get("columns_in_order") != features
    ):
        raise EvidenceManifestError("Sidecar schema does not match the canonical 21 features.")
    if sidecar.get("source_revision") != revision or sidecar.get(
        "source_dataset_sha256"
    ) != source_sha:
        raise EvidenceManifestError("Sidecar manifest has different source lineage.")
    security = sidecar.get("security_boundary", {})
    if security.get("exported_splits") != ["train", "validation"]:
        raise EvidenceManifestError("Only train and validation sidecars are permitted.")
    _false(security, "test_data_exported", "Sidecar security boundary")
    _false(security, "test_rows_written", "Sidecar security boundary")
    alignment = sidecar.get("alignment_checks", {})
    if alignment.get(
        "features_labels_sensitive_attributes_groups_aligned_by_row_key"
    ) is not True:
        raise EvidenceManifestError("Feature/label/sensitive/group row alignment did not pass.")
    if alignment.get("duplicate_group_ids_aligned_by_row_key") is not True:
        raise EvidenceManifestError("Duplicate-group alignment did not pass.")
    sidecar_hashes = _verify_sidecar_contents(root, sidecar, split)

    if training.get("parameters", {}).get("path") != "params.yaml":
        raise EvidenceManifestError("Training provenance does not reference params.yaml.")
    _hash(
        root,
        "params.yaml",
        training.get("parameters", {}).get("sha256"),
        "Training parameters",
    )
    model_records = training.get("models")
    if not isinstance(model_records, list) or {
        item.get("model_name") for item in model_records if isinstance(item, dict)
    } != set(CANDIDATES):
        raise EvidenceManifestError("All three expected candidate model records are required.")
    candidate_records: list[dict[str, Any]] = []
    actual_folds: dict[str, int] = {}
    for name in CANDIDATES:
        item = next(record for record in model_records if record.get("model_name") == name)
        artifact_path = item.get("artifact")
        manifest_path = item.get("manifest")
        if not isinstance(artifact_path, str) or not isinstance(manifest_path, str):
            raise EvidenceManifestError(f"Candidate output paths are missing for {name}.")
        _hash(root, artifact_path, item.get("artifact_sha256"), f"{name} artifact")
        manifest_sha = _hash(
            root, manifest_path, item.get("manifest_sha256"), f"{name} manifest"
        )
        model = _json(root, manifest_path)
        if model.get("model_name") != name or model.get("source_git_commit") != revision:
            raise EvidenceManifestError(f"{name} model manifest has a different identity/revision.")
        if model.get("dataset_sha256") != source_sha:
            raise EvidenceManifestError(f"{name} model manifest has different dataset lineage.")
        for partition_name in ("train", "validation"):
            if model.get(f"{partition_name}_split_sha256") != partitions[
                partition_name
            ].get("membership_sha256"):
                raise EvidenceManifestError(
                    f"{name} model manifest has different {partition_name} membership."
                )
        if model.get("feature_names_and_order") != features:
            raise EvidenceManifestError(f"{name} model manifest has a different feature schema.")
        _false(model, "test_data_accessed", f"{name} model manifest")
        _false(model, "validation_used_for_search", f"{name} model manifest")
        configured = params.get("models", {}).get(name)
        if not isinstance(configured, dict) or model.get(
            "search_configuration"
        ) != configured:
            raise EvidenceManifestError(f"{name} search settings differ from params.yaml.")
        folds = model.get("cross_validation_folds")
        if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
            raise EvidenceManifestError(f"{name} recorded CV fold count is invalid.")
        requested = configured.get("cv_folds")
        if not isinstance(requested, int) or folds > requested:
            raise EvidenceManifestError(f"{name} actual CV folds exceed requested folds.")
        actual_folds[name] = folds
        candidate_records.append(
            {
                "model_name": name,
                "artifact": artifact_path,
                "artifact_sha256": item["artifact_sha256"],
                "manifest": manifest_path,
                "manifest_sha256": manifest_sha,
                "actual_cv_folds": folds,
                "search_configuration": configured,
            }
        )

    outputs = training.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise EvidenceManifestError("Training provenance has no output hash map.")
    for relative, digest in outputs.items():
        _hash(root, relative, digest, "Training output")

    if boundary.get("status") != "PASS" or boundary.get("scope") != "complete":
        raise EvidenceManifestError("Complete MR-11 export scan has not passed.")
    if boundary.get("source_revision") != revision:
        raise EvidenceManifestError("Complete MR-11 boundary manifest belongs to another revision.")
    for field in (
        "final_test_outcomes_exported",
        "final_test_row_identifiers_exported",
        "test_data_accessed_for_performance",
        "strict_untouched_test_attestation",
    ):
        _false(boundary, field, "Complete MR-11 boundary manifest")
    required_scopes = {
        "data/processed", "reports/eda", "reports/tables", "models", "reports/validation"
    }
    checks = boundary.get("checks")
    if not isinstance(checks, dict) or set(checks) != required_scopes:
        raise EvidenceManifestError("Complete MR-11 manifest has missing/extra scan scopes.")
    for scope in sorted(required_scopes):
        check = checks[scope]
        if (
            not isinstance(check, dict)
            or check.get("passed") is not True
            or check.get("final_test_outcomes_found") is not False
            or check.get("final_test_row_identifiers_found") is not False
        ):
            raise EvidenceManifestError(f"MR-11 recursive scan failed: {scope}")
        validate_test_boundary(
            _path(root, scope), require_core_artifacts=(scope == "data/processed")
        )
    boundary_files = boundary.get("files")
    if not isinstance(boundary_files, dict) or not boundary_files:
        raise EvidenceManifestError("Complete MR-11 manifest has no file hashes.")
    for relative, record in boundary_files.items():
        if not isinstance(record, dict):
            raise EvidenceManifestError(f"Malformed MR-11 record: {relative}")
        _hash(root, relative, record.get("sha256"), "MR-11 scanned file")
        if _path(root, relative).stat().st_size != record.get("size_bytes"):
            raise EvidenceManifestError(f"MR-11 file size mismatch: {relative}")

    if report.get("source_revision") != revision:
        raise EvidenceManifestError("Assessment report belongs to another source revision.")
    if report.get("status") != "complete_educational_assessment_evidence":
        raise EvidenceManifestError("Assessment report is not complete.")
    for field in (
        "test_data_loaded", "calibrator_fitted",
        "production_champion_selected", "fairness_certification",
    ):
        _false(report, field, "Assessment report")
    report_boundary = report.get("test_boundary")
    if not isinstance(report_boundary, dict):
        raise EvidenceManifestError("Assessment report lacks MR-11 boundary metadata.")
    for field in (
        "final_test_outcomes_exported", "final_test_row_identifiers_exported",
        "test_data_accessed_for_performance", "strict_untouched_test_attestation",
    ):
        _false(report_boundary, field, "Assessment report boundary")
    report_inputs = report.get("input_files")
    if not isinstance(report_inputs, dict):
        raise EvidenceManifestError("Assessment report input file records are missing.")
    _verify_manifest_records(root, report_inputs, label="Assessment report input")
    report_outputs = report.get("outputs")
    if not isinstance(report_outputs, dict):
        raise EvidenceManifestError("Assessment report output hashes are missing.")
    if (
        report_outputs.get("markdown") != "validation_report.md"
        or report_outputs.get("pdf") != "validation_report.pdf"
    ):
        raise EvidenceManifestError("Assessment report output paths do not match the contract.")
    markdown_path = "reports/validation_report.md"
    pdf_path = "reports/validation_report.pdf"
    markdown_sha = _hash(
        root, markdown_path, report_outputs.get("markdown_sha256"), "Assessment Markdown"
    )
    pdf_sha = _hash(root, pdf_path, report_outputs.get("pdf_sha256"), "Assessment PDF")
    validate_markdown_artifact(_path(root, markdown_path))
    expected_components = {
        "core_validation": "completed",
        "conceptual_challenge": "completed_with_limitations",
        "candidate_fairness": "completed",
    }
    if report.get("components") != expected_components:
        raise EvidenceManifestError("All three independent assessment components must be complete.")
    lineage = report.get("cross_component_lineage")
    if not isinstance(lineage, dict):
        raise EvidenceManifestError("Assessment cross-component lineage is missing.")
    if lineage.get("dataset_sha256") != source_sha:
        raise EvidenceManifestError("Assessment report references a different dataset.")
    for name in ("train", "validation"):
        if lineage.get(f"{name}_split_sha256") != partitions[name].get(
            "membership_sha256"
        ):
            raise EvidenceManifestError(f"Assessment report references another {name} split.")

    dvc_state = _dvc_state(root)
    if report.get("dvc_remote_configured") is not dvc_state["remote_configured"]:
        raise EvidenceManifestError("Report DVC-remote declaration differs from checkout.")

    artifacts: dict[str, dict[str, Any]] = {
        raw_relative: _record(root, raw_relative, "official UCI workbook"),
        "data/raw/dataset_manifest.json": _record(
            root, "data/raw/dataset_manifest.json", "source acquisition manifest"
        ),
    }
    _tree_records(
        root,
        artifacts,
        "data/processed",
        "prepared data, sidecars and validation predictions",
    )
    _tree_records(root, artifacts, "reports/eda", "EDA tables, figures and figure metadata")
    _tree_records(root, artifacts, "reports/tables", "candidate comparison tables")
    _tree_records(root, artifacts, "models", "fitted candidate models and manifests")
    artifacts["reports/training_run_provenance.json"] = _record(
        root, "reports/training_run_provenance.json", "candidate training provenance"
    )
    _tree_records(
        root,
        artifacts,
        "reports/validation",
        "independent validation/challenge/fairness evidence",
    )
    artifacts[markdown_path] = _record(root, markdown_path, "boundary-scanned assessment Markdown")
    artifacts[pdf_path] = _record(root, pdf_path, "PDF rendered from the scanned Markdown source")
    artifacts["reports/validation_report_manifest.json"] = _record(
        root, "reports/validation_report_manifest.json", "report input/output hash manifest"
    )

    source_files = {
        path: _record(root, path, purpose)
        for path, purpose in sorted(SOURCE_FILES.items())
    }
    config_files = {
        path: _record(root, path, purpose)
        for path, purpose in sorted(CONFIG_FILES.items())
    }
    environment = _environment()
    evidence = {
        "schema_version": 1,
        "manifest_type": "creditguard_end_to_end_assessment_evidence",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "source_and_configuration": {
            "implementation_files": source_files,
            "configuration_files": config_files,
        },
        "source_data": {
            "acquisition_manifest": "data/raw/dataset_manifest.json",
            "raw_workbook": raw_relative,
            "raw_workbook_sha256": raw_sha,
            "source_dataframe_sha256": source_sha,
            "source_name": acquisition.get("source"),
            "source_url": acquisition.get("source_url"),
            "checksum_note": acquisition.get("checksum_note"),
        },
        "preparation": {
            "split_manifest": "data/processed/split_manifest.json",
            "data_quality_summary": "data/processed/data_quality_summary.json",
            "sidecar_manifest": (
                "data/processed/validation_sidecars/validation_sidecar_manifest.json"
            ),
            "feature_schema": {
                "column_count": 21,
                "columns_in_order": features,
                "schema_source": "src/common/data_schemas.py",
                "transform_implementation_files": [
                    "src/development/data.py",
                    "src/development/features.py",
                    "src/development/sidecars.py",
                ],
                "transform_contract": {
                    "source_column_mapping": {"PAY_0": "PAY_1"},
                    "education_recode": {"source_values": [0, 5, 6], "target_value": 4},
                    "marriage_recode": {"source_value": 0, "target_value": 3},
                    "excluded_features": ["ID", "SEX", "MARRIAGE"],
                },
            },
            "split_membership_sha256": {
                name: partitions[name]["membership_sha256"]
                for name in ("train", "validation", "test")
            },
            "split_row_counts": {
                name: partitions[name]["row_count"]
                for name in ("train", "validation", "test")
            },
            "row_key_and_duplicate_group_sidecars": {
                "source_revision": sidecar["source_revision"],
                "feature_schema": feature_schema,
                "partitions": sidecar["partitions"],
                "file_hashes": sidecar_hashes,
                "alignment_checks": sidecar["alignment_checks"],
            },
        },
        "training": {
            "provenance": "reports/training_run_provenance.json",
            "parameters": "params.yaml",
            "random_seed": params.get("reproducibility", {}).get("random_seed"),
            "cv_definition": {
                "splitter": "sklearn.model_selection.StratifiedGroupKFold",
                "shuffle": True,
                "random_state": params.get("reproducibility", {}).get("random_seed"),
                "requested_folds": {
                    name: params.get("models", {}).get(name, {}).get("cv_folds")
                    for name in CANDIDATES
                },
                "actual_folds": actual_folds,
                "scoring": {
                    name: params.get("models", {}).get(name, {}).get("scoring")
                    for name in CANDIDATES
                },
                "implementation_sha256": source_files["src/development/train.py"]["sha256"],
            },
            "candidate_models": candidate_records,
            "validation_predictions": "data/processed/validation_predictions.parquet",
            "validation_labels": "data/processed/validation_sidecars/validation_labels.csv",
            "test_data_accessed": False,
            "validation_used_for_search": False,
            "production_champion_selected": False,
        },
        "independent_assessment": {
            "component_status": expected_components,
            "core_input_manifest": "reports/validation/core/manifest.json",
            "core_provenance": "reports/validation/core/evidence/provenance.json",
            "conceptual_challenge_manifest": (
                "reports/validation/conceptual_challenge/evidence_manifest.json"
            ),
            "conceptual_challenge_provenance": (
                "reports/validation/conceptual_challenge/provenance.json"
            ),
            "candidate_fairness_manifest": "reports/validation/fairness/provenance_manifest.json",
            "candidate_fairness_provenance": "reports/validation/fairness/provenance.json",
            "report_input_hashes": {
                path: record["sha256"]
                for path, record in sorted(report_inputs.items())
            },
        },
        "reporting": {
            "report_manifest": "reports/validation_report_manifest.json",
            "markdown": {"path": markdown_path, "sha256": markdown_sha},
            "pdf": {
                "path": pdf_path,
                "sha256": pdf_sha,
                "derived_from": markdown_path,
                "derivation": "rendered from the boundary-scanned Markdown by the report builder",
            },
        },
        "software_environment": environment,
        "dvc": {
            **dvc_state,
            "pipeline_definition": "dvc.yaml",
            "pipeline_definition_sha256": config_files["dvc.yaml"]["sha256"],
            "lockfile": "dvc.lock",
            "lockfile_included_here": False,
            "lockfile_note": (
                "The clean-checkout attestation records the lockfile hash after DVC completes "
                "to avoid a self-referential evidence-stage digest."
            ),
        },
        "final_test_boundary": {
            "complete_export_scan": "reports/validation/test_boundary_validation.json",
            "status": "PASS",
            "final_test_outcomes_exported": False,
            "final_test_row_identifiers_exported": False,
            "test_data_accessed_for_performance": False,
            "strict_untouched_test_attestation": False,
            "test_partition_record": {
                "row_count": test_partition["row_count"],
                "membership_sha256": test_partition["membership_sha256"],
                "outcome_summary_withheld": True,
            },
            "historical_defect_disposition": boundary.get("historical_export_defect", {}),
        },
        "artifacts": artifacts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evidence_manifest.json"),
    )
    args = parser.parse_args()
    try:
        evidence = build_evidence_manifest(PROJECT_ROOT, args.output)
    except (
        EvidenceManifestError,
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    print(
        f"Evidence manifest verified {len(evidence['artifacts'])} output files "
        f"at source revision {evidence['source_revision']}."
    )
    print(f"Manifest: {args.output}")
    print(
        "DVC storage: "
        + ("configured remote" if evidence["dvc"]["remote_configured"] else "local cache only")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
