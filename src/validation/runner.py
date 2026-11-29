"""Reusable, fail-closed independent validation of local model candidates.

Only train and validation sidecars are read. No development-package imports are
permitted, and this runner has no final-test evaluation path.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
import yaml
from scipy.special import logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class ValidationRunnerError(ValueError):
    """Raised when supplied validation inputs cannot be verified safely."""


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REQUIRED_SIDE_CAR_FILES = {
    "train_features.csv",
    "train_labels.csv",
    "train_duplicate_groups.csv",
    "validation_features.csv",
    "validation_labels.csv",
    "validation_duplicate_groups.csv",
}
PROHIBITED_FEATURES = {"ID", "SEX", "MARRIAGE"}
DEFAULT_OPTIONS = {
    "diagnostic_threshold": 0.5,
    "bootstrap_resamples": 1000,
    "bootstrap_seed": 42,
    "confidence_level": 0.95,
    "calibration_bins": 10,
}
METRIC_NAMES = ("roc_auc", "pr_auc", "brier_score", "log_loss")


@dataclass(frozen=True)
class CandidateInput:
    candidate_id: str
    artifact_path: Path
    artifact_sha256: str
    model_manifest_path: Path
    model_manifest_sha256: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ValidationInputs:
    manifest_path: Path
    manifest_sha256: str
    source_revision: str
    sidecar_manifest_path: Path
    sidecar_manifest_sha256: str
    sidecar_manifest: dict[str, Any]
    registered_criteria_path: Path
    registered_criteria_sha256: str
    registered_criteria: dict[str, Any]
    feature_names: tuple[str, ...]
    X_train: pd.DataFrame
    y_train: np.ndarray
    train_groups: np.ndarray
    X_validation: pd.DataFrame
    y_validation: np.ndarray
    validation_groups: np.ndarray
    sidecar_hashes: dict[str, str]
    candidates: tuple[CandidateInput, ...]
    options: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    """Hash a file using bounded-memory reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValidationRunnerError(f"{label} is not readable valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValidationRunnerError(f"{label} must be a JSON object.")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValidationRunnerError(f"{label} must be a lowercase 64-character SHA256.")
    return value


def _resolve_path(base: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValidationRunnerError(f"{label} path is missing or invalid.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _verified_file(path: Path, expected_hash: Any, label: str) -> str:
    expected = _require_sha256(expected_hash, f"{label} SHA256")
    if not path.is_file():
        raise ValidationRunnerError(f"{label} does not exist: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValidationRunnerError(f"{label} SHA256 mismatch: {path}")
    return actual


def _read_sidecar_csv(
    root: Path,
    file_records: dict[str, Any],
    filename: str,
    expected_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    record = file_records.get(filename)
    if not isinstance(record, dict) or record.get("path") != filename:
        raise ValidationRunnerError(f"Sidecar manifest has no exact record for {filename}.")
    path = root / filename
    digest = _verified_file(path, record.get("sha256"), f"{filename}")
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        raise ValidationRunnerError(f"Could not parse sidecar CSV {filename}.") from error
    declared_columns = record.get("columns")
    if not isinstance(declared_columns, list) or frame.columns.tolist() != declared_columns:
        raise ValidationRunnerError(f"{filename} columns do not match the sidecar manifest.")
    if expected_columns is not None and frame.columns.tolist() != expected_columns:
        raise ValidationRunnerError(f"{filename} has an unexpected or reordered schema.")
    if not isinstance(record.get("row_count"), int) or record["row_count"] != len(frame):
        raise ValidationRunnerError(f"{filename} row count does not match the sidecar manifest.")
    if record.get("key_column") != "row_key" or record.get("unique_row_keys") is not True:
        raise ValidationRunnerError(f"{filename} does not attest unique row keys.")
    if "row_key" not in frame or frame["row_key"].isna().any() or not frame["row_key"].is_unique:
        raise ValidationRunnerError(f"{filename} row keys must be unique and non-null.")
    if not frame["row_key"].map(lambda item: isinstance(item, str) and bool(item.strip())).all():
        raise ValidationRunnerError(f"{filename} row keys must be non-empty strings.")
    return frame, digest


def _membership_hash(keys: pd.Series) -> str:
    payload = "\n".join(sorted(keys.astype(str).tolist())).encode("utf-8")
    return _sha256_bytes(payload)


def _validate_partition_metadata(
    frame: pd.DataFrame,
    partition: str,
    metadata: Any,
    feature_names: tuple[str, ...],
) -> None:
    if not isinstance(metadata, dict):
        raise ValidationRunnerError(f"Sidecar manifest lacks {partition} partition metadata.")
    if metadata.get("row_count") != len(frame):
        raise ValidationRunnerError(f"{partition} row count disagrees with partition metadata.")
    if metadata.get("unique_row_key_count") != frame["row_key"].nunique():
        raise ValidationRunnerError(f"{partition} unique-key count disagrees with metadata.")
    if metadata.get("feature_columns") != list(feature_names):
        raise ValidationRunnerError(
            f"{partition} feature schema does not match the top-level schema."
        )
    if metadata.get("duplicate_group_ids_aligned_by_row_key") is not True:
        raise ValidationRunnerError(f"{partition} duplicate-group row alignment is not attested.")
    expected_membership = _require_sha256(
        metadata.get("row_key_membership_sha256"), f"{partition} row-key membership SHA256"
    )
    if _membership_hash(frame["row_key"]) != expected_membership:
        raise ValidationRunnerError(f"{partition} row-key membership SHA256 mismatch.")
    _require_sha256(
        metadata.get("source_index_membership_sha256"),
        f"{partition} source-index membership SHA256",
    )


def _feature_signatures(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> list[str]:
    signatures: list[str] = []
    for values in frame.loc[:, list(feature_names)].itertuples(index=False, name=None):
        canonical = json.dumps([float(value) for value in values], separators=(",", ":"))
        signatures.append(_sha256_bytes(canonical.encode("utf-8")))
    return signatures


def _validate_feature_group_consistency(
    features: pd.DataFrame,
    groups: pd.Series,
    feature_names: tuple[str, ...],
    partition: str,
) -> None:
    signature_to_group: dict[str, str] = {}
    group_to_signature: dict[str, str] = {}
    signatures = _feature_signatures(features, feature_names)
    for signature, group in zip(signatures, groups.astype(str), strict=True):
        if not group or group.lower() in {"nan", "none", "null"}:
            raise ValidationRunnerError(f"{partition} duplicate group identifiers are missing.")
        old_group = signature_to_group.setdefault(signature, group)
        old_signature = group_to_signature.setdefault(group, signature)
        if old_group != group or old_signature != signature:
            raise ValidationRunnerError(
                f"{partition} duplicate-group IDs disagree with processed feature identity."
            )


def _load_sidecars(
    sidecar_manifest_path: Path,
    sidecar_manifest_sha256: str,
) -> tuple[dict[str, Any], tuple[str, ...], pd.DataFrame, np.ndarray, np.ndarray,
           pd.DataFrame, np.ndarray, np.ndarray, dict[str, str]]:
    _verified_file(sidecar_manifest_path, sidecar_manifest_sha256, "Sidecar manifest")
    sidecar = _read_json(sidecar_manifest_path, "Sidecar manifest")
    if isinstance(sidecar.get("manifest_version"), bool) or sidecar.get("manifest_version") != 1:
        raise ValidationRunnerError("Only validation sidecar manifest_version=1 is supported.")
    sidecar_revision = sidecar.get("source_revision")
    if not isinstance(sidecar_revision, str) or not GIT_SHA_PATTERN.fullmatch(sidecar_revision):
        raise ValidationRunnerError("Sidecar source_revision must be a 40-character Git SHA.")
    boundary = sidecar.get("security_boundary")
    if not isinstance(boundary, dict):
        raise ValidationRunnerError("Sidecar manifest has no security-boundary declaration.")
    if boundary.get("exported_splits") != ["train", "validation"]:
        raise ValidationRunnerError("Only train/validation-only sidecar exports are accepted.")
    forbidden_flags = (
        "test_data_exported", "test_rows_written", "test_features_written",
        "test_labels_written", "test_sensitive_attributes_written",
        "test_duplicate_group_ids_written",
    )
    if any(boundary.get(flag) is not False for flag in forbidden_flags):
        raise ValidationRunnerError(
            "Sidecar manifest does not affirm the final-test data boundary."
        )

    schema = sidecar.get("feature_schema")
    if not isinstance(schema, dict):
        raise ValidationRunnerError("Sidecar manifest has no feature schema.")
    columns = schema.get("columns_in_order")
    if not isinstance(columns, list) or not columns or not all(
        isinstance(item, str) and item for item in columns
    ):
        raise ValidationRunnerError("Feature schema columns_in_order is missing or malformed.")
    feature_names = tuple(columns)
    if len(set(feature_names)) != len(feature_names):
        raise ValidationRunnerError("Feature schema contains duplicate column names.")
    prohibited = PROHIBITED_FEATURES.intersection(feature_names)
    if prohibited:
        raise ValidationRunnerError(f"Prohibited predictive features present: {sorted(prohibited)}")
    if schema.get("column_count") != len(feature_names):
        raise ValidationRunnerError("Feature schema column_count is inconsistent.")

    partitions_metadata = sidecar.get("partitions")
    if not isinstance(partitions_metadata, dict) or set(partitions_metadata) != {
        "train", "validation"
    }:
        raise ValidationRunnerError(
            "Sidecar manifest must contain only train and validation partition metadata."
        )
    records = sidecar.get("files")
    if not isinstance(records, dict) or any("test" in str(name).lower() for name in records):
        raise ValidationRunnerError("Sidecar manifest must not enumerate final-test files.")
    if not isinstance(records, dict) or not REQUIRED_SIDE_CAR_FILES.issubset(records):
        missing = sorted(REQUIRED_SIDE_CAR_FILES - set(records or {}))
        raise ValidationRunnerError(f"Required train/validation sidecars are missing: {missing}")
    root = sidecar_manifest_path.parent
    hashes: dict[str, str] = {}
    partitions: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    partition_keys: dict[str, set[str]] = {}
    for name in ("train", "validation"):
        feature_columns = ["row_key", *feature_names]
        feature_frame, digest = _read_sidecar_csv(
            root, records, f"{name}_features.csv", feature_columns
        )
        hashes[f"{name}_features.csv"] = digest
        label_frame, digest = _read_sidecar_csv(
            root, records, f"{name}_labels.csv", ["row_key", "target"]
        )
        hashes[f"{name}_labels.csv"] = digest
        group_frame, digest = _read_sidecar_csv(
            root, records, f"{name}_duplicate_groups.csv", ["row_key", "duplicate_group_id"]
        )
        hashes[f"{name}_duplicate_groups.csv"] = digest
        keys = feature_frame["row_key"]
        if not keys.equals(label_frame["row_key"]) or not keys.equals(group_frame["row_key"]):
            raise ValidationRunnerError(
                f"{name} sidecar rows are not identically ordered by row_key."
            )
        X = feature_frame.loc[:, list(feature_names)].copy()
        numeric = X.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValidationRunnerError(
                f"{name} features contain missing, non-numeric or non-finite values."
            )
        X = numeric.astype(float)
        y_series = pd.to_numeric(label_frame["target"], errors="coerce")
        if y_series.isna().any() or not set(y_series.unique()).issubset({0, 1}):
            raise ValidationRunnerError(f"{name} labels must be finite binary values 0/1.")
        if set(y_series.unique()) != {0, 1}:
            raise ValidationRunnerError(
                f"{name} must contain both target classes for the requested metrics."
            )
        group_ids = group_frame["duplicate_group_id"]
        if group_ids.isna().any() or not group_ids.map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValidationRunnerError(f"{name} duplicate group IDs must be non-empty strings.")
        metadata = sidecar.get("partitions", {}).get(name)
        _validate_partition_metadata(feature_frame, name, metadata, feature_names)
        _validate_feature_group_consistency(X, group_ids, feature_names, name)
        partitions[name] = (X, y_series.to_numpy(dtype=int), group_ids.astype(str).to_numpy())
        partition_keys[name] = set(keys.astype(str))

    train_X, train_y, train_groups = partitions["train"]
    validation_X, validation_y, validation_groups = partitions["validation"]
    if tuple(train_X.columns) != tuple(validation_X.columns):
        raise ValidationRunnerError("Training and validation feature schema/order differs.")
    if partition_keys["train"].intersection(partition_keys["validation"]):
        raise ValidationRunnerError("Row-key overlap detected across train and validation splits.")
    if set(train_groups).intersection(set(validation_groups)):
        raise ValidationRunnerError("Duplicate-group leakage detected across train and validation.")
    # Identical processed-feature vectors must not appear across the two permitted splits.
    train_signatures = set(_feature_signatures(train_X, feature_names))
    validation_signatures = set(_feature_signatures(validation_X, feature_names))
    if train_signatures.intersection(validation_signatures):
        raise ValidationRunnerError(
            "Identical processed feature rows cross train/validation splits."
        )
    excluded_sensitive = set(
        sidecar.get("feature_schema", {}).get("sensitive_columns_excluded", [])
    )
    if excluded_sensitive != {"SEX", "MARRIAGE"}:
        raise ValidationRunnerError(
            "Sidecar schema must affirm that SEX/MARRIAGE are excluded from model features."
        )
    _require_sha256(sidecar.get("source_dataset_sha256"), "Source dataset SHA256")
    split_membership_hashes = []
    row_membership_hashes = []
    for name in ("train", "validation"):
        split_membership_hashes.append(_require_sha256(
            sidecar["partitions"][name].get("source_index_membership_sha256"),
            f"{name} source-index membership SHA256",
        ))
        row_membership_hashes.append(_require_sha256(
            sidecar["partitions"][name].get("row_key_membership_sha256"),
            f"{name} row-key membership SHA256",
        ))
    if (
        split_membership_hashes[0] == split_membership_hashes[1]
        or row_membership_hashes[0] == row_membership_hashes[1]
    ):
        raise ValidationRunnerError(
            "Train and validation split membership provenance must be distinct."
        )
    return (
        sidecar, feature_names, train_X, train_y, train_groups,
        validation_X, validation_y, validation_groups, hashes,
    )


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _verify_serialization_environment(candidate_id: str, metadata: dict[str, Any]) -> None:
    """Reject model persistence/runtime mismatches before deserializing joblib."""
    trained_python = metadata.get("python_version")
    if not isinstance(trained_python, str) or not re.match(r"^\d+\.\d+\.\d+", trained_python):
        raise ValidationRunnerError(f"{candidate_id} model manifest has no usable Python version.")
    if tuple(trained_python.split(".")[:2]) != tuple(platform.python_version().split(".")[:2]):
        raise ValidationRunnerError(
            f"{candidate_id} Python minor-version mismatch: trained with {trained_python}, "
            f"running with {platform.python_version()}. Use the recorded Python major/minor."
        )
    recorded = metadata.get("dependency_versions")
    if not isinstance(recorded, dict):
        raise ValidationRunnerError(
            f"{candidate_id} model manifest has no dependency_versions mapping."
        )
    critical = ["numpy", "pandas", "scikit-learn", "joblib"]
    algorithm = str(metadata.get("algorithm", "")).lower()
    if "xgb" in algorithm:
        critical.append("xgboost")
    mismatches: list[str] = []
    for distribution in critical:
        expected = recorded.get(distribution)
        actual = _installed_version(distribution)
        if not isinstance(expected, str) or not expected:
            mismatches.append(f"{distribution}: recorded version missing")
        elif actual != expected:
            mismatches.append(
                f"{distribution}: trained {expected}, installed {actual or 'not installed'}"
            )
    if mismatches:
        raise ValidationRunnerError(
            f"{candidate_id} serialization environment mismatch; refusing to load model artifact: "
            + "; ".join(mismatches)
        )


def _load_candidates(
    records: Any,
    base: Path,
    sidecar: dict[str, Any],
    feature_names: tuple[str, ...],
) -> tuple[CandidateInput, ...]:
    if not isinstance(records, list) or not records:
        raise ValidationRunnerError("At least one candidate artifact is required.")
    result: list[CandidateInput] = []
    seen: set[str] = set()
    partitions = sidecar["partitions"]
    for index, item in enumerate(records):
        label = f"candidate[{index}]"
        if not isinstance(item, dict):
            raise ValidationRunnerError(f"{label} must be an object.")
        candidate_id = item.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip() or candidate_id in seen:
            raise ValidationRunnerError(f"{label} candidate_id must be a unique non-empty string.")
        seen.add(candidate_id)
        artifact = _resolve_path(base, item.get("artifact_path"), f"{label} artifact")
        artifact_hash = _verified_file(
            artifact, item.get("artifact_sha256"), f"{candidate_id} artifact"
        )
        manifest_path = _resolve_path(
            base, item.get("model_manifest_path"), f"{label} model manifest"
        )
        manifest_hash = _verified_file(
            manifest_path, item.get("model_manifest_sha256"), f"{candidate_id} model manifest"
        )
        metadata = _read_json(manifest_path, f"{candidate_id} model manifest")
        if metadata.get("model_name") != candidate_id:
            raise ValidationRunnerError(f"{candidate_id} model manifest identity mismatch.")
        if metadata.get("artifact_sha256") != artifact_hash:
            raise ValidationRunnerError(f"{candidate_id} model manifest artifact SHA256 mismatch.")
        if metadata.get("artifact_filename") != artifact.name:
            raise ValidationRunnerError(
                f"{candidate_id} model manifest artifact filename mismatch."
            )
        if metadata.get("dataset_sha256") != sidecar.get("source_dataset_sha256"):
            raise ValidationRunnerError(f"{candidate_id} source-dataset lineage mismatch.")
        if metadata.get("training_split_sha256") != partitions["train"].get(
            "source_index_membership_sha256"
        ):
            raise ValidationRunnerError(f"{candidate_id} training-split provenance mismatch.")
        if metadata.get("validation_split_sha256") != partitions["validation"].get(
            "source_index_membership_sha256"
        ):
            raise ValidationRunnerError(f"{candidate_id} validation-split provenance mismatch.")
        if metadata.get("feature_names_and_order") != list(feature_names):
            raise ValidationRunnerError(f"{candidate_id} model feature schema/order mismatch.")
        excluded_sensitive = metadata.get("sensitive_attributes_excluded")
        if (
            not isinstance(excluded_sensitive, list)
            or set(excluded_sensitive) != {"SEX", "MARRIAGE"}
        ):
            raise ValidationRunnerError(
                f"{candidate_id} manifest must affirm excluded sensitive attributes."
            )
        if metadata.get("test_data_accessed") is not False:
            raise ValidationRunnerError(
                f"{candidate_id} manifest does not preserve test-data boundary."
            )
        if metadata.get("validation_used_for_search") is not False:
            raise ValidationRunnerError(
                f"{candidate_id} manifest does not preserve validation/search boundary."
            )
        source_commit = metadata.get("source_git_commit")
        if not isinstance(source_commit, str) or not GIT_SHA_PATTERN.fullmatch(source_commit):
            raise ValidationRunnerError(
                f"{candidate_id} source_git_commit is missing or malformed."
            )
        required_fields = (
            "model_version", "training_timestamp_utc", "search_configuration",
            "best_hyperparameters", "cross_validation_metrics",
        )
        for required in required_fields:
            if required not in metadata or metadata[required] is None:
                raise ValidationRunnerError(f"{candidate_id} model manifest lacks {required}.")
        if not isinstance(metadata["model_version"], str) or not metadata["model_version"].strip():
            raise ValidationRunnerError(f"{candidate_id} model_version must be a non-empty string.")
        timestamp = metadata["training_timestamp_utc"]
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValidationRunnerError(
                f"{candidate_id} training_timestamp_utc must be an ISO-8601 string."
            )
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValidationRunnerError(
                f"{candidate_id} training_timestamp_utc is not valid ISO-8601."
            ) from error
        if parsed_timestamp.tzinfo is None:
            raise ValidationRunnerError(
                f"{candidate_id} training_timestamp_utc must include a timezone."
            )
        if not isinstance(metadata["search_configuration"], dict) or not isinstance(
            metadata["best_hyperparameters"], dict
        ):
            raise ValidationRunnerError(
                f"{candidate_id} model configuration metadata must be JSON objects."
            )
        cv_metrics = metadata["cross_validation_metrics"]
        if not isinstance(cv_metrics, dict) or not cv_metrics:
            raise ValidationRunnerError(
                f"{candidate_id} cross_validation_metrics must be a non-empty object."
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in cv_metrics.values()
        ):
            raise ValidationRunnerError(
                f"{candidate_id} cross_validation_metrics must contain finite numeric values."
            )
        _verify_serialization_environment(candidate_id, metadata)
        result.append(CandidateInput(
            candidate_id=candidate_id,
            artifact_path=artifact,
            artifact_sha256=artifact_hash,
            model_manifest_path=manifest_path,
            model_manifest_sha256=manifest_hash,
            metadata=metadata,
        ))
    return tuple(result)


def _load_registered_criteria(base: Path, record: Any) -> tuple[Path, str, dict[str, Any]]:
    if not isinstance(record, dict):
        raise ValidationRunnerError("Validation input manifest requires registered_criteria.")
    path = _resolve_path(base, record.get("path"), "registered criteria")
    digest = _verified_file(path, record.get("sha256"), "Registered validation criteria")
    try:
        with path.open("r", encoding="utf-8") as handle:
            criteria = yaml.safe_load(handle)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValidationRunnerError(
            f"Registered validation criteria are not valid YAML: {path}"
        ) from error
    if not isinstance(criteria, dict):
        raise ValidationRunnerError("Registered validation criteria must be a YAML mapping.")
    selection = criteria.get("selection")
    acceptance = criteria.get("acceptance")
    if not isinstance(selection, dict) or not isinstance(acceptance, dict):
        raise ValidationRunnerError(
            "Registered validation criteria require selection and acceptance mappings."
        )
    for key in ("primary_cv_metric", "secondary_metric"):
        if not isinstance(selection.get(key), str) or not selection[key].strip():
            raise ValidationRunnerError(
                f"Registered validation criteria selection.{key} is required."
            )
    tolerance = selection.get("roc_auc_tolerance")
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or tolerance < 0:
        raise ValidationRunnerError("Registered roc_auc_tolerance must be a non-negative number.")
    slope = selection.get("calibration_slope")
    if not isinstance(slope, dict):
        raise ValidationRunnerError("Registered calibration_slope bounds are missing.")
    lower, upper = slope.get("minimum"), slope.get("maximum")
    if (
        not isinstance(lower, (int, float)) or isinstance(lower, bool)
        or not isinstance(upper, (int, float)) or isinstance(upper, bool)
        or lower >= upper
    ):
        raise ValidationRunnerError(
            "Registered calibration_slope bounds must be numeric and ordered."
        )
    status = criteria.get("status")
    if not isinstance(status, str) or not status.strip():
        raise ValidationRunnerError("Registered validation criteria status is missing.")
    return path, digest, criteria


def load_validation_inputs(manifest_path: str | Path) -> ValidationInputs:
    """Verify a caller-supplied JSON contract and load train/validation sidecars only."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise ValidationRunnerError(f"Validation input manifest not found: {path}")
    manifest_hash = sha256_file(path)
    manifest = _read_json(path, "Validation input manifest")
    if isinstance(manifest.get("schema_version"), bool) or manifest.get("schema_version") != 1:
        raise ValidationRunnerError("Validation input manifest schema_version must equal 1.")
    source_revision = manifest.get("source_revision")
    if not isinstance(source_revision, str) or not GIT_SHA_PATTERN.fullmatch(source_revision):
        raise ValidationRunnerError(
            "Validation input source_revision must be a 40-character Git SHA."
        )
    target_definition = manifest.get("target_definition")
    if not isinstance(target_definition, dict) or target_definition.get("column") != "target":
        raise ValidationRunnerError(
            "target_definition must identify the sidecar target column 'target'."
        )
    if (
        isinstance(target_definition.get("positive_label"), bool)
        or isinstance(target_definition.get("negative_label"), bool)
        or target_definition.get("positive_label") != 1
        or target_definition.get("negative_label") != 0
    ):
        raise ValidationRunnerError(
            "target_definition must declare binary labels 0 (negative) and 1 (positive)."
        )
    if (
        not isinstance(target_definition.get("description"), str)
        or not target_definition["description"].strip()
    ):
        raise ValidationRunnerError("target_definition requires a non-empty description.")
    criteria_path, criteria_hash, criteria = _load_registered_criteria(
        path.parent, manifest.get("registered_criteria")
    )
    sidecar_record = manifest.get("sidecar_manifest")
    if not isinstance(sidecar_record, dict):
        raise ValidationRunnerError("Validation input manifest requires sidecar_manifest.")
    sidecar_path = _resolve_path(path.parent, sidecar_record.get("path"), "sidecar manifest")
    sidecar_hash = _require_sha256(sidecar_record.get("sha256"), "Sidecar manifest SHA256")
    (
        sidecar, feature_names, train_X, train_y, train_groups,
        validation_X, validation_y, validation_groups, sidecar_hashes,
    ) = _load_sidecars(sidecar_path, sidecar_hash)
    candidates = _load_candidates(manifest.get("candidates"), path.parent, sidecar, feature_names)
    options = dict(DEFAULT_OPTIONS)
    supplied_options = manifest.get("options", {})
    if not isinstance(supplied_options, dict):
        raise ValidationRunnerError("Validation input options must be a JSON object.")
    options.update(supplied_options)
    threshold = options.get("diagnostic_threshold")
    confidence = options.get("confidence_level")
    resamples = options.get("bootstrap_resamples")
    bins = options.get("calibration_bins")
    seed = options.get("bootstrap_seed")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not 0 < threshold < 1
    ):
        raise ValidationRunnerError("diagnostic_threshold must be in (0, 1).")
    if not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValidationRunnerError("confidence_level must be in (0, 1).")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 100:
        raise ValidationRunnerError("bootstrap_resamples must be an integer >= 100.")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
        raise ValidationRunnerError("calibration_bins must be an integer >= 2.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValidationRunnerError("bootstrap_seed must be a non-negative integer.")
    options["target_definition"] = target_definition
    return ValidationInputs(
        manifest_path=path,
        manifest_sha256=manifest_hash,
        source_revision=source_revision,
        sidecar_manifest_path=sidecar_path,
        sidecar_manifest_sha256=sidecar_hash,
        sidecar_manifest=sidecar,
        registered_criteria_path=criteria_path,
        registered_criteria_sha256=criteria_hash,
        registered_criteria=criteria,
        feature_names=feature_names,
        X_train=train_X,
        y_train=train_y,
        train_groups=train_groups,
        X_validation=validation_X,
        y_validation=validation_y,
        validation_groups=validation_groups,
        sidecar_hashes=sidecar_hashes,
        candidates=candidates,
        options=options,
    )


def _predictions(candidate: CandidateInput, X: pd.DataFrame) -> np.ndarray:
    try:
        estimator = joblib.load(candidate.artifact_path)
    except Exception as error:  # joblib can raise multiple estimator/version errors
        raise ValidationRunnerError(
            f"Could not load candidate artifact {candidate.candidate_id}."
        ) from error
    if (
        list(getattr(estimator, "feature_names_in_", []))
        and list(estimator.feature_names_in_) != X.columns.tolist()
    ):
        raise ValidationRunnerError(
            f"{candidate.candidate_id} fitted feature order differs from input."
        )
    predict_proba = getattr(estimator, "predict_proba", None)
    classes = getattr(estimator, "classes_", None)
    if not callable(predict_proba) or classes is None:
        raise ValidationRunnerError(
            f"{candidate.candidate_id} must expose fitted predict_proba/classes_."
        )
    class_values = np.asarray(classes)
    positive_positions = np.flatnonzero(class_values == 1)
    if len(positive_positions) != 1 or set(class_values.tolist()) != {0, 1}:
        raise ValidationRunnerError(
            f"{candidate.candidate_id} class order must contain exactly 0 and 1."
        )
    try:
        probabilities = np.asarray(predict_proba(X), dtype=float)
    except Exception as error:
        raise ValidationRunnerError(
            f"{candidate.candidate_id} prediction failed on validation features."
        ) from error
    if probabilities.ndim != 2 or probabilities.shape != (len(X), 2):
        raise ValidationRunnerError(
            f"{candidate.candidate_id} returned a malformed probability matrix."
        )
    result = probabilities[:, int(positive_positions[0])]
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValidationRunnerError(
            f"{candidate.candidate_id} returned non-finite/out-of-range predictions."
        )
    return result


def _ks_statistic(y: np.ndarray, probability: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, probability)
    return float(np.max(np.abs(tpr - fpr)))


def _metric_values(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = (probability >= threshold).astype(int)
    auc = float(roc_auc_score(y, probability))
    return {
        "roc_auc": auc,
        "gini": 2.0 * auc - 1.0,
        "ks": _ks_statistic(y, probability),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "tn": int(np.sum((y == 0) & (prediction == 0))),
        "fp": int(np.sum((y == 0) & (prediction == 1))),
        "fn": int(np.sum((y == 1) & (prediction == 0))),
        "tp": int(np.sum((y == 1) & (prediction == 1))),
    }


def calibration_diagnostic(
    y_true: np.ndarray,
    probability: np.ndarray,
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Fit the diagnostic logit(y)~logit(raw probability) regression only.

    This is an assessment regression; no probability calibrator is persisted or
    applied to candidate scores. A failed or non-converged fit is explicitly blocked.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValidationRunnerError(
            "Calibration diagnostic inputs must be aligned non-empty vectors."
        )
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValidationRunnerError(
            "Calibration diagnostic requires binary labels and finite probabilities."
        )
    clipped = np.clip(p, epsilon, 1 - epsilon)
    x = sm.add_constant(logit(clipped), has_constant="add")
    result: dict[str, Any] = {
        "n": int(len(y)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "calibration_intercept": None,
        "calibration_slope": None,
        "converged": False,
        "convergence_status": "not_run",
        "convergence_warning": None,
        "clipping_epsilon": epsilon,
        "calibration_bins": int(n_bins),
    }
    try:
        fitted = sm.Logit(y, x).fit(disp=False, maxiter=200)
        converged = bool(getattr(fitted, "mle_retvals", {}).get("converged", False))
        params = np.asarray(fitted.params, dtype=float)
        finite = params.shape == (2,) and np.isfinite(params).all()
        if converged and finite:
            result["calibration_intercept"] = float(params[0])
            result["calibration_slope"] = float(params[1])
            result["converged"] = True
            result["convergence_status"] = "converged"
        else:
            result["convergence_status"] = "non_converged"
            result["convergence_warning"] = (
                "Diagnostic logistic regression did not converge with finite parameters."
            )
    except Exception as error:  # singular design, perfect separation, optimizer failures
        result["convergence_status"] = "failed"
        result["convergence_warning"] = f"{type(error).__name__}: {error}"

    # ECE is a descriptive binning diagnostic and is independent of the slope fit.
    frame = pd.DataFrame({"y": y, "p": p})
    try:
        frame["bin"] = pd.qcut(frame["p"], q=n_bins, labels=False, duplicates="drop")
        summary = frame.groupby("bin", observed=True).agg(
            n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")
        )
        if summary.empty:
            raise ValueError("No non-empty reliability bins could be formed.")
        result["ece"] = float(
            np.sum((summary["n"] / len(y)) * (summary["observed"] - summary["predicted"]).abs())
        )
        result["reliability_bins_used"] = int(len(summary))
    except Exception as error:
        result["ece"] = None
        result["reliability_bins_used"] = 0
        result["reliability_warning"] = f"{type(error).__name__}: {error}"
    if result.get("ece") is None or not math.isfinite(result["ece"]):
        result["converged"] = False
        result["convergence_status"] = "incomplete"
        result["convergence_warning"] = (
            result.get("convergence_warning") or "ECE diagnostic is incomplete."
        )
    return result


def _cluster_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    n_resamples: int,
    seed: int,
    confidence: float,
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Paired duplicate-group cluster bootstrap for candidate metrics and deltas."""
    group_values, inverse = np.unique(groups.astype(str), return_inverse=True)
    members = [np.flatnonzero(inverse == index) for index in range(len(group_values))]
    if len(members) < 2:
        raise ValidationRunnerError(
            "At least two validation duplicate groups are required for uncertainty estimates."
        )
    rng = np.random.default_rng(seed)
    candidate_draws = {
        name: {metric: [] for metric in METRIC_NAMES} for name in predictions
    }
    pair_draws: dict[tuple[str, str], dict[str, list[float]]] = {}
    candidate_names = sorted(predictions)
    for i, left in enumerate(candidate_names):
        for right in candidate_names[i + 1:]:
            pair_draws[(left, right)] = {metric: [] for metric in METRIC_NAMES}
    attempts = 0
    max_attempts = max(n_resamples * 30, n_resamples + 100)
    while (
        attempts < max_attempts
        and len(next(iter(candidate_draws.values()))["roc_auc"]) < n_resamples
    ):
        attempts += 1
        selected = rng.integers(0, len(members), size=len(members))
        sampled_indices = np.concatenate([members[int(index)] for index in selected])
        sampled_y = y[sampled_indices]
        if set(np.unique(sampled_y)) != {0, 1}:
            continue
        metric_cache: dict[str, dict[str, float]] = {}
        for name in candidate_names:
            metrics = _metric_values(sampled_y, predictions[name][sampled_indices], threshold)
            metric_cache[name] = metrics
            for metric in METRIC_NAMES:
                candidate_draws[name][metric].append(metrics[metric])
        for (left, right), metrics in pair_draws.items():
            for metric in METRIC_NAMES:
                metrics[metric].append(metric_cache[left][metric] - metric_cache[right][metric])
    valid_draws = len(next(iter(candidate_draws.values()))["roc_auc"])
    if valid_draws != n_resamples:
        raise ValidationRunnerError(
            f"Could not generate {n_resamples} valid duplicate-group bootstrap resamples "
            f"within {attempts} attempts."
        )
    alpha = (1.0 - confidence) / 2.0
    candidate_intervals: dict[str, dict[str, Any]] = {}
    for name in candidate_names:
        candidate_intervals[name] = {}
        for metric, values in candidate_draws[name].items():
            low, high = np.quantile(values, [alpha, 1.0 - alpha])
            candidate_intervals[name][metric] = {
                "lower": float(low), "upper": float(high),
                "confidence_level": float(confidence),
                "method": "paired_duplicate_group_cluster_bootstrap",
                "valid_resamples": valid_draws, "attempts": attempts,
            }
    comparisons: list[dict[str, Any]] = []
    for (left, right), metrics in pair_draws.items():
        record: dict[str, Any] = {
            "candidate_a": left,
            "candidate_b": right,
            "difference_definition": "candidate_a minus candidate_b",
            "method": "paired_duplicate_group_cluster_bootstrap",
            "confidence_level": float(confidence),
            "valid_resamples": valid_draws,
            "attempts": attempts,
        }
        for metric, values in metrics.items():
            low, high = np.quantile(values, [alpha, 1.0 - alpha])
            point_delta = (
                _metric_values(y, predictions[left], threshold)[metric]
                - _metric_values(y, predictions[right], threshold)[metric]
            )
            record[f"delta_{metric}"] = float(point_delta)
            record[f"delta_{metric}_ci_lower"] = float(low)
            record[f"delta_{metric}_ci_upper"] = float(high)
        comparisons.append(record)
    return candidate_intervals, comparisons


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    serialized = json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def run_independent_validation(
    manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Validate the supplied candidates and write a closed, hash-indexed evidence set."""
    inputs = load_validation_inputs(manifest_path)
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValidationRunnerError(
            f"Output directory must be empty to prevent evidence overwrite: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, np.ndarray] = {}
    metrics_by_candidate: dict[str, dict[str, Any]] = {}
    calibration_rows: list[dict[str, Any]] = []
    for candidate in inputs.candidates:
        probabilities = _predictions(candidate, inputs.X_validation)
        predictions[candidate.candidate_id] = probabilities
        metrics = _metric_values(
            inputs.y_validation, probabilities, float(inputs.options["diagnostic_threshold"])
        )
        metrics_by_candidate[candidate.candidate_id] = metrics
        calibration = calibration_diagnostic(
            inputs.y_validation, probabilities, n_bins=int(inputs.options["calibration_bins"])
        )
        calibration_rows.append({"candidate_id": candidate.candidate_id, **calibration})

    intervals, comparison_rows = _cluster_bootstrap(
        inputs.y_validation,
        inputs.validation_groups,
        predictions,
        n_resamples=int(inputs.options["bootstrap_resamples"]),
        seed=int(inputs.options["bootstrap_seed"]),
        confidence=float(inputs.options["confidence_level"]),
        threshold=float(inputs.options["diagnostic_threshold"]),
    )

    metric_rows: list[dict[str, Any]] = []
    positive_rate = float(inputs.y_validation.mean())
    for candidate_id, metrics in metrics_by_candidate.items():
        row: dict[str, Any] = {
            "candidate_id": candidate_id,
            "n_validation": int(len(inputs.y_validation)),
            "validation_default_rate": positive_rate,
            "diagnostic_threshold_only": float(inputs.options["diagnostic_threshold"]),
            **metrics,
        }
        for metric in METRIC_NAMES:
            row[f"{metric}_ci_lower"] = intervals[candidate_id][metric]["lower"]
            row[f"{metric}_ci_upper"] = intervals[candidate_id][metric]["upper"]
        row["uncertainty_method"] = "paired_duplicate_group_cluster_bootstrap"
        row["bootstrap_valid_resamples"] = int(inputs.options["bootstrap_resamples"])
        metric_rows.append(row)

    metric_path = destination / "candidate_metrics.csv"
    calibration_path = destination / "calibration_diagnostics.csv"
    comparison_path = destination / "candidate_comparisons.csv"
    checks_path = destination / "validation_checks.json"
    summary_path = destination / "validation_summary.json"
    provenance_path = destination / "provenance.json"
    pd.DataFrame(metric_rows).to_csv(metric_path, index=False, lineterminator="\n")
    pd.DataFrame(calibration_rows).to_csv(calibration_path, index=False, lineterminator="\n")
    comparison_columns = [
        "candidate_a", "candidate_b", "difference_definition", "method", "confidence_level",
        "valid_resamples", "attempts",
        *[field for metric in METRIC_NAMES for field in (
            f"delta_{metric}", f"delta_{metric}_ci_lower", f"delta_{metric}_ci_upper"
        )],
    ]
    pd.DataFrame(comparison_rows, columns=comparison_columns).to_csv(
        comparison_path, index=False, lineterminator="\n"
    )

    calibration_failures = [
        row["candidate_id"] for row in calibration_rows if row.get("converged") is not True
    ]
    data_quality = {
        "train": {
            "rows": int(len(inputs.y_train)),
            "feature_columns": len(inputs.feature_names),
            "missing_feature_values": int(inputs.X_train.isna().sum().sum()),
            "non_finite_feature_values": int(
                (~np.isfinite(inputs.X_train.to_numpy(dtype=float))).sum()
            ),
            "target_missing_values": 0,
            "target_counts": {
                str(int(label)): int(np.sum(inputs.y_train == label)) for label in (0, 1)
            },
            "unique_duplicate_groups": int(pd.Series(inputs.train_groups).nunique()),
            "repeated_group_rows": int(pd.Series(inputs.train_groups).duplicated(keep=False).sum()),
        },
        "validation": {
            "rows": int(len(inputs.y_validation)),
            "feature_columns": len(inputs.feature_names),
            "missing_feature_values": int(inputs.X_validation.isna().sum().sum()),
            "non_finite_feature_values": int(
                (~np.isfinite(inputs.X_validation.to_numpy(dtype=float))).sum()
            ),
            "target_missing_values": 0,
            "target_counts": {
                str(int(label)): int(np.sum(inputs.y_validation == label)) for label in (0, 1)
            },
            "unique_duplicate_groups": int(pd.Series(inputs.validation_groups).nunique()),
            "repeated_group_rows": int(
                pd.Series(inputs.validation_groups).duplicated(keep=False).sum()
            ),
        },
        "sensitive_attribute_files_read": False,
        "test_data_loaded": False,
    }
    data_quality_path = destination / "data_quality_checks.json"
    _write_json(data_quality_path, data_quality)

    checks = {
        "status": "PASS" if not calibration_failures else "BLOCKED",
        "checks": [
            {"name": "input_manifest_hash", "status": "PASS", "sha256": inputs.manifest_sha256},
            {
                "name": "sidecar_manifest_hash",
                "status": "PASS",
                "sha256": inputs.sidecar_manifest_sha256,
            },
            {
                "name": "registered_criteria_hash",
                "status": "PASS",
                "sha256": inputs.registered_criteria_sha256,
                "criteria_status": inputs.registered_criteria["status"],
            },
            {
                "name": "six_train_validation_sidecar_hashes",
                "status": "PASS",
                "files": inputs.sidecar_hashes,
            },
            {"name": "feature_schema_and_row_alignment", "status": "PASS"},
            {"name": "train_validation_row_key_separation", "status": "PASS"},
            {"name": "duplicate_group_and_feature_identity_isolation", "status": "PASS"},
            {"name": "candidate_artifact_and_manifest_hashes", "status": "PASS"},
            {"name": "candidate_split_and_dataset_provenance", "status": "PASS"},
            {"name": "finite_validation_probabilities", "status": "PASS"},
            {
                "name": "paired_duplicate_group_bootstrap",
                "status": "PASS",
                "resamples": int(inputs.options["bootstrap_resamples"]),
            },
            {
                "name": "raw_calibration_diagnostic_convergence",
                "status": "PASS" if not calibration_failures else "BLOCKED",
                "failed_candidates": calibration_failures,
            },
            {"name": "final_test_data_access", "status": "NOT_ACCESSED", "test_data_loaded": False},
        ],
        "test_data_loaded": False,
        "test_data_accessed": False,
        "test_features_read": False,
        "test_labels_read": False,
        "sensitive_attribute_files_read": False,
    }
    _write_json(checks_path, checks)

    candidate_metadata = [
        {
            "candidate_id": candidate.candidate_id,
            "artifact_path": candidate.artifact_path.name,
            "artifact_sha256": candidate.artifact_sha256,
            "model_manifest_path": candidate.model_manifest_path.name,
            "model_manifest_sha256": candidate.model_manifest_sha256,
            "source_git_commit": candidate.metadata["source_git_commit"],
            "model_version": candidate.metadata["model_version"],
            "training_timestamp_utc": candidate.metadata["training_timestamp_utc"],
            "random_seed": candidate.metadata.get("random_seed"),
            "search_configuration": candidate.metadata["search_configuration"],
            "best_hyperparameters": candidate.metadata["best_hyperparameters"],
            "cross_validation_metrics": candidate.metadata["cross_validation_metrics"],
            "mlflow_experiment": candidate.metadata.get("mlflow_experiment"),
            "mlflow_run_id": candidate.metadata.get("mlflow_run_id"),
        }
        for candidate in inputs.candidates
    ]
    result_status = "completed" if not calibration_failures else "blocked"
    summary = {
        "schema_version": 1,
        "status": result_status,
        "validation_source_revision": inputs.source_revision,
        "source_dataset_sha256": inputs.sidecar_manifest["source_dataset_sha256"],
        "target_definition": inputs.options["target_definition"],
        "registered_criteria": {
            "status": inputs.registered_criteria["status"],
            "primary_cv_metric": inputs.registered_criteria["selection"]["primary_cv_metric"],
            "secondary_metric": inputs.registered_criteria["selection"]["secondary_metric"],
            "roc_auc_tolerance": inputs.registered_criteria["selection"]["roc_auc_tolerance"],
            "calibration_slope": inputs.registered_criteria["selection"]["calibration_slope"],
            "criteria_applied_to_select_candidate": False,
        },
        "validation_rows": int(len(inputs.y_validation)),
        "validation_default_rate": positive_rate,
        "candidate_count": len(inputs.candidates),
        "candidates": metric_rows,
        "calibration_failures": calibration_failures,
        "candidate_comparisons": len(comparison_rows),
        "registered_criteria_acceptance_status": inputs.registered_criteria["status"],
        "acceptance_checks_evaluated": False,
        "candidate_selection_performed": False,
        "production_champion_selected": False,
        "calibrator_fitted": False,
        "operating_threshold_changed": False,
        "test_data_loaded": False,
        "notes": [
            "Assessment uses only supplied train/validation sidecars and validation predictions "
            "generated from candidate artifacts.",
            "The diagnostic threshold is a fixed reporting cut only; it is not an operating "
            "threshold or a selection rule.",
            "Calibration intercept/slope are raw-probability diagnostic regressions; no "
            "probability calibrator is fitted or applied.",
            "Confidence intervals use paired duplicate-group cluster bootstrap to preserve "
            "repeated-feature dependence.",
            "Candidate comparisons are descriptive; no champion or production decision is made.",
            "Registered selection and acceptance criteria are recorded but not applied; "
            "criteria status remains as supplied.",
        ],
    }
    _write_json(summary_path, summary)

    output_hashes = {
        path.name: sha256_file(path)
        for path in (
            metric_path, calibration_path, comparison_path, checks_path,
            data_quality_path, summary_path,
        )
    }
    provenance = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_source_revision": inputs.source_revision,
        "input_manifest": {"path": inputs.manifest_path.name, "sha256": inputs.manifest_sha256},
        "sidecar_manifest": {
            "path": inputs.sidecar_manifest_path.name,
            "sha256": inputs.sidecar_manifest_sha256,
            "source_revision": inputs.sidecar_manifest.get("source_revision"),
            "source_dataset_sha256": inputs.sidecar_manifest.get("source_dataset_sha256"),
        },
        "sidecar_files": inputs.sidecar_hashes,
        "registered_criteria": {
            "path": inputs.registered_criteria_path.name,
            "sha256": inputs.registered_criteria_sha256,
            "status": inputs.registered_criteria["status"],
            "selection": inputs.registered_criteria["selection"],
            "acceptance": inputs.registered_criteria["acceptance"],
            "criteria_applied_to_select_candidate": False,
        },
        "candidate_artifacts": candidate_metadata,
        "options": inputs.options,
        "data_quality_summary": data_quality,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__, "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "evidence_outputs": output_hashes,
        "test_data_loaded": False,
    }
    _write_json(provenance_path, provenance)
    return {
        "status": result_status,
        "summary_path": str(summary_path),
        "provenance_path": str(provenance_path),
        "output_hashes": {**output_hashes, "provenance.json": sha256_file(provenance_path)},
        "calibration_failures": calibration_failures,
        "test_data_loaded": False,
    }
