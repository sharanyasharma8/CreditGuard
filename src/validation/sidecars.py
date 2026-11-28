"""Independent validation contract for row-keyed train/validation sidecars.

This module validates persisted inputs only. It does not recreate preprocessing,
read model-training objects or import the development package.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class SidecarValidationError(ValueError):
    """Raised when an external validation sidecar fails its declared contract."""


MODEL_FEATURE_COLUMNS = (
    "LIMIT_BAL", "EDUCATION", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
)
PROVENANCE_FIELDS = (
    "dataset_sha256",
    "training_split_sha256",
    "validation_split_sha256",
)
_ROW_KEY_PATTERN = re.compile(r"^uci-[0-9]{5,}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def verify_sidecar_artifact_hashes(
    project_root: str | Path,
    artifacts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Path]:
    """Verify the four project-relative sidecar files before parsing their bytes.

    A per-split sidecar manifest must contain exactly features, labels, sensitive
    and duplicate_groups entries, each with a relative path and SHA256 digest.
    Paths outside the project root and checksum mismatches are rejected.
    """
    required = {"features", "labels", "sensitive", "duplicate_groups"}
    if not isinstance(artifacts, Mapping) or set(artifacts) != required:
        raise SidecarValidationError(
            "Sidecar artifact records must be exactly features, labels, sensitive "
            "and duplicate_groups."
        )
    root = Path(project_root).resolve()
    verified: dict[str, Path] = {}
    for name in sorted(required):
        record = artifacts[name]
        if not isinstance(record, Mapping):
            raise SidecarValidationError(f"{name} artifact record must be a mapping.")
        relative_path = record.get("path")
        expected_hash = record.get("sha256")
        if not isinstance(relative_path, str) or not relative_path:
            raise SidecarValidationError(f"{name} artifact path is missing.")
        if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(expected_hash):
            raise SidecarValidationError(f"{name} artifact SHA256 is malformed.")
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise SidecarValidationError(
                f"{name} artifact path escapes the project root."
            ) from error
        if not candidate.is_file():
            raise SidecarValidationError(f"{name} artifact file is missing.")
        digest = hashlib.sha256()
        with candidate.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise SidecarValidationError(f"{name} artifact SHA256 mismatch.")
        verified[name] = candidate
    return verified


def _row_keys(values: Sequence[Any], name: str) -> list[str]:
    """Validate canonical UCI row keys without coercing missing values to strings."""
    result = []
    for value in values:
        if pd.isna(value):
            raise SidecarValidationError(f"{name} contains a missing row_key.")
        key = str(value)
        if not _ROW_KEY_PATTERN.fullmatch(key):
            raise SidecarValidationError(
                f"{name} contains a non-canonical row_key: {key!r}."
            )
        result.append(key)
    if len(result) != len(set(result)):
        raise SidecarValidationError(f"{name} contains duplicate row_key values.")
    return result


def _align_sidecar(
    frame: pd.DataFrame,
    *,
    name: str,
    columns: Sequence[str],
    expected_row_keys: Sequence[str],
) -> pd.DataFrame:
    """Check exact columns and key coverage, then align rows to split-manifest order."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise SidecarValidationError(f"{name} must be a non-empty DataFrame.")
    expected_columns = ["row_key", *columns]
    if frame.columns.tolist() != expected_columns:
        raise SidecarValidationError(
            f"{name} columns must be exactly {expected_columns} in that order."
        )
    observed_keys = _row_keys(frame["row_key"].tolist(), name)
    expected_keys = _row_keys(expected_row_keys, "expected split membership")
    if set(observed_keys) != set(expected_keys) or len(observed_keys) != len(expected_keys):
        missing = sorted(set(expected_keys) - set(observed_keys))
        unexpected = sorted(set(observed_keys) - set(expected_keys))
        raise SidecarValidationError(
            f"{name} row_key coverage mismatch; missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}."
        )
    aligned = frame.copy(deep=True)
    aligned["row_key"] = observed_keys
    return (
        aligned.set_index("row_key")
        .reindex(expected_keys)
        .rename_axis("row_key")
    )


def _validate_provenance(
    supplied: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> dict[str, str]:
    """Require the three frozen data/split hashes to match the reviewed manifests."""
    if not isinstance(supplied, Mapping) or not isinstance(expected, Mapping):
        raise SidecarValidationError("Sidecar provenance must be supplied as mappings.")
    result: dict[str, str] = {}
    for field in PROVENANCE_FIELDS:
        actual = supplied.get(field)
        required = expected.get(field)
        if (
            not isinstance(actual, str)
            or not _SHA256_PATTERN.fullmatch(actual)
            or not isinstance(required, str)
            or not _SHA256_PATTERN.fullmatch(required)
        ):
            raise SidecarValidationError(
                f"Sidecar provenance field {field} must be a lowercase SHA256 digest."
            )
        if actual != required:
            raise SidecarValidationError(
                f"Sidecar provenance mismatch for {field}."
            )
        result[field] = actual
    return result


def validate_split_sidecars(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    sensitive: pd.DataFrame,
    duplicate_groups: pd.DataFrame,
    *,
    expected_row_keys: Sequence[str],
    provenance: Mapping[str, Any],
    expected_provenance: Mapping[str, Any],
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
) -> dict[str, Any]:
    """Validate and row-key align one split's four independent sidecars.

    Sidecar schemas are:
    - features: row_key followed by the exact 21 model features in canonical order;
    - labels: row_key,target;
    - sensitive: row_key,SEX,MARRIAGE (AGE remains a predictive input);
    - duplicate groups: row_key,duplicate_group_id.

    Input file order is not trusted. Every sidecar must contain exactly the split's
    canonical keys and is returned in the caller-supplied split-manifest order.
    """
    keys = _row_keys(expected_row_keys, "expected split membership")
    if not keys:
        raise SidecarValidationError("Expected split membership must not be empty.")
    if len(set(feature_columns)) != len(feature_columns):
        raise SidecarValidationError("Feature column names must be unique.")
    if set(feature_columns).intersection({"ID", "SEX", "MARRIAGE"}):
        raise SidecarValidationError(
            "ID, SEX and MARRIAGE cannot appear in predictive feature columns."
        )
    if "AGE" not in feature_columns:
        raise SidecarValidationError("AGE must remain in the predictive feature matrix.")

    aligned_features = _align_sidecar(
        features,
        name="features",
        columns=feature_columns,
        expected_row_keys=keys,
    )
    aligned_labels = _align_sidecar(
        labels,
        name="labels",
        columns=("target",),
        expected_row_keys=keys,
    )
    aligned_sensitive = _align_sidecar(
        sensitive,
        name="sensitive attributes",
        columns=("SEX", "MARRIAGE"),
        expected_row_keys=keys,
    )
    aligned_groups = _align_sidecar(
        duplicate_groups,
        name="duplicate groups",
        columns=("duplicate_group_id",),
        expected_row_keys=keys,
    )

    if aligned_features.isna().any().any():
        raise SidecarValidationError("Feature sidecar contains missing values.")
    numeric_features = aligned_features.select_dtypes(include=[np.number])
    if len(numeric_features.columns) != len(feature_columns):
        raise SidecarValidationError("All model features must have numeric dtypes.")
    if not np.isfinite(numeric_features.to_numpy(dtype=float)).all():
        raise SidecarValidationError("Feature sidecar contains non-finite values.")

    target = aligned_labels["target"]
    if (
        not pd.api.types.is_numeric_dtype(target.dtype)
        or target.isna().any()
        or not set(pd.unique(target)).issubset({0, 1})
        or set(pd.unique(target)) != {0, 1}
    ):
        raise SidecarValidationError(
            "Target sidecar must contain both binary labels 0 and 1."
        )

    if aligned_sensitive.isna().any().any():
        raise SidecarValidationError("Sensitive-attribute sidecar contains missing values.")
    if any(
        not pd.api.types.is_numeric_dtype(aligned_sensitive[column].dtype)
        for column in ("SEX", "MARRIAGE")
    ):
        raise SidecarValidationError("SEX and MARRIAGE must have numeric dtypes.")
    if not np.isfinite(aligned_sensitive.to_numpy(dtype=float)).all():
        raise SidecarValidationError(
            "Sensitive-attribute sidecar contains non-finite values."
        )

    group_ids = aligned_groups["duplicate_group_id"]
    if group_ids.map(lambda value: isinstance(value, str) and not value.strip()).any():
        raise SidecarValidationError("Duplicate-group IDs must not be blank.")
    if group_ids.isna().any():
        raise SidecarValidationError("Duplicate-group sidecar contains missing group IDs.")

    feature_to_group: dict[tuple[Any, ...], str] = {}
    group_to_feature: dict[str, tuple[Any, ...]] = {}
    for feature_row, group_id in zip(
        aligned_features.itertuples(index=False, name=None),
        group_ids.astype(str).tolist(),
        strict=True,
    ):
        feature_key = tuple(feature_row)
        group_key = str(group_id)
        previous_group = feature_to_group.get(feature_key)
        if previous_group is not None and previous_group != group_key:
            raise SidecarValidationError(
                "Identical feature rows have inconsistent duplicate-group IDs."
            )
        previous_feature = group_to_feature.get(group_key)
        if previous_feature is not None and previous_feature != feature_key:
            raise SidecarValidationError(
                "A duplicate-group ID is assigned to different feature rows."
            )
        feature_to_group[feature_key] = group_key
        group_to_feature[group_key] = feature_key

    verified_provenance = _validate_provenance(provenance, expected_provenance)
    return {
        "X": aligned_features,
        "y": target.rename("target"),
        "sensitive": aligned_sensitive,
        "duplicate_group_ids": group_ids.rename("duplicate_group_id"),
        "row_keys": keys,
        "row_count": len(keys),
        "feature_columns": list(feature_columns),
        "provenance": verified_provenance,
        "row_key_alignment_verified": True,
    }



def _membership_sha256(values: Sequence[Any]) -> str:
    """Reproduce the data-preparation source-index membership digest."""
    normalized = []
    for value in values:
        if pd.isna(value):
            raise SidecarValidationError("Split membership contains a missing source index.")
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        normalized.append(value)
    normalized.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _row_key_membership_sha256(values: Sequence[str]) -> str:
    """Reproduce the sidecar manifest's sorted newline-delimited row-key digest."""
    payload = "\n".join(sorted(str(value) for value in values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_validation_sidecar_manifest(
    sidecar_dir: str | Path,
    split_manifest_path: str | Path,
    split_indices_path: str | Path,
    *,
    expected_source_revision: str,
    expected_dataset_sha256: str,
    expected_training_split_sha256: str,
    expected_validation_split_sha256: str,
    expected_split_manifest_sha256: str,
    expected_split_indices_sha256: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Verify the sidecar manifest and all permitted train/validation files.

    The split-index CSV is used only to independently verify train and validation
    source-index membership and group assignments. Test membership is not used
    by this reader. No test features, labels, predictions or metrics are opened.
    """
    root = Path(sidecar_dir).resolve()
    if not root.is_dir():
        raise SidecarValidationError(f"Sidecar directory does not exist: {root}")

    manifest_path = root / "validation_sidecar_manifest.json"
    if not manifest_path.is_file():
        raise SidecarValidationError("validation_sidecar_manifest.json is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise SidecarValidationError("Sidecar manifest must be a JSON object.")
    if manifest.get("manifest_version") != 1:
        raise SidecarValidationError("Unsupported sidecar manifest version.")
    if manifest.get("source_revision") != expected_source_revision:
        raise SidecarValidationError("Sidecar source revision mismatch.")
    if manifest.get("source_dataset_sha256") != expected_dataset_sha256:
        raise SidecarValidationError("Sidecar source dataset SHA256 mismatch.")
    if not _SHA256_PATTERN.fullmatch(expected_dataset_sha256):
        raise SidecarValidationError("Expected dataset SHA256 is malformed.")

    feature_schema = manifest.get("feature_schema")
    if not isinstance(feature_schema, Mapping):
        raise SidecarValidationError("Sidecar feature_schema must be an object.")
    if feature_schema.get("column_count") != len(MODEL_FEATURE_COLUMNS):
        raise SidecarValidationError("Sidecar manifest feature count is not 21.")
    if feature_schema.get("columns_in_order") != list(MODEL_FEATURE_COLUMNS):
        raise SidecarValidationError("Sidecar manifest feature order is not canonical.")
    if feature_schema.get("sensitive_columns_excluded") != ["SEX", "MARRIAGE"]:
        raise SidecarValidationError("Sidecar manifest must exclude SEX and MARRIAGE from X.")

    security = manifest.get("security_boundary")
    expected_security = {
        "exported_splits": ["train", "validation"],
        "test_data_exported": False,
        "test_rows_written": False,
        "test_features_written": False,
        "test_labels_written": False,
        "test_sensitive_attributes_written": False,
        "test_duplicate_group_ids_written": False,
    }
    if not isinstance(security, Mapping) or any(
        security.get(key) != value for key, value in expected_security.items()
    ):
        raise SidecarValidationError(
            "Sidecar manifest does not attest to the complete train/validation-only boundary."
        )

    file_names = {
        f"{partition}_{kind}.csv"
        for partition in ("train", "validation")
        for kind in (
            "features",
            "labels",
            "sensitive_attributes",
            "duplicate_groups",
        )
    }
    file_records = manifest.get("files")
    if not isinstance(file_records, Mapping) or set(file_records) != file_names:
        raise SidecarValidationError(
            "Sidecar manifest must declare exactly the eight permitted train/validation files."
        )
    for path in root.iterdir():
        if path.is_file() and (
            re.match(r"^test(?:[_\-.]|$)", path.name.lower()) is not None
        ):
            raise SidecarValidationError("A test sidecar file is present in the export directory.")

    split_manifest_file = Path(split_manifest_path).resolve()
    split_indices_file = Path(split_indices_path).resolve()
    if not split_manifest_file.is_file() or _sha256(split_manifest_file) != (
        expected_split_manifest_sha256
    ):
        raise SidecarValidationError("Split manifest SHA256 mismatch.")
    if not split_indices_file.is_file() or _sha256(split_indices_file) != (
        expected_split_indices_sha256
    ):
        raise SidecarValidationError("Split-index SHA256 mismatch.")

    split_manifest = json.loads(split_manifest_file.read_text(encoding="utf-8"))
    if not isinstance(split_manifest, dict):
        raise SidecarValidationError("Split manifest must be a JSON object.")
    if split_manifest.get("source_dataframe_sha256") != expected_dataset_sha256:
        raise SidecarValidationError("Split manifest source dataset SHA256 mismatch.")
    if split_manifest.get("all_rows_assigned_once") is not True:
        raise SidecarValidationError("Split manifest does not attest to complete row assignment.")
    if split_manifest.get("split_overlap") is not False:
        raise SidecarValidationError("Split manifest does not attest to disjoint row splits.")

    expected_split_hashes = {
        "train": expected_training_split_sha256,
        "validation": expected_validation_split_sha256,
    }
    if any(not _SHA256_PATTERN.fullmatch(value) for value in expected_split_hashes.values()):
        raise SidecarValidationError("Expected train/validation membership SHA256 is malformed.")

    # Read only membership columns. Test rows in this file are never used below.
    try:
        membership = pd.read_csv(
            split_indices_file,
            usecols=["source_row_index", "row_key", "split", "duplicate_group_id"],
        )
    except (ValueError, OSError) as error:
        raise SidecarValidationError("Split-index membership schema is invalid.") from error
    if membership.empty or membership[
        ["source_row_index", "row_key", "split", "duplicate_group_id"]
    ].isna().any().any():
        raise SidecarValidationError("Split-index membership evidence is incomplete.")
    if (
        membership["row_key"].duplicated().any()
        or membership["source_row_index"].duplicated().any()
    ):
        raise SidecarValidationError(
            "Split-index membership contains duplicate row assignments."
        )

    partitions: dict[str, dict[str, Any]] = {}
    for partition in ("train", "validation"):
        record = file_records
        partition_record = manifest.get("partitions", {}).get(partition)
        if not isinstance(partition_record, Mapping):
            raise SidecarValidationError(f"{partition} partition metadata is missing.")
        split_record = split_manifest.get("splits", {}).get(partition)
        if not isinstance(split_record, Mapping):
            raise SidecarValidationError(f"{partition} split membership is missing.")
        expected_membership_hash = expected_split_hashes[partition]
        if split_record.get("membership_sha256") != expected_membership_hash:
            raise SidecarValidationError(f"{partition} source-index membership hash mismatch.")
        expected_keys = _row_keys(split_record.get("row_keys", []), f"{partition} split manifest")
        if len(expected_keys) != int(split_record.get("row_count", -1)):
            raise SidecarValidationError(f"{partition} split-manifest row count mismatch.")
        observed_rows = membership.loc[membership["split"].astype(str) == partition].copy()
        observed_rows["row_key"] = observed_rows["row_key"].astype(str)
        if (
            len(observed_rows) != len(expected_keys)
            or set(observed_rows["row_key"]) != set(expected_keys)
            or observed_rows["row_key"].duplicated().any()
        ):
            raise SidecarValidationError(
                f"{partition} split-index row keys differ from split manifest."
            )
        if _membership_sha256(observed_rows["source_row_index"].tolist()) != (
            expected_membership_hash
        ):
            raise SidecarValidationError(
                f"{partition} source-index rows do not match membership hash."
            )
        if (
            _row_key_membership_sha256(expected_keys)
            != partition_record.get("row_key_membership_sha256")
        ):
            raise SidecarValidationError(f"{partition} row-key membership hash mismatch.")
        if (
            partition_record.get("source_index_membership_sha256")
            != expected_membership_hash
        ):
            raise SidecarValidationError(f"{partition} sidecar source-index hash mismatch.")
        if (
            partition_record.get("row_count") != len(expected_keys)
            or partition_record.get("unique_row_key_count") != len(expected_keys)
            or partition_record.get("feature_columns") != list(MODEL_FEATURE_COLUMNS)
            or partition_record.get("sensitive_columns") != ["SEX", "MARRIAGE"]
            or partition_record.get("duplicate_group_ids_aligned_by_row_key") is not True
        ):
            raise SidecarValidationError(f"{partition} partition metadata is inconsistent.")

        expected_columns = {
            f"{partition}_features.csv": ["row_key", *MODEL_FEATURE_COLUMNS],
            f"{partition}_labels.csv": ["row_key", "target"],
            f"{partition}_sensitive_attributes.csv": ["row_key", "SEX", "MARRIAGE"],
            f"{partition}_duplicate_groups.csv": ["row_key", "duplicate_group_id"],
        }
        artifacts: dict[str, dict[str, Any]] = {}
        for filename, columns in expected_columns.items():
            file_record = record.get(filename)
            if not isinstance(file_record, Mapping):
                raise SidecarValidationError(f"{filename} file metadata is missing.")
            if (
                file_record.get("path") != filename
                or Path(filename).name != filename
                or Path(filename).is_absolute()
                or "/" in filename
                or "\\" in filename
            ):
                raise SidecarValidationError(f"{filename} must use its exact relative basename.")
            if (
                file_record.get("row_count") != len(expected_keys)
                or file_record.get("columns") != columns
                or file_record.get("key_column") != "row_key"
                or file_record.get("unique_row_keys") is not True
            ):
                raise SidecarValidationError(
                    f"{filename} manifest schema/row-count assertion failed."
                )
            artifacts[filename] = {
                "path": filename,
                "sha256": file_record.get("sha256"),
            }

        generic_artifacts = {
            "features": artifacts[f"{partition}_features.csv"],
            "labels": artifacts[f"{partition}_labels.csv"],
            "sensitive": artifacts[f"{partition}_sensitive_attributes.csv"],
            "duplicate_groups": artifacts[f"{partition}_duplicate_groups.csv"],
        }
        verified = verify_sidecar_artifact_hashes(root, generic_artifacts)
        frames: dict[str, pd.DataFrame] = {}
        for kind, file_key in (
            ("features", "features"),
            ("labels", "labels"),
            ("sensitive", "sensitive"),
            ("duplicate_groups", "duplicate_groups"),
        ):
            frame = pd.read_csv(verified[file_key])
            suffix = {
                "features": "features",
                "labels": "labels",
                "sensitive": "sensitive_attributes",
                "duplicate_groups": "duplicate_groups",
            }[kind]
            filename = f"{partition}_{suffix}.csv"
            if len(frame) != len(expected_keys):
                raise SidecarValidationError(f"{filename} parsed row count mismatch.")
            if frame.columns.tolist() != expected_columns[filename]:
                raise SidecarValidationError(f"{filename} parsed columns mismatch.")
            if frame["row_key"].isna().any() or frame["row_key"].duplicated().any():
                raise SidecarValidationError(f"{filename} row keys are missing or duplicated.")
            frames[kind] = frame

        supplied_provenance = {
            "dataset_sha256": expected_dataset_sha256,
            "training_split_sha256": expected_training_split_sha256,
            "validation_split_sha256": expected_validation_split_sha256,
        }
        validated = validate_split_sidecars(
            frames["features"],
            frames["labels"],
            frames["sensitive"],
            frames["duplicate_groups"],
            expected_row_keys=expected_keys,
            provenance=supplied_provenance,
            expected_provenance=supplied_provenance,
        )
        partitions[partition] = validated
        sidecar_group_by_key = validated["duplicate_group_ids"]
        split_index_group_by_key = (
            observed_rows.set_index("row_key")["duplicate_group_id"].astype(str)
        )
        split_index_group_by_key = split_index_group_by_key.reindex(expected_keys)
        if not sidecar_group_by_key.astype(str).equals(split_index_group_by_key):
            raise SidecarValidationError(
                f"{partition} duplicate-group sidecar does not match split-index membership."
            )

    train_keys = set(partitions["train"]["row_keys"])
    validation_keys = set(partitions["validation"]["row_keys"])
    if train_keys.intersection(validation_keys):
        raise SidecarValidationError("Training and validation row keys overlap.")
    train_groups = set(partitions["train"]["duplicate_group_ids"].astype(str))
    validation_groups = set(partitions["validation"]["duplicate_group_ids"].astype(str))
    if train_groups.intersection(validation_groups):
        raise SidecarValidationError("Training and validation duplicate groups overlap.")

    return manifest, partitions
