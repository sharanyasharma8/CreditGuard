"""Independent data, split-lineage and model-artifact integrity checks."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """Raised when an input dataset or persisted artifact fails validation."""


PROHIBITED_FEATURES = {"ID", "SEX", "MARRIAGE"}
DEFAULT_MODEL_FEATURES = (
    "LIMIT_BAL", "EDUCATION", "AGE", "PAY_1", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
)


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index_value(value: Any) -> Any:
    if pd.isna(value):
        raise DataValidationError("Split indices cannot contain missing values.")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return format(float(value), ".17g")
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def membership_sha256(indices: Sequence[Any]) -> str:
    """Match the persisted split-manifest membership hash format."""
    values = [_index_value(value) for value in indices]
    values.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_model_inputs(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive: pd.DataFrame,
    *,
    required_features: Sequence[str] = DEFAULT_MODEL_FEATURES,
    required_sensitive: Sequence[str] = ("SEX", "MARRIAGE"),
    target_name: str = "default payment next month",
) -> dict[str, Any]:
    """Validate tabular shape, types, missingness, labels and aligned row identity."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise DataValidationError("X must be a DataFrame and y must be a Series.")
    if not isinstance(sensitive, pd.DataFrame):
        raise DataValidationError("Sensitive attributes must be a DataFrame.")
    if X.empty or y.empty or sensitive.empty:
        raise DataValidationError("Features, labels and sensitive attributes must be non-empty.")
    missing_features = sorted(set(required_features) - set(X.columns))
    prohibited = sorted(PROHIBITED_FEATURES.intersection(X.columns))
    missing_sensitive = sorted(set(required_sensitive) - set(sensitive.columns))
    if missing_features:
        raise DataValidationError(f"Required predictive features are missing: {missing_features}")
    if prohibited:
        raise DataValidationError(f"Prohibited predictive features are present: {prohibited}")
    if missing_sensitive:
        raise DataValidationError(f"Required sensitive columns are missing: {missing_sensitive}")
    if target_name and y.name not in (None, target_name):
        raise DataValidationError(f"Unexpected target name: {y.name}")
    for frame_name, frame in (("features", X), ("target", y.to_frame()), ("sensitive", sensitive)):
        if frame.index.has_duplicates:
            raise DataValidationError(f"{frame_name} row indices are not unique.")
        if frame.isna().any().any():
            raise DataValidationError(f"{frame_name} contains missing values.")
    numeric = X.select_dtypes(include=[np.number])
    non_numeric = sorted(set(X.columns) - set(numeric.columns))
    if non_numeric:
        raise DataValidationError(f"Predictive inputs must be numeric: {non_numeric}")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise DataValidationError("Predictive inputs contain non-finite numeric values.")
    if not pd.api.types.is_numeric_dtype(y.dtype):
        raise DataValidationError("Target labels must have a numeric dtype.")
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise DataValidationError("Target labels contain non-finite numeric values.")
    sensitive_numeric = sensitive.loc[:, list(required_sensitive)]
    if any(not pd.api.types.is_numeric_dtype(sensitive_numeric[name].dtype)
           for name in required_sensitive):
        raise DataValidationError("Sensitive attributes must have numeric dtypes.")
    if not np.isfinite(sensitive_numeric.to_numpy(dtype=float)).all():
        raise DataValidationError("Sensitive attributes contain non-finite numeric values.")
    if not set(pd.unique(y)).issubset({0, 1}) or len(pd.unique(y)) < 2:
        raise DataValidationError("Target labels must contain both binary values 0 and 1.")
    if not X.index.equals(y.index) or not X.index.equals(sensitive.index):
        raise DataValidationError(
            "Features, labels and sensitive attributes are not index-aligned."
        )
    return {
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "target_rate": float(y.mean()),
        "sensitive_columns": list(required_sensitive),
        "index_aligned": True,
    }


def validate_split_memberships(
    split_indices: Mapping[str, Sequence[Any]],
    *,
    expected_hashes: Mapping[str, str] | None = None,
    duplicate_group_ids: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Check unique membership, cross-split overlap, hashes and duplicate-group isolation."""
    required_splits = ("train", "validation", "test")
    if set(required_splits) - set(split_indices):
        raise DataValidationError("Train, validation and test memberships are all required.")
    normalized: dict[str, list[Any]] = {}
    sets: dict[str, set[str]] = {}
    for name in required_splits:
        values = list(split_indices[name])
        if not values:
            raise DataValidationError(f"{name} split membership is empty.")
        tokens = [json.dumps(_index_value(value), sort_keys=True) for value in values]
        if len(tokens) != len(set(tokens)):
            raise DataValidationError(f"{name} split contains repeated row indices.")
        normalized[name] = values
        sets[name] = set(tokens)
    for i, left in enumerate(required_splits):
        for right in required_splits[i + 1:]:
            overlap = sets[left].intersection(sets[right])
            if overlap:
                raise DataValidationError(f"Row-index overlap between {left} and {right} splits.")
    computed_hashes = {
        name: membership_sha256(values) for name, values in normalized.items()
    }
    for name, expected in (expected_hashes or {}).items():
        if name not in computed_hashes or computed_hashes[name] != expected:
            raise DataValidationError(f"{name} split membership SHA256 mismatch.")
    if duplicate_group_ids is not None:
        group_owners: dict[str, str] = {}
        for name in required_splits:
            if name not in duplicate_group_ids:
                raise DataValidationError(f"Missing duplicate group IDs for {name}.")
            groups = list(duplicate_group_ids[name])
            if len(groups) != len(normalized[name]):
                raise DataValidationError(f"Duplicate group IDs are misaligned for {name}.")
            for group in groups:
                token = str(group)
                if token in ("", "nan", "None"):
                    raise DataValidationError(f"Missing duplicate group identifier in {name}.")
                previous = group_owners.setdefault(token, name)
                if previous != name:
                    raise DataValidationError(
                        f"Duplicate feature group crosses {previous} and {name} splits."
                    )
    return {
        "split_rows": {name: len(normalized[name]) for name in required_splits},
        "membership_sha256": computed_hashes,
        "row_overlap": False,
        "duplicate_group_overlap": False if duplicate_group_ids is not None else None,
    }


def validate_split_manifest(
    manifest_path: str | Path,
    *,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate required split-manifest fields and recompute persisted membership hashes."""
    path = Path(manifest_path)
    if not path.is_file():
        raise DataValidationError(f"Split manifest not found: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError("Split manifest is not valid readable JSON.") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise DataValidationError("Split manifest has no splits mapping.")
    if (
        manifest.get("all_rows_assigned_once") is not True
        or manifest.get("split_overlap") is not False
    ):
        raise DataValidationError(
            "Split manifest does not attest complete disjoint membership."
        )
    if manifest.get("feature_group_overlap") is not False:
        raise DataValidationError(
            "Split manifest does not attest duplicate feature-group isolation."
        )
    source_hash = manifest.get("source_dataframe_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise DataValidationError("Split manifest source-data SHA256 is missing or malformed.")
    if expected_source_sha256 and source_hash != expected_source_sha256:
        raise DataValidationError("Split manifest source-data SHA256 mismatch.")
    indices: dict[str, list[Any]] = {}
    hashes: dict[str, str] = {}
    for name in ("train", "validation", "test"):
        split = manifest["splits"].get(name)
        if not isinstance(split, dict) or not isinstance(split.get("source_row_indices"), list):
            raise DataValidationError(f"Split manifest lacks source row indices for {name}.")
        indices[name] = split["source_row_indices"]
        if int(split.get("row_count", -1)) != len(indices[name]):
            raise DataValidationError(f"{name} split row_count does not match its row indices.")
        hashes[name] = str(split.get("membership_sha256", ""))
    result = validate_split_memberships(indices, expected_hashes=hashes)
    result["source_dataframe_sha256"] = source_hash
    return result


def validate_artifact_integrity(
    artifact_path: str | Path,
    manifest_path: str | Path,
    *,
    artifact_hash_key: str = "artifact_sha256",
    expected_manifest_sha256: str | None = None,
) -> dict[str, str]:
    """Verify the serialized model and optionally pin the manifest file itself."""
    artifact, manifest = Path(artifact_path), Path(manifest_path)
    if not artifact.is_file() or not manifest.is_file():
        raise DataValidationError("Model artifact or manifest file is missing.")
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError("Model manifest is not valid readable JSON.") from error
    expected = metadata.get(artifact_hash_key)
    if not isinstance(expected, str) or len(expected) != 64:
        raise DataValidationError("Model manifest has no valid artifact SHA256.")
    actual = _file_sha256(artifact)
    if actual != expected:
        raise DataValidationError("Model artifact SHA256 does not match its manifest.")
    manifest_hash = _file_sha256(manifest)
    if expected_manifest_sha256 and manifest_hash != expected_manifest_sha256:
        raise DataValidationError("Model manifest SHA256 does not match the expected value.")
    return {"artifact_sha256": actual, "manifest_sha256": manifest_hash}



def validate_split_indices_file(
    manifest_path: str | Path,
    indices_path: str | Path,
    *,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate persisted row membership and duplicate-group IDs against the split manifest.

    The expected CSV contract is source_row_index, split and duplicate_group_id.
    This function reads only persisted membership metadata, not feature, target
    or model-prediction data.
    """
    manifest_result = validate_split_manifest(
        manifest_path, expected_source_sha256=expected_source_sha256
    )
    path = Path(indices_path)
    if not path.is_file():
        raise DataValidationError(f"Split indices file not found: {path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataValidationError("Split indices file cannot be read as CSV.") from error
    required_columns = {"source_row_index", "split", "duplicate_group_id"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise DataValidationError(f"Split indices file is missing columns: {missing}")
    if frame.empty or frame[list(required_columns)].isna().any().any():
        raise DataValidationError("Split indices file is empty or contains missing values.")
    if not set(frame["split"].astype(str)).issubset({"train", "validation", "test"}):
        raise DataValidationError("Split indices file contains an unknown split name.")
    if frame["source_row_index"].duplicated().any():
        raise DataValidationError("Persisted split indices contain duplicate row identifiers.")
    split_indices: dict[str, list[Any]] = {}
    group_ids: dict[str, list[Any]] = {}
    for name in ("train", "validation", "test"):
        rows = frame.loc[frame["split"].astype(str) == name]
        split_indices[name] = rows["source_row_index"].tolist()
        group_ids[name] = rows["duplicate_group_id"].tolist()
    computed = validate_split_memberships(
        split_indices,
        expected_hashes=manifest_result["membership_sha256"],
        duplicate_group_ids=group_ids,
    )
    for name in ("train", "validation", "test"):
        expected_rows = manifest_result["split_rows"][name]
        if computed["split_rows"][name] != expected_rows:
            raise DataValidationError(
                f"{name} split indices row count does not match the split manifest."
            )
    return {
        **computed,
        "source_dataframe_sha256": manifest_result.get("source_dataframe_sha256"),
        "indices_file_sha256": _file_sha256(path),
    }



def _row_key_membership_sha256(row_keys: Sequence[Any]) -> str:
    """Hash sorted, newline-separated row keys as declared by the sidecar manifest."""
    values = [str(value) for value in row_keys]
    if any(not value.strip() for value in values) or len(values) != len(set(values)):
        raise DataValidationError("Row keys must be non-empty and unique.")
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def validate_sidecar_directory(
    sidecar_dir: str | Path,
    *,
    expected_features: Sequence[str] = DEFAULT_MODEL_FEATURES,
    expected_dataset_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify train/validation sidecar bytes, row-key alignment and feature integrity.

    Only the eight train/validation sidecar CSVs are read. No final-test features,
    labels, sensitive attributes or duplicate-group identifiers are loaded here.
    """
    root = Path(sidecar_dir)
    manifest_path = root / "validation_sidecar_manifest.json"
    if not manifest_path.is_file():
        raise DataValidationError("Validation sidecar manifest is missing.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError("Validation sidecar manifest is not valid JSON.") from error

    dataset_hash = manifest.get("source_dataset_sha256")
    if not isinstance(dataset_hash, str) or len(dataset_hash) != 64:
        raise DataValidationError("Sidecar source dataset SHA256 is missing or malformed.")
    if expected_dataset_sha256 and dataset_hash != expected_dataset_sha256:
        raise DataValidationError("Sidecar source dataset SHA256 does not match pinned provenance.")

    feature_names = list(expected_features)
    schema = manifest.get("feature_schema", {})
    if schema.get("column_count") != len(feature_names):
        raise DataValidationError("Sidecar feature count differs from the canonical model schema.")
    if schema.get("columns_in_order") != feature_names:
        raise DataValidationError("Sidecar feature order differs from the canonical model schema.")
    if schema.get("sensitive_columns_excluded") != ["SEX", "MARRIAGE"]:
        raise DataValidationError("Sidecar sensitive-column exclusion declaration is invalid.")

    boundary = manifest.get("security_boundary", {})
    required_boundary = {
        "test_data_exported": False,
        "test_rows_written": False,
        "test_features_written": False,
        "test_labels_written": False,
        "test_sensitive_attributes_written": False,
        "test_duplicate_group_ids_written": False,
    }
    for field, expected in required_boundary.items():
        if boundary.get(field) is not expected:
            raise DataValidationError(f"Sidecar boundary attestation {field} is not false.")
    if set(boundary.get("exported_splits", [])) != {"train", "validation"}:
        raise DataValidationError("Sidecar must export only train and validation partitions.")

    expected_files = {
        f"{split}_{suffix}.csv"
        for split in ("train", "validation")
        for suffix in ("features", "labels", "sensitive_attributes", "duplicate_groups")
    }
    file_records = manifest.get("files", {})
    if set(file_records) != expected_files:
        raise DataValidationError("Sidecar manifest file inventory is incomplete or unexpected.")
    loaded: dict[str, dict[str, pd.DataFrame]] = {}
    checksums: dict[str, str] = {}

    for split in ("train", "validation"):
        loaded[split] = {}
        partition = manifest.get("partitions", {}).get(split, {})
        if not isinstance(partition, dict):
            raise DataValidationError(f"Sidecar partition metadata is missing for {split}.")
        expected_count = int(partition.get("row_count", -1))
        if expected_count <= 0 or int(partition.get("unique_row_key_count", -1)) != expected_count:
            raise DataValidationError(f"Sidecar row counts are invalid for {split}.")

        expected_columns = {
            "features": ["row_key", *feature_names],
            "labels": ["row_key", "target"],
            "sensitive_attributes": ["row_key", "SEX", "MARRIAGE"],
            "duplicate_groups": ["row_key", "duplicate_group_id"],
        }
        key_sets: dict[str, set[str]] = {}
        for suffix, columns in expected_columns.items():
            name = f"{split}_{suffix}.csv"
            path = root / name
            record = file_records[name]
            if record.get("path") != name:
                raise DataValidationError(f"Sidecar manifest path mismatch for {name}.")
            if not path.is_file():
                raise DataValidationError(f"Sidecar file is missing: {name}.")
            actual_hash = _file_sha256(path)
            if actual_hash != record.get("sha256"):
                raise DataValidationError(f"Sidecar SHA256 mismatch for {name}.")
            try:
                frame = pd.read_csv(path)
            except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
                raise DataValidationError(f"Sidecar CSV cannot be read: {name}.") from error
            if frame.columns.tolist() != columns or record.get("columns") != columns:
                raise DataValidationError(f"Sidecar columns/order mismatch for {name}.")
            if len(frame) != expected_count or int(record.get("row_count", -1)) != expected_count:
                raise DataValidationError(f"Sidecar row count mismatch for {name}.")
            if frame["row_key"].isna().any() or frame["row_key"].duplicated().any():
                raise DataValidationError(f"Sidecar row keys are missing or duplicated in {name}.")
            keys = frame["row_key"].astype(str)
            if not record.get("unique_row_keys"):
                raise DataValidationError(
                    f"Sidecar manifest does not attest unique keys in {name}."
                )
            key_sets[suffix] = set(keys)
            loaded[split][suffix] = frame
            checksums[name] = actual_hash

        reference_keys = key_sets["features"]
        if any(values != reference_keys for values in key_sets.values()):
            raise DataValidationError(f"Sidecar row keys are not aligned within {split}.")
        key_hash = _row_key_membership_sha256(key_sets["features"])
        if key_hash != partition.get("row_key_membership_sha256"):
            raise DataValidationError(f"{split} sidecar row-key membership SHA256 mismatch.")
        if partition.get("feature_columns") != feature_names:
            raise DataValidationError(f"{split} partition feature declaration is invalid.")
        if partition.get("sensitive_columns") != ["SEX", "MARRIAGE"]:
            raise DataValidationError(f"{split} partition sensitive-column declaration is invalid.")
        if partition.get("duplicate_group_ids_aligned_by_row_key") is not True:
            raise DataValidationError(f"{split} duplicate-group alignment is not attested.")

        feature_frame = loaded[split]["features"].set_index("row_key")
        label_series = loaded[split]["labels"].set_index("row_key")["target"]
        sensitive_frame = loaded[split]["sensitive_attributes"].set_index("row_key")
        for feature in feature_names:
            if not pd.api.types.is_numeric_dtype(feature_frame[feature]):
                raise DataValidationError(
                    f"{split} predictive feature {feature} is not numeric."
                )
        if (feature_frame["LIMIT_BAL"] <= 0).any():
            raise DataValidationError(
                f"{split} LIMIT_BAL contains non-positive credit limits."
            )
        education = feature_frame["EDUCATION"]
        if (
            not education.mod(1).eq(0).all()
            or not education.isin({1, 2, 3, 4}).all()
        ):
            raise DataValidationError(
                f"{split} EDUCATION contains non-integer or undocumented model codes."
            )
        age = feature_frame["AGE"]
        if (
            not age.mod(1).eq(0).all()
            or not age.between(18, 100).all()
        ):
            raise DataValidationError(
                f"{split} AGE contains non-integer or out-of-range values."
            )
        for feature in (
            "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
        ):
            values = feature_frame[feature]
            if (
                not values.mod(1).eq(0).all()
                or not values.between(-2, 9).all()
            ):
                raise DataValidationError(
                    f"{split} {feature} contains non-integer or undocumented codes."
                )
        # BILL_AMT and PAY_AMT are allowed to be negative; only numeric/finite
        # and missingness checks apply because no universal lower bound is registered.
        validate_model_inputs(
            feature_frame,
            label_series,
            sensitive_frame,
            required_features=feature_names,
            target_name="",
        )
        groups = loaded[split]["duplicate_groups"]
        group_values = groups["duplicate_group_id"].astype(str).str.strip()
        if groups["duplicate_group_id"].isna().any() or group_values.eq("").any():
            raise DataValidationError(
                f"{split} duplicate-group identifiers are missing."
            )

        # Duplicate-group metadata must still identify rows with identical model
        # features, not merely have matching row counts and disjoint split IDs.
        group_frame = loaded[split]["features"].merge(
            loaded[split]["duplicate_groups"], on="row_key", validate="one_to_one"
        )
        for _, group_rows in group_frame.groupby("duplicate_group_id", sort=False):
            if len(group_rows) > 1 and len(group_rows[feature_names].drop_duplicates()) != 1:
                raise DataValidationError(
                    f"{split} duplicate group contains different model feature rows."
                )
        sensitive_values = loaded[split]["sensitive_attributes"]
        if not set(sensitive_values["SEX"].dropna().unique()).issubset({1, 2}):
            raise DataValidationError(f"{split} SEX values are outside the registered 1/2 domain.")
        if not set(sensitive_values["MARRIAGE"].dropna().unique()).issubset({1, 2, 3}):
            raise DataValidationError(
                f"{split} MARRIAGE values are outside the registered 1/2/3 domain."
            )

    train_keys = set(loaded["train"]["features"]["row_key"].astype(str))
    validation_keys = set(loaded["validation"]["features"]["row_key"].astype(str))
    if train_keys.intersection(validation_keys):
        raise DataValidationError("Train and validation row keys overlap.")
    train_groups = set(loaded["train"]["duplicate_groups"]["duplicate_group_id"].astype(str))
    validation_groups = set(
        loaded["validation"]["duplicate_groups"]["duplicate_group_id"].astype(str)
    )
    if train_groups.intersection(validation_groups):
        raise DataValidationError("A duplicate feature group crosses train and validation.")

    alignment = manifest.get("alignment_checks", {})
    for field in (
        "features_labels_sensitive_attributes_groups_aligned_by_row_key",
        "row_keys_unique_within_each_partition",
        "duplicate_group_ids_aligned_by_row_key",
    ):
        if alignment.get(field) is not True:
            raise DataValidationError(f"Sidecar alignment attestation {field} is not true.")

    return {
        "source_dataset_sha256": dataset_hash,
        "source_revision": manifest.get("source_revision"),
        "feature_names": feature_names,
        "partitions": {
            split: {
                "rows": len(loaded[split]["features"]),
                "unique_row_keys": len(loaded[split]["features"]),
                "row_key_membership_sha256": (
                    manifest["partitions"][split]["row_key_membership_sha256"]
                ),
                "source_index_membership_sha256": (
                    manifest["partitions"][split]["source_index_membership_sha256"]
                ),
                "duplicate_group_count": int(
                    loaded[split]["duplicate_groups"]["duplicate_group_id"].nunique()
                ),
            }
            for split in ("train", "validation")
        },
        "files": checksums,
        "train_validation_row_overlap": False,
        "train_validation_duplicate_group_overlap": False,
        "final_test_rows_loaded": False,
    }
