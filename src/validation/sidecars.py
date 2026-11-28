"""Independent validation contract for row-keyed train/validation sidecars.

This module validates persisted inputs only. It does not recreate preprocessing,
read model-training objects or import the development package.
"""
from __future__ import annotations

import hashlib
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
    if group_ids.isna().any():
        raise SidecarValidationError("Duplicate-group sidecar contains missing group IDs.")
    if group_ids.astype(str).str.strip().eq("").any():
        raise SidecarValidationError("Duplicate-group IDs must not be blank.")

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
