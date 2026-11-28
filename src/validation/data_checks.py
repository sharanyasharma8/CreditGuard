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
