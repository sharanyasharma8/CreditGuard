"""Export row-keyed train/validation inputs for independent assessment.

Test partitions are deliberately absent from this module's export contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from common.data_schemas import (
    MODEL_FEATURE_COLUMNS,
    SENSITIVE_COLUMNS,
    validate_model_input,
    validate_sensitive_attributes,
    validate_target,
)

PARTITIONS = {
    "train": (
        "X_train",
        "y_train",
        "sensitive_train",
        "row_keys_train",
        "duplicate_group_ids_train",
    ),
    "validation": (
        "X_validation",
        "y_validation",
        "sensitive_validation",
        "row_keys_validation",
        "duplicate_group_ids_validation",
    ),
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _membership_hash(keys: pd.Series) -> str:
    payload = "\n".join(sorted(keys.astype(str).tolist())).encode("utf-8")
    return _sha256_bytes(payload)


def _source_revision(value: str | None) -> str:
    if value:
        return value
    if os.environ.get("CREDITGUARD_SOURCE_REVISION"):
        return os.environ["CREDITGUARD_SOURCE_REVISION"]
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_project_root(),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _load_dataset_hash(splits: Any) -> str:
    path = splits.split_manifest_path
    if path is None or not Path(path).is_file():
        raise ValueError(
            "A persisted split manifest is required to identify the source dataset."
        )
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        value = manifest["source_dataframe_sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("The split manifest has no valid dataset SHA256.") from error
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("The source dataset SHA256 must be a 64-character hex digest.")
    return value


def _validate_partition(
    splits: Any,
    name: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Validate and construct keyed artifacts from one permitted partition."""
    if name not in PARTITIONS:
        raise ValueError(f"Unsupported export partition: {name!r}.")
    (
        feature_attr,
        label_attr,
        sensitive_attr,
        key_attr,
        group_attr,
    ) = PARTITIONS[name]
    features = getattr(splits, feature_attr)
    labels = getattr(splits, label_attr)
    sensitive = getattr(splits, sensitive_attr)
    row_keys = getattr(splits, key_attr)
    group_ids = getattr(splits, group_attr)

    if not isinstance(features, pd.DataFrame):
        raise ValueError(f"{name} features must be a DataFrame.")
    if tuple(features.columns) != MODEL_FEATURE_COLUMNS:
        raise ValueError(
            f"{name} feature columns must match the canonical 21-column order."
        )
    validate_model_input(features)

    aligned = {
        "row keys": row_keys,
        "labels": labels,
        "sensitive attributes": sensitive,
        "duplicate-group IDs": group_ids,
    }
    for field, values in aligned.items():
        if not values.index.equals(features.index):
            raise ValueError(f"{name} {field} are misaligned with feature rows.")
        if len(values) != len(features):
            raise ValueError(f"{name} {field} have missing or extra rows.")

    if not isinstance(row_keys, pd.Series) or row_keys.isna().any():
        raise ValueError(f"{name} row keys must be a non-null Series.")
    if not row_keys.is_unique:
        raise ValueError(f"{name} row keys must be unique.")
    if not row_keys.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError(f"{name} row keys must be non-empty strings.")

    if not isinstance(labels, pd.Series):
        raise ValueError(f"{name} labels must be a Series.")
    validate_target(labels)
    if labels.isna().any():
        raise ValueError(f"{name} labels contain missing values.")

    if not isinstance(sensitive, pd.DataFrame):
        raise ValueError(f"{name} sensitive attributes must be a DataFrame.")
    if tuple(sensitive.columns) != SENSITIVE_COLUMNS:
        raise ValueError(
            f"{name} sensitive attributes must contain SEX and MARRIAGE only."
        )
    validate_sensitive_attributes(sensitive)

    if not isinstance(group_ids, pd.Series) or group_ids.isna().any():
        raise ValueError(f"{name} duplicate-group IDs must be a non-null Series.")
    if not group_ids.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError(f"{name} duplicate-group IDs must be non-empty strings.")

    # Verify group IDs are consistent with feature identity in both directions.
    feature_to_group: dict[tuple[Any, ...], str] = {}
    group_to_feature: dict[str, tuple[Any, ...]] = {}
    for values, group_value in zip(
        features.itertuples(index=False, name=None), group_ids.tolist(), strict=True
    ):
        feature_key = tuple(values)
        group_key = str(group_value)
        if (
            feature_key in feature_to_group
            and feature_to_group[feature_key] != group_key
        ):
            raise ValueError(
                f"{name} identical feature rows have mismatched duplicate-group IDs."
            )
        if (
            group_key in group_to_feature
            and group_to_feature[group_key] != feature_key
        ):
            raise ValueError(
                f"{name} duplicate-group ID is assigned to different feature rows."
            )
        feature_to_group[feature_key] = group_key
        group_to_feature[group_key] = feature_key

    keys = row_keys.rename("row_key")
    sort_order = keys.sort_values(kind="stable").index
    keyed_features = features.loc[sort_order].copy()
    keyed_features.insert(0, "row_key", keys.loc[sort_order].to_numpy())
    keyed_labels = pd.DataFrame(
        {
            "row_key": keys.loc[sort_order].to_numpy(),
            "target": labels.loc[sort_order].to_numpy(),
        }
    )
    keyed_sensitive = sensitive.loc[sort_order].copy()
    keyed_sensitive.insert(0, "row_key", keys.loc[sort_order].to_numpy())
    keyed_groups = pd.DataFrame(
        {
            "row_key": keys.loc[sort_order].to_numpy(),
            "duplicate_group_id": group_ids.loc[sort_order].to_numpy(),
        }
    )

    outputs = {
        f"{name}_features.csv": keyed_features.reset_index(drop=True),
        f"{name}_labels.csv": keyed_labels,
        f"{name}_sensitive_attributes.csv": keyed_sensitive.reset_index(drop=True),
        f"{name}_duplicate_groups.csv": keyed_groups,
    }
    metadata = {
        "row_count": int(len(features)),
        "unique_row_key_count": int(keys.nunique()),
        "row_key_membership_sha256": _membership_hash(keys),
        "source_index_membership_sha256": splits.hashes.get(name),
        "feature_columns": list(MODEL_FEATURE_COLUMNS),
        "sensitive_columns": list(SENSITIVE_COLUMNS),
        "duplicate_group_ids_aligned_by_row_key": True,
    }
    if metadata["unique_row_key_count"] != metadata["row_count"]:
        raise ValueError(f"{name} row-key uniqueness check failed.")
    if not metadata["source_index_membership_sha256"]:
        raise ValueError(f"{name} split membership hash is missing.")
    return outputs, metadata


def export_training_validation_sidecars(
    splits: Any,
    output_dir: Path | str | None = None,
    *,
    source_revision: str | None = None,
) -> Path:
    """Write only train and validation features/labels/sensitive/group sidecars.

    Returns the path to validation_sidecar_manifest.json.
    """
    destination = Path(output_dir) if output_dir is not None else (
        _project_root() / "data" / "processed" / "validation_sidecars"
    )
    if not destination.is_absolute():
        destination = _project_root() / destination
    destination.mkdir(parents=True, exist_ok=True)

    dataset_sha256 = _load_dataset_hash(splits)
    artifacts: dict[str, pd.DataFrame] = {}
    partition_metadata: dict[str, Any] = {}
    for partition in ("train", "validation"):
        frames, metadata = _validate_partition(splits, partition)
        artifacts.update(frames)
        partition_metadata[partition] = metadata

    file_metadata: dict[str, Any] = {}
    for filename, frame in artifacts.items():
        payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        temporary = destination / f"{filename}.tmp"
        temporary.write_bytes(payload)
        temporary.replace(destination / filename)
        file_metadata[filename] = {
            "path": filename,
            "sha256": _sha256_bytes(payload),
            "row_count": int(len(frame)),
            "columns": [str(column) for column in frame.columns],
            "key_column": "row_key",
            "unique_row_keys": bool(frame["row_key"].is_unique),
        }

    manifest = {
        "manifest_version": 1,
        "purpose": (
            "Row-keyed training and validation inputs for independent fairness, "
            "challenge and feature-dependent explainability assessment."
        ),
        "source_revision": _source_revision(source_revision),
        "source_dataset_sha256": dataset_sha256,
        "feature_schema": {
            "column_count": len(MODEL_FEATURE_COLUMNS),
            "columns_in_order": list(MODEL_FEATURE_COLUMNS),
            "sensitive_columns_excluded": list(SENSITIVE_COLUMNS),
        },
        "partitions": partition_metadata,
        "files": file_metadata,
        "alignment_checks": {
            "features_labels_sensitive_attributes_groups_aligned_by_row_key": True,
            "row_keys_unique_within_each_partition": True,
            "duplicate_group_ids_aligned_by_row_key": True,
        },
        "security_boundary": {
            "exported_splits": ["train", "validation"],
            "test_data_exported": False,
            "test_rows_written": False,
            "test_features_written": False,
            "test_labels_written": False,
            "test_sensitive_attributes_written": False,
            "test_duplicate_group_ids_written": False,
        },
    }
    manifest_path = destination / "validation_sidecar_manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest_path
