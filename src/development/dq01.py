"""Training-only evidence for the larger repeated-feature groups (DQ-01)."""

from __future__ import annotations

import json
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


def _require_training_alignment(
    splits: Any,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Read and validate training objects only; this function has no test access."""
    features = splits.X_train
    labels = splits.y_train
    sensitive = splits.sensitive_train
    row_keys = splits.row_keys_train
    group_ids = splits.duplicate_group_ids_train

    if tuple(features.columns) != MODEL_FEATURE_COLUMNS:
        raise ValueError("Training feature columns do not match the canonical order.")
    validate_model_input(features)
    validate_target(labels)
    validate_sensitive_attributes(sensitive)
    for name, values in (
        ("labels", labels),
        ("sensitive attributes", sensitive),
        ("row keys", row_keys),
        ("duplicate-group IDs", group_ids),
    ):
        if not values.index.equals(features.index):
            raise ValueError(f"Training {name} are not aligned with features.")
        if len(values) != len(features):
            raise ValueError(f"Training {name} have missing or extra rows.")
    if row_keys.isna().any() or not row_keys.is_unique:
        raise ValueError("Training row keys must be present and unique.")
    if group_ids.isna().any():
        raise ValueError("Training duplicate-group IDs must be present.")
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Training target must contain only binary values 0 and 1.")
    return features, labels, sensitive, row_keys, group_ids


def build_dq01_training_evidence(splits: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Profile train-only duplicate groups of size three or greater."""
    features, labels, sensitive, row_keys, group_ids = _require_training_alignment(splits)
    group_sizes = group_ids.value_counts().sort_index()
    large_ids = sorted(group_sizes[group_sizes >= 3].index.astype(str).tolist())

    records = []
    for group_id in large_ids:
        member_mask = group_ids.astype(str).eq(group_id)
        member_index = group_ids.index[member_mask]
        group_features = features.loc[member_index]
        if len(group_features.drop_duplicates()) != 1:
            raise ValueError(
                f"Duplicate-group ID {group_id} maps to non-identical feature rows."
            )
        target_counts = labels.loc[member_index].value_counts()
        sex_counts = sensitive.loc[member_index, "SEX"].value_counts().sort_index()
        marriage_counts = (
            sensitive.loc[member_index, "MARRIAGE"].value_counts().sort_index()
        )
        record = {
            "duplicate_group_id": group_id,
            "group_size": int(len(member_index)),
            "non_default_count": int(target_counts.get(0, 0)),
            "default_count": int(target_counts.get(1, 0)),
            "default_rate": float(labels.loc[member_index].mean()),
            "has_conflicting_labels": bool(len(target_counts) > 1),
            "row_keys": json.dumps(
                sorted(row_keys.loc[member_index].astype(str).tolist())
            ),
            "sex_counts": json.dumps(
                {str(int(key)): int(value) for key, value in sex_counts.items()},
                sort_keys=True,
            ),
            "marriage_counts": json.dumps(
                {str(int(key)): int(value) for key, value in marriage_counts.items()},
                sort_keys=True,
            ),
        }
        record.update(group_features.iloc[0].to_dict())
        records.append(record)

    columns = [
        "duplicate_group_id",
        "group_size",
        "non_default_count",
        "default_count",
        "default_rate",
        "has_conflicting_labels",
        "row_keys",
        "sex_counts",
        "marriage_counts",
        *MODEL_FEATURE_COLUMNS,
    ]
    profiles = pd.DataFrame(records, columns=columns)

    selected_rows = int(profiles["group_size"].sum()) if not profiles.empty else 0
    selected_defaults = (
        int(profiles["default_count"].sum()) if not profiles.empty else 0
    )
    selected_non_defaults = (
        int(profiles["non_default_count"].sum()) if not profiles.empty else 0
    )
    train_defaults = int((labels == 1).sum())
    train_default_rate = float(labels.mean())
    selected_default_rate = (
        selected_defaults / selected_rows if selected_rows else 0.0
    )

    size_distribution = {
        str(int(size)): int(count)
        for size, count in profiles["group_size"].value_counts().sort_index().items()
    } if not profiles.empty else {}
    conflicting_groups = (
        int(profiles["has_conflicting_labels"].sum()) if not profiles.empty else 0
    )
    conflicting_rows = (
        int(
            profiles.loc[
                profiles["has_conflicting_labels"], "group_size"
            ].sum()
        )
        if not profiles.empty
        else 0
    )

    feature_profiles: dict[str, Any] = {}
    if not profiles.empty:
        for column in MODEL_FEATURE_COLUMNS:
            values = profiles[column]
            feature_profiles[column] = {
                "unique_group_profiles": int(values.nunique(dropna=False)),
                "minimum": float(values.min()),
                "median": float(values.median()),
                "maximum": float(values.max()),
            }

    selected_sensitive = sensitive.loc[
        group_ids.index[group_ids.astype(str).isin(large_ids)]
    ]
    sensitive_distribution = {}
    for column in SENSITIVE_COLUMNS:
        counts = selected_sensitive[column].value_counts().sort_index()
        sensitive_distribution[column] = {
            str(int(value)): {
                "count": int(count),
                "proportion": float(count / selected_rows) if selected_rows else 0.0,
            }
            for value, count in counts.items()
        }

    summary = {
        "analysis_scope": "training partition only",
        "selection_rule": "processed-feature duplicate group size >= 3",
        "feature_identity": (
            "All 21 canonical model-feature columns; ID, target, SEX and MARRIAGE "
            "are excluded from the duplicate-group key."
        ),
        "training_row_count": int(len(features)),
        "training_default_count": train_defaults,
        "training_default_rate": train_default_rate,
        "large_group_count": int(len(profiles)),
        "large_group_row_count": selected_rows,
        "large_group_share_of_training_rows": (
            selected_rows / len(features) if len(features) else 0.0
        ),
        "group_size_distribution": size_distribution,
        "target_composition": {
            "non_default_count": selected_non_defaults,
            "default_count": selected_defaults,
            "default_rate": selected_default_rate,
            "difference_from_training_default_rate_percentage_points": (
                selected_default_rate - train_default_rate
            ) * 100,
        },
        "conflicting_label_groups": conflicting_groups,
        "rows_in_conflicting_label_groups": conflicting_rows,
        "sensitive_attribute_composition": sensitive_distribution,
        "feature_profile_by_unique_group": feature_profiles,
        "test_data_used": False,
    }
    return profiles, summary


def export_dq01_training_evidence(
    splits: Any,
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Persist a per-group training-only CSV and its machine-readable summary."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    profiles, summary = build_dq01_training_evidence(splits)

    profile_path = destination / "dq01_large_training_groups.csv"
    summary_path = destination / "dq01_training_group_summary.json"
    for path, content in (
        (
            profile_path,
            profiles.to_csv(index=False, lineterminator="\n"),
        ),
        (
            summary_path,
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        ),
    ):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return profile_path, summary_path
