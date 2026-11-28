"""Input-quality and missingness stress checks for independent validation."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections import Counter
from typing import Any, Sequence

import numpy as np
import pandas as pd

from common.data_schemas import MODEL_FEATURE_COLUMNS

FEATURE_COLUMNS = tuple(MODEL_FEATURE_COLUMNS)
REPAYMENT_COLUMNS = tuple(f"PAY_{month}" for month in range(1, 7))
INTEGER_COLUMNS = frozenset(("EDUCATION", "AGE", *REPAYMENT_COLUMNS))
ISSUE_TYPES = (
    "null",
    "nan",
    "positive_infinity",
    "negative_infinity",
    "non_numeric",
    "non_integer",
    "out_of_range",
)


def _classify(value: Any) -> tuple[str | None, float | None]:
    if value is None or value is pd.NA or value is pd.NaT:
        return "null", None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return "non_numeric", None
    number = float(value)
    if math.isnan(number):
        return "nan", None
    if math.isinf(number):
        return ("positive_infinity" if number > 0 else "negative_infinity"), None
    return None, number


def _out_of_range(feature: str, value: float) -> bool:
    if feature == "LIMIT_BAL":
        return value <= 0
    if feature == "EDUCATION":
        return value not in (1, 2, 3, 4)
    if feature == "AGE":
        return not 18 <= value <= 100
    if feature in REPAYMENT_COLUMNS:
        return not -2 <= value <= 9
    return False


def assess_input_quality(features: pd.DataFrame) -> dict[str, Any]:
    """Count invalid cells and rejected rows; never coerce or impute inputs."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    rows = len(features)
    columns = [str(column) for column in features.columns]
    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    missing = [name for name in FEATURE_COLUMNS if name not in columns]
    unexpected = [name for name in columns if name not in FEATURE_COLUMNS]
    order_ok = columns == list(FEATURE_COLUMNS)
    schema_ok = not (duplicates or missing or unexpected) and order_ok

    row_issues = {position: set() for position in range(rows)}
    issue_positions = {name: set() for name in ISSUE_TYPES}
    per_feature: dict[str, dict[str, Any]] = {}
    if not schema_ok:
        for reasons in row_issues.values():
            reasons.add("schema_drift")

    for feature in FEATURE_COLUMNS:
        counts = Counter({name: 0 for name in ISSUE_TYPES})
        affected = set()
        if feature not in columns or feature in duplicates:
            per_feature[feature] = {
                **{name: 0 for name in ISSUE_TYPES},
                "affected_rows": rows if feature not in columns else 0,
                "invalid_cells": 0,
            }
            continue
        for position, value in enumerate(features[feature].tolist()):
            issue, number = _classify(value)
            reasons = []
            if issue:
                reasons.append(issue)
            elif number is not None:
                if feature in INTEGER_COLUMNS and not number.is_integer():
                    reasons.append("non_integer")
                if _out_of_range(feature, number):
                    reasons.append("out_of_range")
            if reasons:
                affected.add(position)
                row_issues[position].update(reasons)
                for reason in reasons:
                    counts[reason] += 1
                    issue_positions[reason].add(position)
        per_feature[feature] = {
            **{name: int(counts[name]) for name in ISSUE_TYPES},
            "affected_rows": len(affected),
            "invalid_cells": int(sum(counts.values())),
        }

    rejected = {position for position, reasons in row_issues.items() if reasons}
    reject_count = len(rejected)
    issue_rows = {name: len(values) for name, values in issue_positions.items()}
    if not schema_ok:
        issue_rows["schema_drift"] = rows
    reason_counts = Counter(
        reason for reasons in row_issues.values() for reason in reasons
    )
    return {
        "row_count": rows,
        "accepted_rows": rows - reject_count,
        "rejected_rows": reject_count,
        "rejection_rate_percent": round(reject_count / rows * 100, 6) if rows else 0.0,
        "schema": {
            "valid": schema_ok,
            "expected_columns": list(FEATURE_COLUMNS),
            "actual_columns": columns,
            "missing_columns": missing,
            "unexpected_columns": unexpected,
            "duplicate_columns": duplicates,
            "column_order_matches": order_ok,
        },
        "issue_row_counts": issue_rows,
        "rejected_by_reason": dict(sorted(reason_counts.items())),
        "per_feature": per_feature,
    }


def assess_duplicate_group_preservation(
    baseline_row_keys: Sequence[str],
    baseline_group_ids: Sequence[str],
    scenario_row_keys: Sequence[str],
    scenario_group_ids: Sequence[str],
) -> dict[str, Any]:
    """Check immutable row/group lineage without re-hashing corrupted features."""
    before_keys = [str(value) for value in baseline_row_keys]
    after_keys = [str(value) for value in scenario_row_keys]
    before_ids = [str(value) for value in baseline_group_ids]
    after_ids = [str(value) for value in scenario_group_ids]
    aligned = len(before_keys) == len(before_ids) and len(after_keys) == len(after_ids)
    unique = len(set(before_keys)) == len(before_keys) and len(set(after_keys)) == len(after_keys)
    before = dict(zip(before_keys, before_ids, strict=True)) if aligned else {}
    after = dict(zip(after_keys, after_ids, strict=True)) if aligned else {}
    missing = set(before) - set(after)
    extra = set(after) - set(before)
    reassigned = {key for key in set(before) & set(after) if before[key] != after[key]}
    before_counts, after_counts = Counter(before.values()), Counter(after.values())
    return {
        "preserved": bool(aligned and unique and not missing and not extra and not reassigned
                          and before_counts == after_counts),
        "lineage_metadata_carried_forward": True,
        "recomputed_from_mutated_features": False,
        "row_count_before": len(before_keys),
        "row_count_after": len(after_keys),
        "duplicate_group_count_before": len(before_counts),
        "repeated_group_count_before": sum(count > 1 for count in before_counts.values()),
        "rows_in_repeated_groups_before": sum(
            count for count in before_counts.values() if count > 1
        ),
        "missing_row_count": len(missing),
        "extra_row_count": len(extra),
        "reassigned_group_row_count": len(reassigned),
    }


def _digest(values: Sequence[Any]) -> str:
    payload = json.dumps(list(values), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_synthetic_validation_data(
    row_count: int = 600,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a deterministic synthetic 21-feature frame with repeated feature pairs."""
    if row_count < 20:
        raise ValueError("row_count must be at least 20")
    pairs = min(100, max(1, row_count // 6))
    offset = int(seed) % 97
    records: list[dict[str, int | float]] = []
    for index in range(row_count - pairs):
        value = index + offset
        row: dict[str, int | float] = {
            "LIMIT_BAL": float(10_000 + value % 100 * 1_000),
            "EDUCATION": 1 + value % 4,
            "AGE": 18 + value % 65,
        }
        for month in range(1, 7):
            row[f"PAY_{month}"] = -2 + (value + month * 3) % 12
            row[f"BILL_AMT{month}"] = float((value * 137 * month) % 200_000 - 10_000)
            row[f"PAY_AMT{month}"] = float((value * 29 * month) % 50_000 - 500)
        records.append(row)
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    frame = pd.concat([frame, frame.iloc[:pairs].copy()], ignore_index=True).iloc[:row_count]
    frame = frame.reset_index(drop=True)
    row_keys = [f"synthetic-validation-{i + 1:06d}" for i in range(row_count)]
    group_ids = [_digest([float(v) if isinstance(v, numbers.Real) else v for v in row])
                 for row in frame.itertuples(index=False, name=None)]
    return frame.loc[:, list(FEATURE_COLUMNS)], row_keys, group_ids
