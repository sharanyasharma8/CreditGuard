"""Tests for rounding subgroup report intervals from saved bootstrap evidence."""

from __future__ import annotations

import csv

from scripts.normalize_subgroup_report_rounding import (
    _interval_from_evidence,
    normalize_report,
)


def test_age_false_positive_interval_uses_saved_duplicate_group_bounds() -> None:
    rows = [
        {
            "attribute": "AGE_BAND",
            "metric": "false_positive_rate",
            "threshold": "0.15",
            "model_or_difference": "delta_gap",
            "ci_lower": "0.05400111143746755",
            "ci_upper": "0.1774815394571717",
            "valid_resamples": "1000",
            "invalid_resamples": "0",
            "attempted_resamples": "1000",
            "confidence_level": "0.95",
            "sampling_unit": "duplicate_group_id",
        }
    ]
    assert _interval_from_evidence(
        rows,
        attribute="AGE_BAND",
        metric="false_positive_rate",
        threshold="0.15",
    ) == "5.4 to 17.7 pp"


def test_age_selection_interval_uses_saved_duplicate_group_bounds() -> None:
    rows = [
        {
            "attribute": "AGE_BAND",
            "metric": "selection_rate",
            "threshold": "0.15",
            "model_or_difference": "delta_gap",
            "ci_lower": "0.0794714940199237",
            "ci_upper": "0.1781719053547678",
            "valid_resamples": "1000",
            "invalid_resamples": "0",
            "attempted_resamples": "1000",
            "confidence_level": "0.95",
            "sampling_unit": "duplicate_group_id",
        }
    ]
    assert _interval_from_evidence(
        rows,
        attribute="AGE_BAND",
        metric="selection_rate",
        threshold="0.15",
    ) == "7.9 to 17.8 pp"


def test_normalizer_updates_wrapped_report_text_from_saved_csv(tmp_path) -> None:
    uncertainty = tmp_path / "threshold_gap_uncertainty.csv"
    fieldnames = [
        "attribute",
        "threshold",
        "metric",
        "model_or_difference",
        "ci_lower",
        "ci_upper",
        "valid_resamples",
        "invalid_resamples",
        "attempted_resamples",
        "confidence_level",
        "sampling_unit",
        "random_seed",
    ]
    rows = [
        {
            "attribute": "AGE_BAND",
            "threshold": "0.15",
            "metric": "false_positive_rate",
            "model_or_difference": "delta_gap",
            "ci_lower": "0.05400111143746755",
            "ci_upper": "0.1774815394571717",
            "valid_resamples": "1000",
            "invalid_resamples": "0",
            "attempted_resamples": "1000",
            "confidence_level": "0.95",
            "sampling_unit": "duplicate_group_id",
            "random_seed": "42",
        },
        {
            "attribute": "AGE_BAND",
            "threshold": "0.15",
            "metric": "selection_rate",
            "model_or_difference": "delta_gap",
            "ci_lower": "0.0794714940199237",
            "ci_upper": "0.1781719053547678",
            "valid_resamples": "1000",
            "invalid_resamples": "0",
            "attempted_resamples": "1000",
            "confidence_level": "0.95",
            "sampling_unit": "duplicate_group_id",
            "random_seed": "42",
        },
    ]
    with uncertainty.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report = tmp_path / "fairness_and_subgroup_review.md"
    report.write_text(
        "max-minus-min age-band false-positive-rate gap increases by 11.9 "
        "percentage points (95%\\n"
        "duplicate-group bootstrap CI 5.4 to 17.8 pp), and the age-band "
        "selection-rate gap\\n"
        "increases by 13.2 pp (CI 8.0 to 17.8 pp).\\n",
        encoding="utf-8",
    )

    normalize_report(report, uncertainty)
    normalized = report.read_text(encoding="utf-8")

    assert "duplicate-group bootstrap CI 5.4 to 17.7 pp" in normalized
    assert "selection-rate gap\\nincreases by 13.2 pp (CI 7.9 to 17.8 pp)" in normalized
