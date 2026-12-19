"""Tests for rounding subgroup report intervals from saved bootstrap evidence."""

from __future__ import annotations

from scripts.normalize_subgroup_report_rounding import _interval_from_evidence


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
