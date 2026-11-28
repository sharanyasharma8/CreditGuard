"""Deterministic tests for missingness, input quality and duplicate-group lineage."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.run_missingness_stress import run_assessment
from validation.missingness import (
    FEATURE_COLUMNS,
    ISSUE_TYPES,
    REPAYMENT_COLUMNS,
    assess_duplicate_group_preservation,
    assess_input_quality,
    make_synthetic_validation_data,
)


@pytest.fixture(scope="module")
def synthetic_data():
    return make_synthetic_validation_data(row_count=600, seed=42)


def test_clean_synthetic_baseline_has_21_valid_features(synthetic_data) -> None:
    features, row_keys, group_ids = synthetic_data
    result = assess_input_quality(features)
    assert tuple(features.columns) == FEATURE_COLUMNS
    assert len(row_keys) == len(group_ids) == len(features) == 600
    assert result["schema"]["valid"] is True
    assert result["accepted_rows"] == 600
    assert result["rejected_rows"] == 0
    assert result["rejection_rate_percent"] == 0.0
    assert all(
        result["per_feature"][name]["invalid_cells"] == 0
        for name in FEATURE_COLUMNS
    )


def test_synthetic_data_contains_duplicate_groups(synthetic_data) -> None:
    features, row_keys, group_ids = synthetic_data
    counts = pd.Series(group_ids).value_counts()
    assert len(features) == len(row_keys)
    assert counts.size == 500
    assert int((counts > 1).sum()) == 100
    assert int(counts[counts > 1].sum()) == 200


def test_null_nan_positive_negative_infinity_and_non_numeric_are_distinct(
    synthetic_data,
) -> None:
    features, _, _ = synthetic_data
    corrupted = features.astype(object).copy()
    faults = (None, float("nan"), float("inf"), float("-inf"), "not-a-number")
    for position, fault in enumerate(faults):
        corrupted.at[position, "BILL_AMT1"] = fault
    result = assess_input_quality(corrupted)
    assert result["rejected_rows"] == len(faults)
    observed = result["per_feature"]["BILL_AMT1"]
    assert observed["null"] == 1
    assert observed["nan"] == 1
    assert observed["positive_infinity"] == 1
    assert observed["negative_infinity"] == 1
    assert observed["non_numeric"] == 1
    assert all(result["issue_row_counts"][name] == 1 for name in ISSUE_TYPES[:5])


@pytest.mark.parametrize("feature", FEATURE_COLUMNS)
def test_missingness_in_each_required_feature_rejects_every_row(
    synthetic_data, feature: str
) -> None:
    features, _, _ = synthetic_data
    corrupted = features.astype(object).copy()
    corrupted.loc[:, feature] = None
    result = assess_input_quality(corrupted)
    assert result["schema"]["valid"] is True
    assert result["rejected_rows"] == len(features)
    assert result["rejection_rate_percent"] == 100.0
    assert result["per_feature"][feature]["null"] == len(features)


@pytest.mark.parametrize(
    ("feature", "value", "issue"),
    [
        ("LIMIT_BAL", 0, "out_of_range"),
        ("EDUCATION", 5, "out_of_range"),
        ("AGE", 17, "out_of_range"),
        ("AGE", 18.5, "non_integer"),
        *[(feature, 10, "out_of_range") for feature in REPAYMENT_COLUMNS],
        *[(feature, 1.5, "non_integer") for feature in REPAYMENT_COLUMNS],
    ],
)
def test_documented_domains_and_integer_rules_are_enforced(
    synthetic_data, feature: str, value: float, issue: str
) -> None:
    features, _, _ = synthetic_data
    corrupted = features.astype(object).copy()
    corrupted.at[0, feature] = value
    result = assess_input_quality(corrupted)
    assert result["rejected_rows"] == 1
    assert result["per_feature"][feature][issue] == 1


@pytest.mark.parametrize("mutation", ["missing", "extra", "reordered"])
def test_schema_drift_is_fail_closed(synthetic_data, mutation: str) -> None:
    features, _, _ = synthetic_data
    if mutation == "missing":
        drifted = features.drop(columns=["BILL_AMT6"])
    elif mutation == "extra":
        drifted = features.assign(SEX=1)
    else:
        drifted = features.loc[:, list(reversed(FEATURE_COLUMNS))]
    result = assess_input_quality(drifted)
    assert result["schema"]["valid"] is False
    assert result["rejected_rows"] == len(features)
    assert result["rejection_rate_percent"] == 100.0
    assert result["issue_row_counts"]["schema_drift"] == len(features)


def test_duplicate_column_names_are_rejected(synthetic_data) -> None:
    features, _, _ = synthetic_data
    duplicate = pd.concat([features, features[["AGE"]]], axis=1)
    result = assess_input_quality(duplicate)
    assert result["schema"]["valid"] is False
    assert result["schema"]["duplicate_columns"] == ["AGE"]
    assert result["rejected_rows"] == len(features)


def test_negative_amount_values_are_not_given_undocumented_ranges(synthetic_data) -> None:
    features, _, _ = synthetic_data
    corrupted = features.copy()
    corrupted.loc[0, "BILL_AMT1"] = -1_000_000.0
    corrupted.loc[0, "PAY_AMT1"] = -500_000.0
    result = assess_input_quality(corrupted)
    assert result["rejected_rows"] == 0
    assert result["schema"]["valid"] is True


def test_duplicate_group_lineage_is_preserved_under_mutation(synthetic_data) -> None:
    features, row_keys, group_ids = synthetic_data
    mutated = features.astype(object).copy()
    mutated.loc[:49, "PAY_1"] = None
    result = assess_input_quality(mutated)
    group_check = assess_duplicate_group_preservation(
        row_keys, group_ids, row_keys.copy(), group_ids.copy()
    )
    assert result["rejected_rows"] == 50
    assert group_check["preserved"] is True
    assert group_check["recomputed_from_mutated_features"] is False
    assert group_check["repeated_group_count_before"] == 100


def test_group_check_detects_row_loss_and_reassignment(synthetic_data) -> None:
    _, row_keys, group_ids = synthetic_data
    missing = assess_duplicate_group_preservation(
        row_keys, group_ids, row_keys[:-1], group_ids[:-1]
    )
    reassigned_ids = list(group_ids)
    reassigned_ids[0] = "wrong-group"
    reassigned = assess_duplicate_group_preservation(
        row_keys, group_ids, row_keys, reassigned_ids
    )
    assert missing["preserved"] is False
    assert missing["missing_row_count"] == 1
    assert reassigned["preserved"] is False
    assert reassigned["reassigned_group_row_count"] == 1


def test_requested_row_missingness_percentages_have_exact_rejection_rates() -> None:
    report = run_assessment(rows=600, seed=42)
    observed = {
        item["name"]: item
        for item in report["scenarios"]
        if item["category"] == "row_missingness"
    }
    for percentage, expected in ((1, 6), (5, 30), (10, 60), (20, 120)):
        item = observed[f"row_missingness_{percentage:02d}pct"]
        assert item["injected_rows"] == expected
        assert item["rejected_rows"] == expected
        assert item["rejection_rate_percent"] == pytest.approx(float(percentage))
        assert item["duplicate_group_preservation"]["preserved"] is True


def test_assessment_preserves_groups_and_never_scores_models() -> None:
    report = run_assessment(rows=600, seed=42)
    assert report["scenario_count"] == 55
    assert report["release_base_sha"] == "744659baf9eadb54b2648c324040c158f683b61e"
    assert report["duplicate_group_preservation_pass_count"] == 55
    assert report["data_boundary"]["predictions_generated"] is False
    assert report["data_boundary"]["final_test_accessed"] is False
    assert report["serving_policy"]["imputation_applied"] is False
    assert report["predictive_robustness_claim"] is False
    assert report["dq01"]["severity"] == "Medium"
    assert report["dq01"]["allocator_changed"] is False


def test_api_contract_is_recorded_as_separate_account4_verification() -> None:
    report = run_assessment(rows=600, seed=42)
    contract = report["serving_contract_review"]
    assert contract["branch_head"] == "fd1a4e2bf20e3812548be53c1725be7b42b1404b"
    assert contract["workflow_run_id"] == 46182682971
    assert contract["release_merge_commit"] == "744659baf9eadb54b2648c324040c158f683b61e"
    assert "HTTP 422" in contract["response_behavior"]
    assert contract["serving_branch_modified"] is False
