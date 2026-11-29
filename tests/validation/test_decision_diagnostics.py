"""Unit tests for registered candidate disposition and clustered fairness sweeps.

Keep this directory without __init__.py: a test package named validation can shadow src/validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation.decision_diagnostics import (
    CANDIDATES,
    compare_candidates,
    raw_calibration_diagnostics,
    threshold_fairness_sweep,
)

CRITERIA = {
    "selection": {
        "primary_cv_metric": "neg_log_loss",
        "secondary_metric": "roc_auc",
        "roc_auc_tolerance": 0.005,
        "simplicity_order": ["logistic_regression", "random_forest", "xgboost"],
        "calibration_slope": {"data_split": "validation", "minimum": 0.9, "maximum": 1.1},
    }
}


def candidate_inputs():
    cv = {
        "logistic_regression": {
            "cv_folds": 5,
            "cv_log_loss_mean": 0.46,
            "cv_log_loss_std": 0.01,
            "cv_roc_auc_mean": 0.72,
            "cv_roc_auc_std": 0.01,
        },
        "random_forest": {
            "cv_folds": 5,
            "cv_log_loss_mean": 0.43,
            "cv_log_loss_std": 0.02,
            "cv_roc_auc_mean": 0.78,
            "cv_roc_auc_std": 0.01,
        },
        "xgboost": {
            "cv_folds": 5,
            "cv_log_loss_mean": 0.42,
            "cv_log_loss_std": 0.01,
            "cv_roc_auc_mean": 0.79,
            "cv_roc_auc_std": 0.01,
        },
    }
    validation = {
        "logistic_regression": {
            "validation_roc_auc": 0.70,
            "calibration_converged": True,
            "calibration_intercept": 0.01,
            "calibration_slope": 1.0,
        },
        "random_forest": {
            "validation_roc_auc": 0.785,
            "calibration_converged": True,
            "calibration_intercept": 0.02,
            "calibration_slope": 1.02,
        },
        "xgboost": {
            "validation_roc_auc": 0.789,
            "calibration_converged": True,
            "calibration_intercept": -0.01,
            "calibration_slope": 0.98,
        },
    }
    return cv, validation


def test_registered_rule_uses_tolerance_calibration_then_simplicity():
    cv, validation = candidate_inputs()
    result = compare_candidates(CRITERIA, cv, validation)
    assert result["cv_negative_log_loss_ranking"] == [
        "xgboost",
        "random_forest",
        "logistic_regression",
    ]
    assert result["auc_tolerance_candidates"] == ["random_forest", "xgboost"]
    assert result["selected_development_candidate"] == "random_forest"
    assert result["development_disposition"] == "development_candidate_selected"
    assert result["production_champion_declared"] is False
    assert result["threshold_selected_or_recommended"] is False


def test_non_converged_calibration_cannot_pass_the_slope_gate():
    cv, validation = candidate_inputs()
    validation["random_forest"]["calibration_converged"] = False
    result = compare_candidates(CRITERIA, cv, validation)
    random_forest = next(
        item for item in result["candidates"] if item["candidate"] == "random_forest"
    )
    assert random_forest["calibration_slope_in_band"] is True
    assert random_forest["calibration_convergence_pass"] is False
    assert random_forest["calibration_slope_pass"] is False
    assert random_forest["registered_rule_eligible"] is False
    assert result["selected_development_candidate"] == "xgboost"


def test_missing_or_non_boolean_calibration_convergence_is_rejected():
    cv, validation = candidate_inputs()
    del validation["random_forest"]["calibration_converged"]
    with pytest.raises(ValueError, match="convergence status is missing or invalid"):
        compare_candidates(CRITERIA, cv, validation)

    cv, validation = candidate_inputs()
    validation["random_forest"]["calibration_converged"] = "false"
    with pytest.raises(ValueError, match="convergence status is missing or invalid"):
        compare_candidates(CRITERIA, cv, validation)


def test_registered_rule_rejects_non_validation_calibration_split():
    cv, validation = candidate_inputs()
    criteria = {"selection": dict(CRITERIA["selection"])}
    criteria["selection"]["calibration_slope"] = {
        "data_split": "test", "minimum": 0.9, "maximum": 1.1
    }
    with pytest.raises(ValueError, match="must use validation"):
        compare_candidates(criteria, cv, validation)


def test_simplicity_wins_when_simplest_candidate_is_eligible():
    cv, validation = candidate_inputs()
    validation["logistic_regression"]["validation_roc_auc"] = 0.7841
    result = compare_candidates(CRITERIA, cv, validation)
    assert result["selected_development_candidate"] == "logistic_regression"


def test_no_candidate_is_selected_when_all_calibration_slopes_fail():
    cv, validation = candidate_inputs()
    for item in validation.values():
        item["calibration_slope"] = 1.2
    result = compare_candidates(CRITERIA, cv, validation)
    assert result["selected_development_candidate"] is None
    assert result["development_disposition"] == "no_candidate_satisfies_registered_rule"


def test_raw_calibration_diagnostics_are_finite_and_diagnostic_only():
    labels = np.asarray([0, 0, 0, 1, 1, 1] * 20)
    probabilities = np.linspace(0.05, 0.95, len(labels))
    result = raw_calibration_diagnostics(labels, probabilities)
    assert set(result) == {
        "calibration_intercept",
        "calibration_slope",
        "calibration_intercept_standard_error",
        "calibration_slope_standard_error",
        "calibration_converged",
    }
    assert np.isfinite(result["calibration_intercept"])
    assert np.isfinite(result["calibration_slope"])


def fairness_fixture():
    labels = np.asarray([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    probabilities = {
        "logistic_regression": np.asarray(
            [0.9, 0.8, 0.7, 0.2, 0.8, 0.6, 0.3, 0.4, 0.7, 0.1, 0.6, 0.3]
        ),
        "random_forest": np.asarray(
            [0.8, 0.7, 0.75, 0.2, 0.85, 0.5, 0.25, 0.3, 0.65, 0.1, 0.55, 0.2]
        ),
        "xgboost": np.asarray(
            [0.85, 0.75, 0.65, 0.25, 0.9, 0.55, 0.35, 0.35, 0.7, 0.15, 0.6, 0.25]
        ),
    }
    groupings = {
        "SEX": pd.Series(["1", "1", "1", "1", "2", "2", "2", "2", "1", "1", "2", "2"]),
        "MARRIAGE": pd.Series(["1", "1", "2", "2", "1", "1", "2", "2", "1", "2", "1", "2"]),
    }
    group_ids = np.repeat([f"g{idx}" for idx in range(6)], 2)
    return labels, probabilities, groupings, group_ids


def test_threshold_sweep_emits_rates_gaps_counts_and_cluster_intervals():
    labels, probabilities, groupings, group_ids = fairness_fixture()
    rows, gaps, metadata = threshold_fairness_sweep(
        labels,
        probabilities,
        groupings,
        group_ids,
        thresholds=[0.3, 0.5, 0.7],
        bootstrap_resamples=100,
        random_seed=19,
        small_group_n=3,
        small_class_n=1,
    )
    assert set(rows["model"]) == set(CANDIDATES)
    assert set(rows["metric"]) == {
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision",
    }
    assert set(gaps["metric"]) == set(rows["metric"]) | {
        "demographic_parity_difference",
        "equalized_odds_difference",
    }
    group_gap_rows = gaps.loc[
        gaps["metric"].isin(
            ["demographic_parity_difference", "equalized_odds_difference"]
        )
    ]
    assert len(group_gap_rows) == 3 * 3 * 2 * 2
    assert group_gap_rows["ci_95_lower"].dropna().between(0, 1).all()
    assert group_gap_rows["ci_95_upper"].dropna().between(0, 1).all()
    assert rows["sample_size"].sum() > 0
    assert rows["positive_count"].sum() > 0 and rows["negative_count"].sum() > 0
    assert rows["ci_95_lower"].dropna().between(0, 1).all()
    assert rows["ci_95_upper"].dropna().between(0, 1).all()
    assert rows.loc[rows["ci_valid_resamples"] < 95, "unstable_estimate_flag"].all()
    assert gaps.loc[gaps["ci_valid_resamples"] < 95, "unstable_estimate_flag"].all()
    assert gaps["maximum_subgroup_gap"].dropna().between(0, 1).all()
    assert metadata["resampling_unit"] == "duplicate_group_id"
    assert metadata["duplicate_group_count"] == 6
    assert metadata["repeated_duplicate_group_count"] == 6
    assert metadata["operating_threshold_selected_or_recommended"] is False
    assert metadata["fairness_certification"] is False


def test_threshold_sweep_is_reproducible_for_a_fixed_seed():
    labels, probabilities, groupings, group_ids = fairness_fixture()
    first = threshold_fairness_sweep(
        labels,
        probabilities,
        groupings,
        group_ids,
        thresholds=[0.4, 0.6],
        bootstrap_resamples=100,
        random_seed=7,
    )
    second = threshold_fairness_sweep(
        labels,
        probabilities,
        groupings,
        group_ids,
        thresholds=[0.4, 0.6],
        bootstrap_resamples=100,
        random_seed=7,
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_threshold_sweep_rejects_bad_thresholds_and_misaligned_groups():
    labels, probabilities, groupings, group_ids = fairness_fixture()
    with pytest.raises(ValueError, match="Thresholds"):
        threshold_fairness_sweep(
            labels,
            probabilities,
            groupings,
            group_ids,
            thresholds=[0.5, 0.5],
            bootstrap_resamples=50,
        )
    with pytest.raises(ValueError, match="aligned"):
        threshold_fairness_sweep(
            labels,
            probabilities,
            {"SEX": ["1"]},
            group_ids,
            thresholds=[0.5],
            bootstrap_resamples=50,
        )



def test_auc_tolerance_boundary_is_inclusive_and_excludes_candidates_outside():
    cv, validation = candidate_inputs()
    validation["logistic_regression"]["validation_roc_auc"] = 0.784
    result = compare_candidates(CRITERIA, cv, validation)
    assert "logistic_regression" in result["auc_tolerance_candidates"]
    assert result["selected_development_candidate"] == "logistic_regression"

    cv, validation = candidate_inputs()
    validation["logistic_regression"]["validation_roc_auc"] = 0.7839
    result = compare_candidates(CRITERIA, cv, validation)
    assert "logistic_regression" not in result["auc_tolerance_candidates"]
    assert result["selected_development_candidate"] == "random_forest"


def test_raw_calibration_diagnostics_reject_invalid_or_single_class_inputs():
    labels = np.asarray([0, 1] * 20)
    with pytest.raises(ValueError):
        raw_calibration_diagnostics(np.zeros(40, dtype=int), np.linspace(0.1, 0.9, 40))
    with pytest.raises(ValueError):
        raw_calibration_diagnostics(labels, np.full(40, 1.2))



def test_threshold_sweep_results_depend_on_diagnostic_cutoff():
    labels, probabilities, groupings, group_ids = fairness_fixture()
    low_threshold = threshold_fairness_sweep(
        labels, probabilities, groupings, group_ids,
        thresholds=[0.3], bootstrap_resamples=100, random_seed=13,
    )
    high_threshold = threshold_fairness_sweep(
        labels, probabilities, groupings, group_ids,
        thresholds=[0.7], bootstrap_resamples=100, random_seed=13,
    )
    low = low_threshold[0].loc[
        (low_threshold[0]["model"] == "random_forest")
        & (low_threshold[0]["grouping"] == "SEX")
        & (low_threshold[0]["subgroup"] == "1")
        & (low_threshold[0]["metric"] == "selection_rate"),
        "estimate",
    ].iloc[0]
    high = high_threshold[0].loc[
        (high_threshold[0]["model"] == "random_forest")
        & (high_threshold[0]["grouping"] == "SEX")
        & (high_threshold[0]["subgroup"] == "1")
        & (high_threshold[0]["metric"] == "selection_rate"),
        "estimate",
    ].iloc[0]
    assert low != high
    assert low_threshold[2]["threshold_grid_is_diagnostic_only"] is True
    assert high_threshold[2]["threshold_grid_is_diagnostic_only"] is True
