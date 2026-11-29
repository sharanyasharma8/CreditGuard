"""Tests for full validation subgroup risk profiles and cluster uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation.fairness import (
    AGE_BAND_LABELS,
    age_band,
    bootstrap_disparity_intervals,
    intersectional_groupings,
    registered_groupings,
    subgroup_calibration_assessment,
    subgroup_metrics,
    subgroup_probability_metrics,
    subgroup_risk_profiles,
)


def profile_fixture():
    ages = []
    labels = []
    sex = []
    marriage = []
    group_ids = []
    probabilities = {
        "logistic_regression": [],
        "random_forest": [],
        "xgboost": [],
    }
    # Four age bands, eight rows each. Each duplicate cluster contributes one
    # positive and one negative record within the same sensitive subgroup.
    for band_index, age in enumerate((25, 34, 44, 55)):
        for cluster in range(8):
            base = f"band-{band_index}-cluster-{cluster}"
            for member in range(2):
                ages.append(age)
                labels.append(member)
                sex.append("1" if cluster < 4 else "2")
                marriage.append("1" if cluster % 2 == 0 else "2")
                group_ids.append(base)
                score = 0.2 + band_index * 0.12 + cluster * 0.04 + member * 0.08
                probabilities["logistic_regression"].append(score)
                probabilities["random_forest"].append(min(0.99, score + 0.02))
                probabilities["xgboost"].append(max(0.01, score - 0.02))
    sensitive = pd.DataFrame(
        {"SEX": sex, "MARRIAGE": marriage, "AGE": ages}
    )
    groupings = registered_groupings(sensitive, ages)
    return (
        np.asarray(labels, dtype=np.int8),
        {key: np.asarray(value, dtype=float) for key, value in probabilities.items()},
        groupings,
        np.asarray(group_ids),
        sensitive,
    )


def test_age_band_uses_all_four_registered_non_overlapping_labels():
    values = [29, 30, 39, 40, 49, 50]
    assert age_band(values).tolist() == [
        "under_30",
        "30_39",
        "30_39",
        "40_49",
        "40_49",
        "50_plus",
    ]
    assert set(AGE_BAND_LABELS) == {
        "under_30",
        "30_39",
        "40_49",
        "50_plus",
    }


def test_registered_groupings_keep_sex_age_and_marriage():
    labels, probabilities, groupings, groups, sensitive = profile_fixture()
    assert set(groupings) == {"SEX", "AGE_BAND", "MARRIAGE"}
    assert set(groupings["AGE_BAND"]) == set(AGE_BAND_LABELS)
    assert len(groupings["SEX"]) == len(labels)
    assert len(groups) == len(labels)


def test_subgroup_risk_profiles_report_counts_auc_rates_and_cluster_intervals():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    profiles, metadata = subgroup_risk_profiles(
        labels,
        probabilities,
        groupings,
        groups,
        n_resamples=100,
        random_seed=21,
    )
    assert len(profiles) == 3 * (2 + 4 + 2)
    assert set(profiles["grouping"]) == {"SEX", "AGE_BAND", "MARRIAGE"}
    assert set(profiles.loc[profiles["grouping"] == "AGE_BAND", "subgroup"]) == set(
        AGE_BAND_LABELS
    )
    required_columns = {
        "sample_size",
        "positive_count",
        "negative_count",
        "roc_auc",
        "roc_auc_ci_95_lower",
        "roc_auc_ci_95_upper",
        "brier_score",
        "brier_ci_95_lower",
        "brier_ci_95_upper",
        "mean_predicted_default_rate",
        "mean_predicted_default_rate_ci_95_lower",
        "mean_predicted_default_rate_ci_95_upper",
        "observed_default_rate",
        "observed_default_rate_ci_95_lower",
        "observed_default_rate_ci_95_upper",
        "small_sample_flag",
        "unstable_estimate_flag",
    }
    assert required_columns.issubset(profiles.columns)
    assert profiles.loc[profiles["grouping"] == "AGE_BAND", "sample_size"].eq(16).all()
    assert profiles["positive_count"].eq(profiles["sample_size"] / 2).all()
    assert profiles["negative_count"].eq(profiles["sample_size"] / 2).all()
    assert profiles["roc_auc"].dropna().between(0, 1).all()
    assert profiles["mean_predicted_default_rate"].between(0, 1).all()
    assert profiles["observed_default_rate"].between(0, 1).all()
    assert profiles["roc_auc_ci_95_lower"].dropna().between(0, 1).all()
    assert profiles["roc_auc_ci_95_upper"].dropna().between(0, 1).all()
    assert metadata["resampling_unit"] == "duplicate_group_id"
    assert metadata["duplicate_group_count"] == 32
    assert metadata["repeated_duplicate_group_count"] == 32
    assert metadata["bootstrap_resamples"] == 100
    assert metadata["random_seed"] == 21
    assert metadata["test_data_accessed"] is False


def test_risk_profile_bootstrap_is_reproducible_for_a_fixed_seed():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    first = subgroup_risk_profiles(
        labels, probabilities, groupings, groups, n_resamples=100, random_seed=11
    )
    second = subgroup_risk_profiles(
        labels, probabilities, groupings, groups, n_resamples=100, random_seed=11
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    assert first[1] == second[1]


def test_legacy_subgroup_probability_api_retains_report_builder_columns():
    labels, probabilities, _, groups, sensitive = profile_fixture()
    result = subgroup_probability_metrics(
        labels,
        probabilities["random_forest"],
        sensitive,
        duplicate_group_ids=groups,
        n_resamples=100,
        random_seed=31,
    )
    required = {
        "group",
        "grouping",
        "sample_size",
        "default_count",
        "non_default_count",
        "roc_auc",
        "roc_auc_ci_lower",
        "roc_auc_ci_upper",
        "brier_score",
        "brier_ci_lower",
        "brier_ci_upper",
        "mean_predicted_default_rate",
        "observed_default_rate",
        "small_sample_warning",
    }
    assert required.issubset(result.columns)
    assert set(result["grouping"]) == {"SEX", "AGE_BAND", "MARRIAGE"}
    assert result["brier_score"].between(0, 1).all()
    assert result["sample_size"].sum() == 3 * len(labels)



def test_legacy_threshold_and_bootstrap_helpers_keep_dp_eo_and_group_contract():
    labels, probabilities, _, groups, sensitive = profile_fixture()
    probability = probabilities["random_forest"]
    threshold = 0.5
    decision = (probability >= threshold).astype(int)
    rates, gaps = subgroup_metrics(
        labels,
        probability,
        decision,
        sensitive,
        threshold=threshold,
        small_group_size=10,
    )
    assert {"group", "tpr", "fpr", "precision", "roc_auc"}.issubset(rates.columns)
    assert {"demographic_parity_difference", "equalized_odds_difference"}.issubset(
        gaps.columns
    )
    intervals = bootstrap_disparity_intervals(
        labels,
        probability,
        sensitive,
        threshold=threshold,
        duplicate_group_ids=groups,
        n_resamples=100,
        random_seed=17,
    )
    assert set(intervals["metric"]) == {
        "demographic_parity_difference",
        "equalized_odds_difference",
    }
    assert {"lower", "upper", "resamples"}.issubset(intervals.columns)
    assert intervals["lower"].dropna().between(0, 1).all()
    assert intervals["upper"].dropna().between(0, 1).all()


def test_subgroup_calibration_reports_raw_glm_brier_and_paired_cluster_intervals():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    calibration, metadata = subgroup_calibration_assessment(
        labels,
        probabilities,
        groupings,
        groups,
        n_resamples=100,
        random_seed=23,
        minimum_group_n=10,
        minimum_class_n=5,
        minimum_cluster_n=5,
    )
    required = {
        "sample_size",
        "positive_count",
        "negative_count",
        "brier_score",
        "observed_event_rate",
        "predicted_event_rate",
        "calibration_intercept",
        "calibration_slope",
        "calibration_intercept_ci_95_lower",
        "calibration_slope_ci_95_upper",
        "brier_score_delta_vs_overall",
        "brier_score_delta_ci_95_lower",
        "calibration_slope_delta_ci_95_upper",
        "brier_score_ci_overlaps_overall",
        "calibration_fit_status",
        "unstable_estimate_flag",
    }
    assert required.issubset(calibration.columns)
    assert set(calibration["grouping"]) == {"SEX", "AGE_BAND", "MARRIAGE"}
    assert calibration["brier_score"].between(0, 1).all()
    assert calibration["observed_event_rate"].between(0, 1).all()
    assert calibration["predicted_event_rate"].between(0, 1).all()
    fitted = calibration.loc[calibration["calibration_fit_converged"]]
    assert not fitted.empty
    assert fitted["calibration_intercept"].notna().all()
    assert fitted["calibration_slope"].notna().all()
    assert fitted["calibration_slope_ci_95_lower"].notna().all()
    assert metadata["resampling_unit"] == "duplicate_group_id"
    assert metadata["bootstrap_resamples"] == 100
    assert metadata["random_seed"] == 23
    assert metadata["serving_calibrator_fitted"] is False
    assert metadata["final_test_accessed"] is False


def test_subgroup_calibration_suppresses_small_samples_and_single_class_glms():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    small, _ = subgroup_calibration_assessment(
        labels,
        probabilities,
        groupings,
        groups,
        n_resamples=100,
        random_seed=5,
        minimum_group_n=100,
        minimum_class_n=20,
        minimum_cluster_n=30,
    )
    assert small["calibration_fit_status"].eq("insufficient_sample_support").all()
    assert small["calibration_slope"].isna().all()
    assert small["small_sample_flag"].all()

    one_class_groupings = dict(groupings)
    one_class_groupings["ONE_CLASS"] = np.where(
        labels == 1, "defaults_only", "non_defaults_only"
    )
    one_class, _ = subgroup_calibration_assessment(
        labels,
        probabilities,
        one_class_groupings,
        groups,
        n_resamples=100,
        random_seed=5,
        minimum_group_n=1,
        minimum_class_n=1,
        minimum_cluster_n=1,
    )
    undefined = one_class.loc[one_class["grouping"] == "ONE_CLASS"]
    assert len(undefined) == 6
    assert undefined["calibration_fit_status"].eq("undefined_class_support").all()
    assert undefined["calibration_intercept"].isna().all()
    assert undefined["calibration_slope"].isna().all()


def test_subgroup_calibration_cluster_bootstrap_is_reproducible():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    kwargs = {
        "n_resamples": 100,
        "random_seed": 71,
        "minimum_group_n": 10,
        "minimum_class_n": 5,
        "minimum_cluster_n": 5,
    }
    first = subgroup_calibration_assessment(
        labels, probabilities, groupings, groups, **kwargs
    )
    second = subgroup_calibration_assessment(
        labels, probabilities, groupings, groups, **kwargs
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    assert first[1] == second[1]


def test_subgroup_calibration_rejects_missing_or_misaligned_group_data():
    labels, probabilities, groupings, groups, _ = profile_fixture()
    missing = dict(groupings)
    missing.pop("MARRIAGE")
    with np.testing.assert_raises_regex(ValueError, "requires SEX, AGE_BAND and MARRIAGE"):
        subgroup_calibration_assessment(
            labels, probabilities, missing, groups, n_resamples=100
        )
    misaligned = dict(groupings)
    misaligned["SEX"] = misaligned["SEX"][:-1]
    with np.testing.assert_raises_regex(ValueError, "complete and aligned"):
        subgroup_calibration_assessment(
            labels, probabilities, misaligned, groups, n_resamples=100
        )


def test_intersectional_groupings_are_pairwise_and_keep_registered_marginals():
    _, _, groupings, _, _ = profile_fixture()
    intersections = intersectional_groupings(groupings)
    assert set(intersections) == {"SEX_x_AGE_BAND", "SEX_x_MARRIAGE"}
    assert all(len(values) == 64 for values in intersections.values())
    assert intersections["SEX_x_AGE_BAND"][0].startswith("SEX=")


def test_subgroup_rates_keep_undefined_class_denominators_unavailable():
    labels, probabilities, _, _, sensitive = profile_fixture()
    sensitive = sensitive.copy()
    sensitive["SEX"] = np.where(labels == 1, "default_only", "non_default_only")
    probability = probabilities["random_forest"]
    decisions = (probability >= 0.5).astype(int)

    metrics, _ = subgroup_metrics(
        labels,
        probability,
        decisions,
        sensitive,
        threshold=0.5,
        small_group_size=1,
    )
    sex = metrics.loc[metrics["grouping"] == "SEX"]
    no_positive = sex.loc[sex["positive_count"] == 0]
    no_negative = sex.loc[sex["negative_count"] == 0]

    assert len(no_positive) == 1
    assert len(no_negative) == 1
    assert no_positive["true_positive_rate"].isna().all()
    assert no_negative["false_positive_rate"].isna().all()



def test_registered_groupings_reject_missing_registered_age_band_rows():
    _, _, _, _, sensitive = profile_fixture()
    incomplete = sensitive.copy()
    incomplete["AGE"] = 35
    with pytest.raises(ValueError, match="all four registered AGE_BAND groups"):
        registered_groupings(incomplete, incomplete["AGE"])
