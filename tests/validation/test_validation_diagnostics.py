"""Synthetic automated tests across independent validation diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")
pytest.importorskip("fairlearn")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from validation.calibration import (
    CalibrationInputError,
    calibration_metrics,
    compare_probability_outputs,
    reliability_table,
    score_decile_table,
)
from validation.challenge import compare_logistic_predictions, replicate_from_manifest
from validation.drift import DriftInputError, population_stability_index, psi_interpretation
from validation.explainability import (
    feature_group_ablation,
    grouped_permutation_importance,
    independent_logistic_regression,
    partial_dependence_table,
    repayment_direction_checks,
)
from validation.fairness import (
    age_band,
    bootstrap_disparity_intervals,
    subgroup_metrics,
    subgroup_probability_metrics,
)
from validation.performance import (
    PerformanceInputError,
    compare_split_performance,
)
from validation.sensitivity import (
    covariate_shift_slices,
    hyperparameter_sensitivity,
    missingness_stress,
    bounded_monetary_noise_sensitivity,
    numeric_input_noise,
    prior_shift_stress,
    seed_stability,
    threshold_sweep,
)


def test_calibration_metrics_match_hand_calculated_brier_log_loss_and_ece() -> None:
    y = np.asarray([0, 1, 1, 0, 0, 1, 0, 1])
    probability = np.asarray([0.10, 0.30, 0.40, 0.45, 0.55, 0.65, 0.70, 0.90])

    table = reliability_table(y, probability, n_bins=4)
    result = calibration_metrics(y, probability, n_bins=4)

    expected_brier = 1.9875 / 8
    expected_log_loss = (
        -np.log(0.90) - np.log(0.30)
        - np.log(0.40) - np.log(0.55)
        - np.log(0.45) - np.log(0.65)
        - np.log(0.30) - np.log(0.90)
    ) / 8
    assert table["observations"].sum() == len(y)
    assert table["observations"].tolist() == [2, 2, 2, 2]
    assert result["brier_score"] == pytest.approx(expected_brier)
    assert result["log_loss"] == pytest.approx(expected_log_loss)
    assert result["ece"] == pytest.approx(0.19375)
    assert result["n"] == len(y)


def test_calibration_constant_scores_and_probability_edges_are_handled() -> None:
    y = [0, 1, 0, 1]
    table = reliability_table(y, [0.5, 0.5, 0.5, 0.5], n_bins=10)
    assert len(table) == 1
    assert table.loc[0, "observations"] == 4
    assert table.loc[0, "mean_predicted"] == pytest.approx(0.5)
    assert table.loc[0, "observed_rate"] == pytest.approx(0.5)

    edge_metrics = calibration_metrics([0, 1, 0, 1], [0.0, 1.0, 0.1, 0.9], n_bins=2)
    assert np.isfinite(edge_metrics["log_loss"])
    assert np.isfinite(edge_metrics["brier_score"])


def test_calibration_deciles_are_descending_and_probability_comparison_is_labelled() -> None:
    y = [0, 1, 0, 1, 0, 1, 0, 1]
    probability = [0.1, 0.3, 0.4, 0.45, 0.55, 0.65, 0.7, 0.9]
    deciles = score_decile_table(y, probability, n_bins=4)
    assert deciles["score_decile"].tolist() == [1, 2, 3, 4]
    assert deciles["mean_predicted_default_rate"].tolist() == pytest.approx(
        [0.8, 0.6, 0.425, 0.2]
    )
    comparison = compare_probability_outputs(
        y, probability, np.clip(np.asarray(probability) * 0.8 + 0.1, 0, 1)
    )
    assert comparison["probability_type"].tolist() == ["uncalibrated", "calibrated"]


@pytest.mark.parametrize(
    "bad_y,bad_p",
    [
        ([0, 1], [0.1]),
        ([0, 2], [0.1, 0.8]),
        ([0, np.nan], [0.1, 0.8]),
        ([0, 1], [-0.1, 0.8]),
        ([0, 1], [0.1, np.inf]),
        ([0, 0], [0.1, 0.2]),
    ],
)
def test_calibration_rejects_invalid_labels_and_probabilities(bad_y, bad_p) -> None:
    with pytest.raises(CalibrationInputError):
        calibration_metrics(bad_y, bad_p)


def test_grouped_permutation_importance_is_reproducible_and_ranks_signal(
    synthetic_validation_data, signal_estimator
) -> None:
    X, y, _ = synthetic_validation_data
    features = X[["signal", "noise"]]
    groups = {"risk_signal": ["signal"], "noise_only": ["noise"]}
    first = grouped_permutation_importance(
        signal_estimator, features, y, groups, n_repeats=8, random_seed=27
    )
    second = grouped_permutation_importance(
        signal_estimator, features, y, groups, n_repeats=8, random_seed=27
    )
    pd.testing.assert_frame_equal(first, second)
    assert first.iloc[0]["feature_group"] == "risk_signal"
    assert first.iloc[0]["importance_mean"] > first.iloc[1]["importance_mean"]
    assert first["repeats"].eq(8).all()


def test_partial_dependence_and_repayment_direction_outputs(
    synthetic_validation_data, signal_estimator, negative_repayment_estimator
) -> None:
    X, _, _ = synthetic_validation_data
    dependence = partial_dependence_table(
        signal_estimator, X[["signal"]], ["signal"], grid_size=5
    )
    assert len(dependence) == 5
    assert dependence["mean_predicted_probability"].is_monotonic_increasing

    repayment = pd.DataFrame({"PAY_1": [0, 1, 2, 3]})
    checks = repayment_direction_checks(negative_repayment_estimator, repayment)
    assert len(checks) == 3
    assert checks["directional_violation"].all()
    assert checks["interpretation"].str.contains("Ordinal-code").all()


def test_independent_logistic_regression_returns_coefficients_and_vif() -> None:
    rng = np.random.default_rng(2027)
    rows = 500
    X = pd.DataFrame({
        "PAY_1": rng.normal(size=rows),
        "LIMIT_BAL": rng.normal(size=rows),
        "EDUCATION": rng.choice([1, 2, 3, 4], size=rows),
    })
    log_odds = 0.8 * X["PAY_1"] - 0.25 * X["LIMIT_BAL"] + 0.15 * (X["EDUCATION"] == 2)
    probability = 1 / (1 + np.exp(-log_odds))
    y = rng.binomial(1, probability)

    fitted, coefficients, vif = independent_logistic_regression(X, y)

    assert len(fitted.params) == len(coefficients)
    assert {"feature", "coefficient", "odds_ratio", "p_value", "ci_lower", "ci_upper"} <= set(
        coefficients.columns
    )
    assert set(vif["feature"]) == set(coefficients["feature"]) - {"const"}
    assert np.isfinite(coefficients["coefficient"]).all()


def test_independent_logistic_regression_rejects_fractional_targets() -> None:
    X = pd.DataFrame({"feature": np.arange(6, dtype=float)})
    with pytest.raises(ValueError, match="binary classes"):
        independent_logistic_regression(X, [0, 0.2, 1, 0, 1, 1])


def test_feature_group_ablation_refits_training_data_and_scores_validation() -> None:
    rng = np.random.default_rng(2028)
    X = pd.DataFrame({
        "PAY_1": rng.normal(size=400),
        "noise": rng.normal(size=400),
    })
    target_probability = 1 / (1 + np.exp(-2 * X["PAY_1"]))
    y = pd.Series(rng.binomial(1, target_probability), index=X.index)
    train_idx = np.arange(0, 300)
    validation_idx = np.arange(300, 400)
    result = feature_group_ablation(
        X.iloc[train_idx],
        y.iloc[train_idx],
        X.iloc[validation_idx],
        y.iloc[validation_idx],
        {"remove_repayment": ["PAY_1"]},
        lambda columns: LogisticRegression(max_iter=500, random_state=42),
    )
    assert result.loc[0, "ablation"] == "remove_repayment"
    assert result.loc[0, "features_retained"] == 1
    assert 0.0 <= result.loc[0, "validation_auc"] <= 1.0


def test_fairness_metrics_report_sex_and_age_bands_with_expected_gaps(fairness_fixture) -> None:
    y, probability, decision, sensitive = fairness_fixture
    metrics, gaps = subgroup_metrics(
        y, probability, decision, sensitive, threshold=0.5, small_group_size=5
    )
    assert set(metrics["grouping"]) == {"SEX", "MARRIAGE", "AGE_BAND"}
    assert set(metrics.loc[metrics["grouping"] == "AGE_BAND", "group"]) == {
        "under_30", "30_39", "40_49", "50_plus"
    }
    sex_one = metrics.loc[
        (metrics["grouping"] == "SEX") & (metrics["group"] == "1")
    ].iloc[0]
    sex_two = metrics.loc[
        (metrics["grouping"] == "SEX") & (metrics["group"] == "2")
    ].iloc[0]
    assert sex_one["selection_rate"] == pytest.approx(0.5)
    assert sex_two["selection_rate"] == pytest.approx(1.0)
    sex_gap = gaps.loc[gaps["grouping"] == "SEX"].iloc[0]
    age_gap = gaps.loc[gaps["grouping"] == "AGE_BAND"].iloc[0]
    assert sex_gap["demographic_parity_difference"] == pytest.approx(0.5)
    assert sex_gap["equalized_odds_difference"] == pytest.approx(1.0)
    assert age_gap["demographic_parity_difference"] == pytest.approx(0.0)
    assert age_gap["equalized_odds_difference"] == pytest.approx(0.0)
    assert metrics.loc[metrics["grouping"] == "AGE_BAND", "small_sample_warning"].all()
    assert not metrics.loc[metrics["grouping"] == "SEX", "small_sample_warning"].any()


def test_subgroup_probability_metrics_include_all_attributes_and_minimum_counts(
    fairness_fixture,
) -> None:
    y, probability, _, sensitive = fairness_fixture
    metrics = subgroup_probability_metrics(
        y, probability, sensitive, minimum_group_size=5
    )
    assert set(metrics["grouping"]) == {"SEX", "MARRIAGE", "AGE_BAND"}
    age_groups = metrics.loc[metrics["grouping"] == "AGE_BAND"]
    assert set(age_groups["group"]) == {"under_30", "30_39", "40_49", "50_plus"}
    assert age_groups["sample_size"].eq(4).all()
    assert age_groups["small_sample_warning"].all()
    assert metrics.loc[metrics["grouping"] == "SEX", "sample_size"].eq(8).all()
    assert not metrics.loc[metrics["grouping"] == "SEX", "small_sample_warning"].any()
    assert metrics.loc[metrics["grouping"] == "MARRIAGE", "sample_size"].eq(8).all()
    required_interval_columns = {
        "default_count",
        "observed_default_rate_ci_lower",
        "observed_default_rate_ci_upper",
        "roc_auc_ci_lower",
        "roc_auc_ci_upper",
        "brier_ci_lower",
        "brier_ci_upper",
        "roc_auc_valid_bootstrap_resamples",
    }
    assert required_interval_columns.issubset(metrics.columns)
    assert (
        metrics["observed_default_rate_ci_lower"]
        <= metrics["observed_default_rate_ci_upper"]
    ).all()
    assert (metrics["brier_ci_lower"] <= metrics["brier_ci_upper"]).all()
    assert metrics["roc_auc_valid_bootstrap_resamples"].ge(0).all()

    at_boundary = subgroup_probability_metrics(
        y, probability, sensitive, minimum_group_size=4
    )
    assert not at_boundary["small_sample_warning"].any()


def test_age_bands_use_documented_boundaries_and_reject_missing_age() -> None:
    assert age_band([29, 30, 39, 40, 49, 50]).tolist() == [
        "under_30", "30_39", "30_39", "40_49", "40_49", "50_plus"
    ]
    with pytest.raises(ValueError, match="complete finite"):
        age_band([30, np.nan])


def test_fairness_bootstrap_is_reproducible_and_returns_group_gap_intervals(
    fairness_fixture,
) -> None:
    y, probability, _, sensitive = fairness_fixture
    first = bootstrap_disparity_intervals(
        y, probability, sensitive, threshold=0.5, n_resamples=80, random_seed=11
    )
    second = bootstrap_disparity_intervals(
        y, probability, sensitive, threshold=0.5, n_resamples=80, random_seed=11
    )
    pd.testing.assert_frame_equal(first, second)
    assert set(first["grouping"]) == {"SEX", "MARRIAGE", "AGE_BAND"}
    assert set(first["metric"]) == {
        "demographic_parity_difference", "equalized_odds_difference"
    }
    assert first["lower"].le(first["upper"]).all()


def test_fairness_rejects_inconsistent_decisions_and_invalid_probabilities(
    fairness_fixture,
) -> None:
    y, probability, decision, sensitive = fairness_fixture
    with pytest.raises(ValueError, match="must match"):
        subgroup_metrics(y, probability, 1 - decision, sensitive, threshold=0.5)
    bad_probability = probability.copy()
    bad_probability[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        subgroup_metrics(y, bad_probability, decision, sensitive, threshold=0.5)


def test_seed_stability_and_hyperparameter_sensitivity_use_train_then_validation(
    synthetic_validation_data,
) -> None:
    X, y, _ = synthetic_validation_data
    X_features = X[["signal", "noise"]]
    train_index = np.arange(0, len(X_features), 2)
    validation_index = np.arange(1, len(X_features), 2)
    X_train, y_train = X_features.iloc[train_index], y.iloc[train_index]
    X_validation, y_validation = X_features.iloc[validation_index], y.iloc[validation_index]

    stable = seed_stability(
        {"logistic": lambda seed: LogisticRegression(random_state=seed, max_iter=500)},
        X_train,
        y_train,
        X_validation,
        y_validation,
        seeds=tuple(range(10)),
    )
    assert len(stable) == 10
    assert stable["seed"].tolist() == list(range(10))
    assert stable["validation_auc"].between(0, 1).all()

    sensitivity = hyperparameter_sensitivity(
        lambda params: LogisticRegression(C=float(params["C"]), max_iter=500),
        [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
        X_train,
        y_train,
        X_validation,
        y_validation,
    )
    assert sensitivity["C"].tolist() == [0.1, 1.0, 10.0]
    assert sensitivity["validation_auc"].between(0, 1).all()


def test_numeric_noise_and_missingness_stress_require_explicit_serving_rule(
    synthetic_validation_data, signal_estimator
) -> None:
    X, y, _ = synthetic_validation_data
    noise = numeric_input_noise(
        signal_estimator, X, y, levels=(0.05, 0.10), random_seed=9
    )
    assert noise["noise_bound"].tolist() == [0.05, 0.10]
    assert noise["stressed_validation_auc"].between(0, 1).all()

    with pytest.raises(ValueError, match="has not documented"):
        missingness_stress(signal_estimator, X, y)
    result = missingness_stress(
        signal_estimator,
        X,
        y,
        missing_rates=(0.1,),
        serving_missing_value_rule=lambda frame: frame.fillna(0.0),
        random_seed=9,
    )
    assert len(result) == 1
    assert result.loc[0, "missing_rate"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="preserve the feature index and columns"):
        missingness_stress(
            signal_estimator,
            X,
            y,
            missing_rates=(0.1,),
            serving_missing_value_rule=lambda frame: frame.fillna(0.0).set_axis(
                frame.index + 10_000, axis=0
            ),
        )


def test_prior_shift_covariate_slices_and_threshold_sweep_are_reproducible(
    synthetic_validation_data,
) -> None:
    X, y, probability = synthetic_validation_data
    prior = prior_shift_stress(y, probability, target_prevalences=(0.15, 0.30))
    assert prior["target_prevalence"].tolist() == [0.15, 0.30]
    assert prior["brier_score"].between(0, 1).all()

    slices = covariate_shift_slices(y, probability, X)
    assert set(slices["slice"]) == {"top_quartile_LIMIT_BAL", "top_quartile_AGE"}
    assert slices["observations"].gt(0).all()

    result = threshold_sweep(
        [0, 0, 1, 1],
        [0.1, 0.6, 0.4, 0.9],
        thresholds=(0.5,),
        false_negative_cost=5.0,
        false_positive_cost=1.0,
    )
    assert result.loc[0, "average_cost"] == pytest.approx(1.5)


def test_population_stability_index_simulated_scenarios_and_interpretation() -> None:
    rng = np.random.default_rng(2030)
    reference = rng.normal(0, 1, size=1000)
    same_period = reference.copy()
    modest_shift = rng.normal(0.15, 1, size=1000)
    material_shift = rng.normal(1.5, 1, size=1000)

    stable_psi = population_stability_index(reference, same_period)
    modest_psi = population_stability_index(reference, modest_shift)
    shifted_psi = population_stability_index(reference, material_shift)
    assert stable_psi == pytest.approx(0.0, abs=1e-12)
    assert modest_psi > stable_psi
    assert shifted_psi > modest_psi
    assert psi_interpretation(stable_psi) == "stable"
    assert psi_interpretation(0.15) == "investigate"
    assert psi_interpretation(0.30) == "significant_shift"
    assert psi_interpretation(float("nan")) == "not_interpretable"


def test_population_stability_rejects_invalid_arrays_and_documents_degenerate_reference() -> None:
    with pytest.raises(DriftInputError):
        population_stability_index([], [1.0, 2.0])
    with pytest.raises(DriftInputError):
        population_stability_index([1.0, np.inf], [1.0, 2.0])
    assert np.isnan(population_stability_index([1.0, 1.0], [1.0, 2.0]))


def test_effective_challenge_compares_independent_scores_and_replicates_manifest(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2031)
    X = pd.DataFrame({
        "PAY_1": rng.normal(size=300),
        "LIMIT_BAL": rng.normal(size=300),
    })
    probability = 1 / (1 + np.exp(-(0.8 * X["PAY_1"] - 0.2 * X["LIMIT_BAL"])))
    y = pd.Series(rng.binomial(1, probability), index=X.index)
    validation = X.iloc[::3].copy()
    validation_y = y.iloc[::3].copy()
    development_model = LogisticRegression(max_iter=500, random_state=42).fit(X, y)
    development_probability = development_model.predict_proba(validation)[:, 1]

    difference = compare_logistic_predictions(
        X, y, validation, development_probability
    )
    assert difference["mean_absolute_probability_difference"] >= 0
    assert difference["maximum_absolute_probability_difference"] >= (
        difference["mean_absolute_probability_difference"]
    )

    expected_auc = roc_auc_score(
        validation_y, development_model.predict_proba(validation)[:, 1]
    )
    manifest = tmp_path / "synthetic_training_manifest.json"
    manifest.write_text(json.dumps({
        "test_data_accessed": False,
        "best_hyperparameters": {"C": 1.0},
        "validation_metrics": {"roc_auc": expected_auc},
    }), encoding="utf-8")
    result = replicate_from_manifest(
        manifest,
        lambda params: LogisticRegression(
            C=float(params["C"]), max_iter=500, random_state=42
        ),
        X,
        y,
        validation,
        validation_y,
    )
    assert result["within_tolerance"] is True
    assert result["absolute_auc_difference"] <= 1e-6


def test_pre_gate_split_comparison_refuses_test_predictions() -> None:
    splits = {
        "train": {"y_true": [0, 0, 1, 1], "probability": [0.1, 0.2, 0.8, 0.9]},
        "validation": {"y_true": [0, 1, 0, 1], "probability": [0.2, 0.8, 0.3, 0.7]},
    }
    comparison = compare_split_performance(splits, threshold=0.5)
    assert comparison["split"].tolist() == ["train", "validation"]
    splits["test"] = {"y_true": [0, 1], "probability": [0.2, 0.8]}
    with pytest.raises(PerformanceInputError, match="Final test"):
        compare_split_performance(splits, threshold=0.5)



def test_feature_group_ablation_rejects_unknown_group_columns() -> None:
    X_train = pd.DataFrame({"feature_a": [0.0, 1.0, 2.0, 3.0]})
    y_train = pd.Series([0, 0, 1, 1], index=X_train.index)
    X_validation = X_train.copy()
    y_validation = y_train.copy()
    with pytest.raises(ValueError, match="unknown features"):
        feature_group_ablation(
            X_train,
            y_train,
            X_validation,
            y_validation,
            {"bad_group": ["not_a_feature"]},
            lambda columns: LogisticRegression(),
        )



def test_bounded_monetary_noise_sensitivity_only_perturbs_declared_money_fields():
    rng = np.random.default_rng(2077)
    rows = 500
    X = pd.DataFrame({
        "LIMIT_BAL": rng.uniform(10_000, 500_000, rows),
        "BILL_AMT1": rng.normal(20_000, 10_000, rows),
        "PAY_AMT1": rng.normal(5_000, 2_000, rows),
        "AGE": rng.integers(21, 70, rows),
        "EDUCATION": rng.choice([1, 2, 3, 4], rows),
    })
    latent = (
        X["LIMIT_BAL"] / 200_000
        - X["BILL_AMT1"] / 40_000
        + X["PAY_AMT1"] / 10_000
        - X["AGE"] / 100
    )
    probability = 1 / (1 + np.exp(-latent))
    y = rng.binomial(1, probability)
    estimator = LogisticRegression(max_iter=500, random_state=42).fit(X, y)

    result = bounded_monetary_noise_sensitivity(
        estimator,
        X,
        y,
        monetary_columns=["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1"],
        noise_levels=(0.05, 0.10),
        n_repeats=4,
        random_seed=29,
    )
    assert result["noise_bound"].tolist() == [0.05, 0.10]
    assert result["repeats"].eq(4).all()
    assert result["categorical_age_and_sensitive_columns_perturbed"].eq(False).all()
    assert result["stressed_auc_min"].between(0, 1).all()
    with pytest.raises(ValueError, match="not present"):
        bounded_monetary_noise_sensitivity(
            estimator,
            X,
            y,
            monetary_columns=["SEX"],
        )
