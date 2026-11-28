"""Tests for the integrated conceptual-soundness challenger workstream."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

pytest.importorskip("statsmodels")

from serving.schemas import PredictionRequest
from validation.challenge import fit_statsmodels_logistic_challenger
from validation.explainability import (
    grouped_permutation_importance,
    partial_dependence_ice_table,
    permutation_importance_table,
    repayment_delay_monotonicity,
)
from validation.sensitivity import (
    bounded_numeric_input_sensitivity,
    missingness_policy_scenarios,
    prior_shift_probability_scenarios,
)


class _ProbabilityProbe:
    """Small deterministic model with an inspectable predict_proba input contract."""

    def __init__(self) -> None:
        self.seen: list[pd.DataFrame] = []

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.seen.append(frame.copy(deep=True))
        linear = (
            -0.5
            + 0.55 * frame["PAY_1"].to_numpy(dtype=float)
            + 0.15 * frame["PAY_2"].to_numpy(dtype=float)
            - 0.000001 * frame["LIMIT_BAL"].to_numpy(dtype=float)
        )
        probability = 1.0 / (1.0 + np.exp(-linear))
        return np.column_stack([1.0 - probability, probability])


def _synthetic_features(rows: int = 360, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(180_000, 50_000, rows).clip(20_000, 600_000),
            "EDUCATION": rng.choice([1, 2, 3, 4], rows, p=[0.2, 0.45, 0.25, 0.1]),
            "AGE": rng.integers(21, 70, rows),
            **{f"PAY_{i}": rng.choice([-2, -1, 0, 1, 2, 3, 4], rows) for i in range(1, 7)},
            **{f"BILL_AMT{i}": rng.normal(50_000, 30_000, rows) for i in range(1, 3)},
            **{f"PAY_AMT{i}": rng.gamma(2.0, 10_000.0, rows) for i in range(1, 3)},
        }
    )
    logit = (
        -2.0
        + 0.48 * frame["PAY_1"].clip(lower=0)
        + 0.15 * frame["PAY_2"].clip(lower=0)
        - 0.000004 * frame["LIMIT_BAL"]
        + 0.18 * (frame["EDUCATION"] == 3).astype(float)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    return frame, rng.binomial(1, probability)


def test_permutation_importance_runs_exactly_ten_reproducible_repeats() -> None:
    X, y = _synthetic_features()
    model = LogisticRegression(max_iter=1000, random_state=12).fit(X, y)
    groups = {"repayment": [f"PAY_{i}" for i in range(1, 7)], "credit": ["LIMIT_BAL", "AGE"]}
    individual_a = permutation_importance_table(model, X, y, n_repeats=10, random_seed=9)
    individual_b = permutation_importance_table(model, X, y, n_repeats=10, random_seed=9)
    grouped_a = grouped_permutation_importance(model, X, y, groups, n_repeats=10, random_seed=9)
    grouped_b = grouped_permutation_importance(model, X, y, groups, n_repeats=10, random_seed=9)
    pd.testing.assert_frame_equal(individual_a, individual_b)
    pd.testing.assert_frame_equal(grouped_a, grouped_b)
    assert individual_a["repeats"].eq(10).all()
    assert grouped_a["repeats"].eq(10).all()
    assert set(grouped_a["feature_group"]) == set(groups)


def test_partial_dependence_and_ice_is_bounded_and_reproducible() -> None:
    X, y = _synthetic_features(160, seed=8)
    model = LogisticRegression(max_iter=1000, random_state=7).fit(X, y)
    first = partial_dependence_ice_table(
        model, X, ["PAY_1", "LIMIT_BAL", "AGE"], grid_size=8, max_ice_rows=30, random_seed=11
    )
    second = partial_dependence_ice_table(
        model, X, ["PAY_1", "LIMIT_BAL", "AGE"], grid_size=8, max_ice_rows=30, random_seed=11
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert set(first[0]["feature"]) == {"PAY_1", "LIMIT_BAL", "AGE"}
    assert first[1]["ice_sample_index"].nunique() == 30
    assert first[0]["validation_rows"].eq(160).all()


def test_repayment_direction_only_interrogates_ordinal_PAY_columns_not_PAY_AMT() -> None:
    X, _ = _synthetic_features(120, seed=21)
    X["PAY_AMT1"] = 100_000.0
    result = repayment_delay_monotonicity(_ProbabilityProbe(), X)
    assert set(result["feature"]) == {f"PAY_{i}" for i in range(1, 7)}
    assert not any(name.startswith("PAY_AMT") for name in result["feature"])
    assert result["tested_code_domain"].eq("documented positive delay codes only").all()
    assert result["excluded_codes"].eq(
        "-2;0 (semantics undocumented by UCI additional information)"
    ).all()


def test_prior_shift_targets_are_explicit_and_rank_auc_is_preserved() -> None:
    X, y = _synthetic_features(260, seed=5)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    p = model.predict_proba(X)[:, 1]
    result = prior_shift_probability_scenarios(y, p, (0.15, 0.22, 0.30))
    assert result["assumed_target_prevalence"].tolist() == [0.15, 0.22, 0.30]
    assert result["monotone_rank_order_preserved"].all()
    np.testing.assert_allclose(
        result["rank_auc_after_monotone_prior_adjustment"],
        result["reference_validation_auc"],
        atol=1e-12,
    )
    assert not result["target_population_outcomes_observed"].any()


def test_missingness_uses_serving_schema_and_never_predicts_or_imputes() -> None:
    rng = np.random.default_rng(71)
    rows = 120
    X = pd.DataFrame(
        {
            "LIMIT_BAL": rng.integers(20_000, 500_000, rows).astype(float),
            "EDUCATION": rng.integers(1, 5, rows),
            "AGE": rng.integers(21, 70, rows),
            **{f"PAY_{i}": rng.integers(-2, 10, rows) for i in range(1, 7)},
            **{f"BILL_AMT{i}": rng.normal(40_000, 20_000, rows) for i in range(1, 7)},
            **{f"PAY_AMT{i}": rng.normal(12_000, 8_000, rows) for i in range(1, 7)},
        }
    )
    result = missingness_policy_scenarios(
        X, PredictionRequest, missing_rates=(0.05, 0.10), sample_rows=100, random_seed=17
    )
    assert result["rows_accepted_with_missing_features"].eq(0).all()
    assert result["rows_rejected_by_serving_schema"].eq(
        result["rows_with_at_least_one_missing_feature"]
    ).all()
    assert result["predictions_produced"].eq(0).all()
    assert not result["imputation_applied"].any()


def test_continuous_input_perturbation_does_not_change_ordinal_or_category_codes() -> None:
    X, y = _synthetic_features(100, seed=12)
    original = X.copy(deep=True)
    estimator = _ProbabilityProbe()
    result = bounded_numeric_input_sensitivity(
        estimator,
        X,
        y,
        continuous_columns=["LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "PAY_AMT2"],
        integer_columns=["AGE"],
        integer_bounds={"AGE": (18, 100)},
        noise_levels=(0.05, 0.10),
        n_repeats=2,
        random_seed=4,
    )
    assert result["noise_bound"].tolist() == [0.05, 0.10]
    assert result["integer_columns_perturbed"].eq("AGE").all()
    assert not result["ordinal_and_categorical_codes_perturbed"].any()
    pd.testing.assert_frame_equal(X, original)
    for scored in estimator.seen[1:]:
        pd.testing.assert_series_equal(scored["EDUCATION"], original["EDUCATION"], check_names=True)
        for column in [f"PAY_{i}" for i in range(1, 7)]:
            pd.testing.assert_series_equal(scored[column], original[column], check_names=True)
        assert scored["AGE"].between(18, 100).all()


def test_statsmodels_challenger_preprocessing_is_train_only() -> None:
    rng = np.random.default_rng(2026)
    rows = 900
    X = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(180_000, 60_000, rows),
            "EDUCATION": rng.choice([1, 2, 3, 4], rows),
            "AGE": rng.integers(21, 70, rows),
            "PAY_1": rng.choice([-2, -1, 0, 1, 2, 3], rows),
            "BILL_AMT1": rng.normal(50_000, 20_000, rows),
        }
    )
    logit = (
        -1.8 + 0.5 * X.PAY_1.clip(lower=0)
        - 0.000003 * X.LIMIT_BAL
        + 0.15 * (X.EDUCATION == 3).astype(float)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)
    X_train, X_val = X.iloc[:700].copy(), X.iloc[700:].copy()
    y_train, y_val = y[:700], y[700:]
    first = fit_statsmodels_logistic_challenger(X_train, y_train, X_val, y_val)
    second = fit_statsmodels_logistic_challenger(X_train, y_train, X_val, 1 - y_val)
    np.testing.assert_allclose(first["model"].params, second["model"].params, rtol=0, atol=0)
    np.testing.assert_allclose(first["validation_probability"], second["validation_probability"], rtol=0, atol=0)
    assert first["metrics"]["development_code_imported"] is False
    assert first["metrics"]["validation_used_for_fit"] is False
    assert first["metrics"]["test_data_used"] is False


def test_independent_challenger_contains_no_development_imports() -> None:
    source_root = Path(__file__).resolve().parents[2]
    target = source_root / "src" / "validation" / "challenge.py"
    tree = ast.parse(target.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any(name == "development" or name.startswith("development.") for name in imported)
