"""Synthetic tests for the independent training-only Logistic Regression challenger."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation.challenge import fit_independent_logistic_challenger


def challenger_fixture():
    rng = np.random.default_rng(123)
    n_train, n_validation = 600, 200
    total = n_train + n_validation
    X = pd.DataFrame({
        "LIMIT_BAL": rng.normal(180_000, 60_000, total),
        "AGE": rng.integers(21, 70, total),
        "EDUCATION": rng.choice([1, 2, 3, 4], total, p=[0.2, 0.45, 0.25, 0.1]),
        "PAY_1": rng.choice([-2, -1, 0, 1, 2], total),
    })
    latent = (
        0.35 * (X["LIMIT_BAL"] - 180_000) / 60_000
        - 0.25 * (X["AGE"] - 40) / 15
        + 0.18 * X["PAY_1"]
        + 0.12 * (X["EDUCATION"] == 3).astype(float)
    )
    probability = 1 / (1 + np.exp(-latent))
    y = rng.binomial(1, probability)
    return (
        X.iloc[:n_train].reset_index(drop=True),
        y[:n_train],
        X.iloc[n_train:].reset_index(drop=True),
        y[n_train:],
    )


def test_independent_logistic_challenger_fits_training_only_and_scores_validation():
    X_train, y_train, X_validation, y_validation = challenger_fixture()
    result = fit_independent_logistic_challenger(
        X_train, y_train, X_validation, y_validation
    )
    metrics = result["metrics"]
    assert metrics["training_rows"] == len(X_train)
    assert metrics["validation_rows"] == len(X_validation)
    assert metrics["validation_used_for_fit"] is False
    assert metrics["fit_method"].startswith("statsmodels.Logit")
    assert 0 <= metrics["validation_roc_auc"] <= 1
    assert metrics["validation_log_loss"] > 0
    assert 0 <= metrics["validation_brier_score"] <= 1
    assert result["validation_probability"].shape == (len(X_validation),)
    assert {"feature", "coefficient", "odds_ratio", "p_value"}.issubset(
        result["coefficients"].columns
    )


def test_validation_labels_change_metrics_but_not_challenger_fit():
    X_train, y_train, X_validation, y_validation = challenger_fixture()
    first = fit_independent_logistic_challenger(
        X_train, y_train, X_validation, y_validation
    )
    second = fit_independent_logistic_challenger(
        X_train, y_train, X_validation, 1 - y_validation
    )
    np.testing.assert_allclose(
        first["model"].params.to_numpy(),
        second["model"].params.to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        first["validation_probability"],
        second["validation_probability"],
        rtol=0,
        atol=1e-12,
    )
    assert (
        first["metrics"]["validation_roc_auc"]
        != second["metrics"]["validation_roc_auc"]
    )


def test_challenger_rejects_feature_order_or_unknown_education_categories():
    X_train, y_train, X_validation, y_validation = challenger_fixture()
    reversed_features = X_validation[list(reversed(X_validation.columns))]
    with pytest.raises(ValueError, match="exact order"):
        fit_independent_logistic_challenger(
            X_train, y_train, reversed_features, y_validation
        )

    unknown = X_validation.copy()
    unknown.loc[0, "EDUCATION"] = 99
    with pytest.raises(ValueError, match="absent from training"):
        fit_independent_logistic_challenger(
            X_train, y_train, unknown, y_validation
        )


def test_challenger_rejects_one_class_validation_labels():
    X_train, y_train, X_validation, _ = challenger_fixture()
    with pytest.raises(ValueError, match="both binary classes"):
        fit_independent_logistic_challenger(
            X_train, y_train, X_validation, np.zeros(len(X_validation), dtype=int)
        )
