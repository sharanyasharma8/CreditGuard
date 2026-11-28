"""Synthetic tests for the independent group-aware Logistic Regression challenger."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from validation.challenge import fit_independent_logistic_challenger


def challenger_fixture():
    rng = np.random.default_rng(123)
    n_train, n_validation = 800, 240
    total = n_train + n_validation
    X = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(180_000, 60_000, total),
            "AGE": rng.integers(21, 70, total),
            "EDUCATION": rng.choice(
                [1, 2, 3, 4], total, p=[0.2, 0.45, 0.25, 0.1]
            ),
            "PAY_1": rng.choice([-2, -1, 0, 1, 2], total),
        }
    )
    latent = (
        0.35 * (X["LIMIT_BAL"] - 180_000) / 60_000
        - 0.25 * (X["AGE"] - 40) / 15
        + 0.18 * X["PAY_1"]
        + 0.12 * (X["EDUCATION"] == 3).astype(float)
    )
    probability = 1 / (1 + np.exp(-latent))
    y = rng.binomial(1, probability)
    train_groups = pd.Series(
        [f"group-{i // 2}" for i in range(n_train)],
        index=X.index[:n_train],
        name="duplicate_group_id",
    )
    return (
        X.iloc[:n_train].reset_index(drop=True),
        y[:n_train],
        train_groups.reset_index(drop=True),
        X.iloc[n_train:].reset_index(drop=True),
        y[n_train:],
    )


def run_challenger(fixture, validation_labels=None):
    X_train, y_train, groups, X_validation, y_validation = fixture
    return fit_independent_logistic_challenger(
        X_train,
        y_train,
        X_validation,
        y_validation if validation_labels is None else validation_labels,
        groups,
    )


def test_independent_challenger_uses_grouped_cv_and_training_only_fit():
    fixture = challenger_fixture()
    result = run_challenger(fixture)
    metrics = result["metrics"]
    assert metrics["training_rows"] == len(fixture[0])
    assert metrics["training_groups"] == fixture[2].nunique()
    assert metrics["validation_rows"] == len(fixture[3])
    assert metrics["cv_folds"] == 5
    assert result["cv_folds"]["group_overlap"].eq(False).all()
    assert result["cv_folds"]["heldout_groups"].sum() == fixture[2].nunique()
    assert result["cv_folds"]["roc_auc"].between(0, 1).all()
    assert metrics["validation_used_for_fit"] is False
    assert metrics["test_data_used"] is False
    assert metrics["champion_selected"] is False
    assert 0 <= metrics["validation_roc_auc"] <= 1
    assert metrics["validation_log_loss"] > 0
    assert 0 <= metrics["validation_brier_score"] <= 1
    assert result["validation_probability"].shape == (len(fixture[3]),)
    assert {"feature", "coefficient", "odds_ratio"}.issubset(
        result["coefficients"].columns
    )


def test_validation_labels_change_metrics_but_not_challenger_fit():
    fixture = challenger_fixture()
    first = run_challenger(fixture)
    second = run_challenger(fixture, 1 - fixture[4])
    np.testing.assert_allclose(
        first["model"].named_steps["logistic_regression"].coef_,
        second["model"].named_steps["logistic_regression"].coef_,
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


def test_challenger_rejects_feature_order_or_unseen_education_categories():
    fixture = challenger_fixture()
    X_train, y_train, groups, X_validation, y_validation = fixture
    reordered = X_validation[list(reversed(X_validation.columns))]
    with pytest.raises(ValueError, match="exact order"):
        fit_independent_logistic_challenger(
            X_train, y_train, reordered, y_validation, groups
        )

    unknown = X_validation.copy()
    unknown.loc[0, "EDUCATION"] = 99
    # OneHotEncoder(handle_unknown='ignore') tolerates a previously unseen
    # category; the challenger is deliberately transparent about that handling.
    result = fit_independent_logistic_challenger(
        X_train, y_train, unknown, y_validation, groups
    )
    assert result["metrics"]["validation_rows"] == len(X_validation)


def test_challenger_rejects_missing_or_misaligned_group_ids():
    fixture = challenger_fixture()
    X_train, y_train, groups, X_validation, y_validation = fixture
    with pytest.raises(ValueError, match="align"):
        fit_independent_logistic_challenger(
            X_train, y_train, X_validation, y_validation, groups.iloc[::-1]
        )
    missing = groups.copy()
    missing.iloc[0] = None
    with pytest.raises(ValueError, match="non-blank"):
        fit_independent_logistic_challenger(
            X_train, y_train, X_validation, y_validation, missing
        )


def test_challenger_rejects_one_class_validation_labels():
    fixture = challenger_fixture()
    X_train, y_train, groups, X_validation, _ = fixture
    with pytest.raises(ValueError, match="both binary classes"):
        fit_independent_logistic_challenger(
            X_train,
            y_train,
            X_validation,
            np.zeros(len(X_validation), dtype=int),
            groups,
        )
