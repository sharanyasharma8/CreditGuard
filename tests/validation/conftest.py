"""Reusable deterministic synthetic fixtures for independent validation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class SignalProbabilityEstimator:
    """Small deterministic probability model used only by synthetic tests."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = np.asarray(X["signal"], dtype=float)
        risk = 1.0 / (1.0 + np.exp(-3.0 * score))
        return np.column_stack([1.0 - risk, risk])


class NegativeRepaymentEstimator:
    """Synthetic model whose risk falls as the repayment code increases."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = -np.asarray(X["PAY_1"], dtype=float)
        risk = 1.0 / (1.0 + np.exp(-score))
        return np.column_stack([1.0 - risk, risk])


@pytest.fixture
def synthetic_validation_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    rng = np.random.default_rng(2026)
    signal = np.linspace(-2.5, 2.5, 120)
    X = pd.DataFrame({
        "signal": signal,
        "noise": rng.normal(size=len(signal)),
        "LIMIT_BAL": rng.uniform(10_000, 300_000, size=len(signal)),
        "AGE": rng.integers(21, 70, size=len(signal)),
    })
    y = pd.Series((signal > 0).astype(int), name="default")
    probability = 1.0 / (1.0 + np.exp(-3.0 * signal))
    return X, y, probability


@pytest.fixture
def signal_estimator() -> SignalProbabilityEstimator:
    return SignalProbabilityEstimator()


@pytest.fixture
def fairness_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    labels = []
    probabilities = []
    decisions = []
    sex = []
    marriage = []
    ages = []
    for age in (25, 35, 45, 55):
        for gender in (1, 2):
            for label in (0, 1):
                labels.append(label)
                sex.append(gender)
                marriage.append(1 if gender == 1 else 2)
                ages.append(age)
                if label == 1:
                    probability = 0.8
                else:
                    probability = 0.2 if gender == 1 else 0.7
                probabilities.append(probability)
                decisions.append(int(probability >= 0.5))
    sensitive = pd.DataFrame({"SEX": sex, "MARRIAGE": marriage, "AGE": ages})
    return (
        np.asarray(labels, dtype=int),
        np.asarray(probabilities, dtype=float),
        np.asarray(decisions, dtype=int),
        sensitive,
    )



@pytest.fixture
def negative_repayment_estimator() -> NegativeRepaymentEstimator:
    return NegativeRepaymentEstimator()
