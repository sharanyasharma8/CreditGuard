"""Training/validation-only robustness and stress experiments."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validation.performance import calculate_performance


def seed_stability(
    estimator_factories: Mapping[str, Callable[[int], Any]],
    X_train: pd.DataFrame, y_train: Sequence[int],
    X_validation: pd.DataFrame, y_validation: Sequence[int],
    *, seeds: Sequence[int] = tuple(range(10)),
) -> pd.DataFrame:
    """Refit each candidate on training data for each of 10 seeds."""
    if len(seeds) != 10:
        raise ValueError("The registered seed-stability experiment requires exactly 10 seeds.")
    rows = []
    for name, factory in estimator_factories.items():
        for seed in seeds:
            estimator = factory(int(seed))
            estimator.fit(X_train, np.asarray(y_train, dtype=int))
            auc = roc_auc_score(y_validation, estimator.predict_proba(X_validation)[:, 1])
            rows.append({"model": name, "seed": int(seed), "validation_auc": float(auc)})
    return pd.DataFrame(rows)


def numeric_input_noise(
    estimator: Any, X: pd.DataFrame, y: Sequence[int],
    *, levels: Sequence[float] = (0.05, 0.10), random_seed: int = 42,
) -> pd.DataFrame:
    """Perturb numeric features multiplicatively within requested bounds."""
    rng = np.random.default_rng(random_seed)
    numeric = list(X.select_dtypes(include=np.number).columns)
    rows = []
    baseline = roc_auc_score(y, estimator.predict_proba(X)[:, 1])
    for level in levels:
        if not 0 < level < 1:
            raise ValueError("Noise bounds must be in (0, 1).")
        sample = X.copy(deep=True)
        multipliers = rng.uniform(1 - level, 1 + level, size=(len(X), len(numeric)))
        sample.loc[:, numeric] = sample[numeric].to_numpy() * multipliers
        auc = roc_auc_score(y, estimator.predict_proba(sample)[:, 1])
        rows.append({
            "noise_bound": float(level), "baseline_validation_auc": float(baseline),
            "stressed_validation_auc": float(auc), "auc_change": float(auc - baseline),
        })
    return pd.DataFrame(rows)


def missingness_stress(
    estimator: Any, X: pd.DataFrame, y: Sequence[int],
    *, missing_rates: Sequence[float] = (0.05, 0.10),
    serving_missing_value_rule: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Apply an explicitly supplied serving rule; refuses to invent imputation."""
    if serving_missing_value_rule is None:
        raise ValueError(
            "Missingness stress is blocked: serving has not documented a missing-value rule."
        )
    rng = np.random.default_rng(random_seed)
    baseline = roc_auc_score(y, estimator.predict_proba(X)[:, 1])
    rows = []
    for rate in missing_rates:
        if not 0 < rate < 1:
            raise ValueError("Missing rates must be in (0, 1).")
        sample = X.copy(deep=True)
        sample = sample.mask(rng.random(sample.shape) < rate)
        handled = serving_missing_value_rule(sample)
        if not isinstance(handled, pd.DataFrame) or handled.isna().any().any():
            raise ValueError("Serving missing-value rule must return a complete DataFrame.")
        auc = roc_auc_score(y, estimator.predict_proba(handled)[:, 1])
        rows.append({
            "missing_rate": float(rate), "baseline_validation_auc": float(baseline),
            "stressed_validation_auc": float(auc), "auc_change": float(auc - baseline),
        })
    return pd.DataFrame(rows)


def prior_shift_stress(
    y_true: Sequence[int], probability: Sequence[float],
    target_prevalences: Sequence[float] = (0.15, 0.22, 0.30), threshold: float = 0.5,
) -> pd.DataFrame:
    """Apply prior-probability odds adjustment; no resampling or test observations."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    base = float(y.mean())
    if base <= 0 or base >= 1:
        raise ValueError("Observed labels must include both classes.")
    odds = p / (1 - p)
    rows = []
    for prevalence in target_prevalences:
        if not 0 < prevalence < 1:
            raise ValueError("Target prevalences must be in (0, 1).")
        adjusted_odds = odds * (prevalence / (1 - prevalence)) / (base / (1 - base))
        adjusted = adjusted_odds / (1 + adjusted_odds)
        rows.append({"target_prevalence": float(prevalence),
                     **calculate_performance(y, adjusted, threshold)})
    return pd.DataFrame(rows)


def covariate_shift_slices(
    y_true: Sequence[int], probability: Sequence[float], X: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate the upper quartile of LIMIT_BAL and AGE in validation observations."""
    y, p = np.asarray(y_true, dtype=int), np.asarray(probability, dtype=float)
    rows = []
    for feature in ("LIMIT_BAL", "AGE"):
        if feature not in X:
            raise ValueError(f"Required covariate not found: {feature}")
        cutoff = float(X[feature].quantile(0.75))
        mask = X[feature].to_numpy() >= cutoff
        auc = (
            float(roc_auc_score(y[mask], p[mask]))
            if mask.sum() and len(np.unique(y[mask])) == 2 else float("nan")
        )
        rows.append({
            "slice": f"top_quartile_{feature}", "cutoff": cutoff,
            "observations": int(mask.sum()), "validation_auc": auc,
        })
    return pd.DataFrame(rows)


def threshold_sweep(
    y_true: Sequence[int], probability: Sequence[float],
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.1, 1.0, 0.1), 1)),
    *, false_negative_cost: float = 5.0, false_positive_cost: float = 1.0,
) -> pd.DataFrame:
    """Calculate threshold trade-offs and costs using the registered cost weights."""
    y, p = np.asarray(y_true, dtype=int), np.asarray(probability, dtype=float)
    rows = []
    for threshold in thresholds:
        metrics = calculate_performance(y, p, float(threshold))
        cost = (
            metrics["fn"] * false_negative_cost + metrics["fp"] * false_positive_cost
        ) / len(y)
        rows.append({
            **metrics, "false_negative_cost": false_negative_cost,
            "false_positive_cost": false_positive_cost, "average_cost": float(cost),
        })
    return pd.DataFrame(rows)


def hyperparameter_sensitivity(
    estimator_factory: Callable[[Mapping[str, Any]], Any],
    parameter_grid: Sequence[Mapping[str, Any]],
    X_train: pd.DataFrame, y_train: Sequence[int],
    X_validation: pd.DataFrame, y_validation: Sequence[int],
) -> pd.DataFrame:
    """Refit configured parameter combinations using training only; score validation."""
    rows = []
    for parameters in parameter_grid:
        estimator = estimator_factory(parameters)
        estimator.fit(X_train, np.asarray(y_train, dtype=int))
        probability = estimator.predict_proba(X_validation)[:, 1]
        rows.append({
            **dict(parameters), "validation_auc": float(
                roc_auc_score(y_validation, probability)
            ),
        })
    return pd.DataFrame(rows)
