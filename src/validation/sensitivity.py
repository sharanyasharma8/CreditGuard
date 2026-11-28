"""Training/validation-only robustness and stress experiments."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validation.performance import PerformanceInputError, calculate_performance


def _validated_target(y: Sequence[int], rows: int, name: str) -> np.ndarray:
    """Check a binary target without silently truncating non-integer labels."""
    target = np.asarray(y)
    if (
        target.ndim != 1
        or len(target) != rows
        or pd.isna(target).any()
        or not set(np.unique(target)).issubset({0, 1})
        or set(np.unique(target)) != {0, 1}
    ):
        raise PerformanceInputError(
            f"{name} must align with the observations and contain both binary classes."
        )
    return target.astype(int)


def _validated_frame(X: pd.DataFrame, y: Sequence[int], name: str) -> np.ndarray:
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError(f"{name} features must be a non-empty DataFrame.")
    if X.isna().any().any():
        raise ValueError(f"{name} features must not contain missing values.")
    numeric = X.select_dtypes(include=np.number)
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} numeric features must be finite.")
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError(f"{name} features and labels must have aligned indices.")
    return _validated_target(y, len(X), name)


def _probability(estimator: Any, X: pd.DataFrame, y: Sequence[int]) -> np.ndarray:
    probability = np.asarray(estimator.predict_proba(X), dtype=float)
    if probability.ndim != 2 or probability.shape != (len(X), 2):
        raise ValueError("Estimator must return aligned two-class probabilities.")
    # Reuse the independent metric contract to validate labels and probability range.
    calculate_performance(y, probability[:, 1])
    return probability[:, 1]


def seed_stability(
    estimator_factories: Mapping[str, Callable[[int], Any]],
    X_train: pd.DataFrame, y_train: Sequence[int],
    X_validation: pd.DataFrame, y_validation: Sequence[int],
    *, seeds: Sequence[int] = tuple(range(10)),
) -> pd.DataFrame:
    """Refit each candidate on training data for each of 10 seeds."""
    if len(seeds) != 10:
        raise ValueError("The registered seed-stability experiment requires exactly 10 seeds.")
    train_target = _validated_frame(X_train, y_train, "training")
    validation_target = _validated_frame(X_validation, y_validation, "validation")
    rows = []
    for name, factory in estimator_factories.items():
        for seed in seeds:
            estimator = factory(int(seed))
            estimator.fit(X_train, train_target)
            probability = _probability(estimator, X_validation, validation_target)
            auc = roc_auc_score(validation_target, probability)
            rows.append({"model": name, "seed": int(seed), "validation_auc": float(auc)})
    return pd.DataFrame(rows)


def numeric_input_noise(
    estimator: Any, X: pd.DataFrame, y: Sequence[int],
    *, levels: Sequence[float] = (0.05, 0.10), random_seed: int = 42,
) -> pd.DataFrame:
    """Perturb numeric features multiplicatively within requested bounds."""
    target = _validated_frame(X, y, "validation")
    rng = np.random.default_rng(random_seed)
    numeric = list(X.select_dtypes(include=np.number).columns)
    if not numeric:
        raise ValueError("Numeric input noise requires at least one numeric feature.")
    rows = []
    baseline = roc_auc_score(target, _probability(estimator, X, target))
    for level in levels:
        if not 0 < level < 1:
            raise ValueError("Noise bounds must be in (0, 1).")
        sample = X.copy(deep=True)
        multipliers = rng.uniform(1 - level, 1 + level, size=(len(X), len(numeric)))
        sample[numeric] = sample[numeric].astype(float).to_numpy() * multipliers
        auc = roc_auc_score(target, _probability(estimator, sample, target))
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
    target = _validated_frame(X, y, "validation")
    rng = np.random.default_rng(random_seed)
    baseline = roc_auc_score(target, _probability(estimator, X, target))
    rows = []
    for rate in missing_rates:
        if not 0 < rate < 1:
            raise ValueError("Missing rates must be in (0, 1).")
        sample = X.copy(deep=True)
        sample = sample.mask(rng.random(sample.shape) < rate)
        handled = serving_missing_value_rule(sample)
        if (
            not isinstance(handled, pd.DataFrame)
            or handled.isna().any().any()
            or not handled.index.equals(X.index)
            or not handled.columns.equals(X.columns)
        ):
            raise ValueError(
                "Serving rule must preserve the feature index and columns and return complete data."
            )
        _validated_frame(handled, target, "missingness-stressed validation")
        auc = roc_auc_score(target, _probability(estimator, handled, target))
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
    y_raw = np.asarray(y_true)
    p_raw = np.asarray(probability, dtype=float)
    calculate_performance(y_raw, p_raw, threshold)
    y = y_raw.astype(int)
    p = np.clip(p_raw, 1e-6, 1 - 1e-6)
    base = float(y.mean())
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
    y_raw, p = np.asarray(y_true), np.asarray(probability, dtype=float)
    calculate_performance(y_raw, p)
    y = y_raw.astype(int)
    if len(X) != len(y):
        raise ValueError("Covariate slice features and labels must align.")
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
    y_raw, p = np.asarray(y_true), np.asarray(probability, dtype=float)
    calculate_performance(y_raw, p)
    y = y_raw.astype(int)
    if not np.isfinite(false_negative_cost) or not np.isfinite(false_positive_cost):
        raise ValueError("Cost weights must be finite.")
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("Cost weights must be non-negative.")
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
    train_target = _validated_frame(X_train, y_train, "training")
    validation_target = _validated_frame(X_validation, y_validation, "validation")
    if not X_train.columns.equals(X_validation.columns):
        raise ValueError("Training and validation features must have identical ordered columns.")
    rows = []
    for parameters in parameter_grid:
        estimator = estimator_factory(parameters)
        estimator.fit(X_train, train_target)
        probability = _probability(estimator, X_validation, validation_target)
        rows.append({
            **dict(parameters),
            "validation_auc": float(roc_auc_score(validation_target, probability)),
        })
    return pd.DataFrame(rows)



def bounded_monetary_noise_sensitivity(
    estimator: Any,
    X: pd.DataFrame,
    y: Sequence[int],
    *,
    monetary_columns: Sequence[str],
    noise_levels: Sequence[float] = (0.05, 0.10),
    n_repeats: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Stress validation monetary inputs with bounded multiplicative noise only.

    Applies independent factors in [1-level, 1+level] to the supplied monetary
    columns. Categorical codes, age and sensitive attributes are untouched.
    This is a measurement-perturbation sensitivity test, not a missingness or
    population-shift simulation.
    """
    target = _validated_frame(X, y, "validation")
    columns = list(monetary_columns)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Monetary feature columns must be non-empty and unique.")
    missing = set(columns) - set(X.columns)
    if missing:
        raise ValueError(f"Monetary feature columns are not present: {sorted(missing)}")
    if any(not pd.api.types.is_numeric_dtype(X[column]) for column in columns):
        raise ValueError("All monetary feature columns must be numeric.")
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    levels = tuple(float(value) for value in noise_levels)
    if not levels or any(not 0 < value < 1 for value in levels):
        raise ValueError("Noise levels must be non-empty and in (0, 1).")

    baseline_probability = _probability(estimator, X, target)
    baseline_auc = float(roc_auc_score(target, baseline_probability))
    rng = np.random.default_rng(random_seed)
    rows = []
    for level in levels:
        auc_values = []
        for repeat in range(n_repeats):
            stressed = X.copy(deep=True)
            factors = rng.uniform(
                1 - level, 1 + level, size=(len(X), len(columns))
            )
            for position, column in enumerate(columns):
                stressed[column] = (
                    stressed[column].to_numpy(dtype=float) * factors[:, position]
                )
            stressed_probability = _probability(estimator, stressed, target)
            auc_values.append(float(roc_auc_score(target, stressed_probability)))
        rows.append(
            {
                "noise_bound": level,
                "repeats": int(n_repeats),
                "baseline_validation_auc": baseline_auc,
                "stressed_auc_mean": float(np.mean(auc_values)),
                "stressed_auc_std": float(np.std(auc_values, ddof=1))
                if n_repeats > 1
                else 0.0,
                "stressed_auc_min": float(np.min(auc_values)),
                "stressed_auc_max": float(np.max(auc_values)),
                "mean_auc_change": float(np.mean(auc_values) - baseline_auc),
                "monetary_columns_perturbed": ";".join(columns),
                "categorical_age_and_sensitive_columns_perturbed": False,
            }
        )
    return pd.DataFrame(rows)
