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


def prior_shift_probability_scenarios(
    y_true: Sequence[int],
    probability: Sequence[float],
    target_prevalences: Sequence[float] = (0.15, 0.22, 0.30),
) -> pd.DataFrame:
    """Re-express validation odds under prior-probability-shift assumptions.

    No new outcomes are generated. The observed validation labels are used only
    to establish the reference prevalence and baseline AUC; the class-conditional
    feature/score distributions are assumed unchanged.
    """
    y = _validated_target(y_true, len(y_true), "validation")
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1 or len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Validation probabilities must be finite and aligned.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Validation probabilities must lie in [0, 1].")
    base = float(y.mean())
    if not 0 < base < 1:
        raise ValueError("Reference validation prevalence must be in (0, 1).")
    clipped = np.clip(p, 1e-8, 1 - 1e-8)
    odds = clipped / (1 - clipped)
    baseline_auc = float(roc_auc_score(y, p))
    rows = []
    for prevalence in target_prevalences:
        target = float(prevalence)
        if not 0 < target < 1:
            raise ValueError("Target prevalences must be in (0, 1).")
        offset = float(np.log(target / (1 - target)) - np.log(base / (1 - base)))
        adjusted_odds = odds * np.exp(offset)
        adjusted = adjusted_odds / (1 + adjusted_odds)
        rows.append(
            {
                "reference_validation_prevalence": base,
                "assumed_target_prevalence": target,
                "log_odds_offset": offset,
                "adjusted_mean_predicted_probability": float(adjusted.mean()),
                "adjusted_median_predicted_probability": float(np.median(adjusted)),
                "adjusted_p05_predicted_probability": float(np.quantile(adjusted, 0.05)),
                "adjusted_p95_predicted_probability": float(np.quantile(adjusted, 0.95)),
                "reference_validation_auc": baseline_auc,
                "rank_auc_after_monotone_prior_adjustment": float(roc_auc_score(y, adjusted)),
                "monotone_rank_order_preserved": bool(
                    np.array_equal(
                        np.argsort(p, kind="mergesort"),
                        np.argsort(adjusted, kind="mergesort"),
                    )
                ),
                "assumption": "P(X|Y) unchanged; only prior odds shift",
                "target_population_outcomes_observed": False,
            }
        )
    return pd.DataFrame(rows)


def covariate_shift_weighted_metrics(
    y_true: Sequence[int],
    probability: Sequence[float],
    X: pd.DataFrame,
    scenario_weights: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Score explicit X-only importance weights on the observed validation rows.

    This is a deterministic reweighting sensitivity, not a newly observed cohort
    or a causal estimate. No feature values or labels are refitted or resampled.
    """
    from sklearn.metrics import brier_score_loss, log_loss

    y = _validated_target(y_true, len(X), "validation")
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1 or len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Probabilities must be finite and aligned with validation rows.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1].")
    if X.empty or X.isna().any().any():
        raise ValueError("Covariate-shift weights require complete validation features.")
    rows = []
    for name, raw_weights in scenario_weights.items():
        weights = np.asarray(raw_weights, dtype=float)
        if (
            weights.ndim != 1
            or len(weights) != len(X)
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError(f"Scenario {name} weights must be finite, positive and aligned.")
        normalized = weights / weights.sum()
        rows.append(
            {
                "scenario": str(name),
                "observations": int(len(y)),
                "weighted_target_prevalence": float(np.average(y, weights=weights)),
                "weighted_mean_predicted_probability": float(np.average(p, weights=weights)),
                "weighted_roc_auc": float(roc_auc_score(y, p, sample_weight=weights)),
                "weighted_brier_score": float(
                    brier_score_loss(y, p, sample_weight=weights)
                ),
                "weighted_log_loss": float(
                    log_loss(y, p, sample_weight=weights, labels=[0, 1])
                ),
                "effective_sample_size": float(1.0 / np.sum(normalized**2)),
                "minimum_weight": float(weights.min()),
                "maximum_weight": float(weights.max()),
                "assumption": "importance weights depend on X only; P(Y|X) is stable",
                "new_population_outcomes_observed": False,
            }
        )
    return pd.DataFrame(rows)


def missingness_policy_scenarios(
    X: pd.DataFrame,
    request_model: Any,
    *,
    missing_rates: Sequence[float] = (0.05, 0.10),
    sample_rows: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Apply random missing-cell scenarios through the actual Pydantic request schema.

    Only rows accepted in their complete form enter the experiment. Every row
    with at least one masked required feature is expected to be rejected. The
    function deliberately produces no predictions and performs no imputation.
    """
    from pydantic import ValidationError

    if not isinstance(X, pd.DataFrame) or X.empty or X.isna().any().any():
        raise ValueError("Missingness policy test requires complete validation features.")
    columns = list(X.columns)
    valid_positions = []
    for position, row in enumerate(X.itertuples(index=False, name=None)):
        payload = dict(zip(columns, row, strict=True))
        try:
            request_model.model_validate(payload)
        except ValidationError:
            continue
        valid_positions.append(position)
    if not valid_positions:
        raise ValueError("No complete validation rows satisfy the serving request schema.")
    selected = np.asarray(valid_positions[:sample_rows], dtype=int)
    base = X.iloc[selected].reset_index(drop=True)
    rows = []
    for rate in missing_rates:
        value = float(rate)
        if not 0 < value < 1:
            raise ValueError("Missing-cell rates must be in (0, 1).")
        rng = np.random.default_rng(random_seed + int(round(value * 1000)))
        mask = rng.random(base.shape) < value
        rejected = 0
        accepted_with_missing = 0
        rows_with_missing = 0
        validation_errors = 0
        for row_position in range(len(base)):
            row_mask = mask[row_position]
            if not row_mask.any():
                continue
            rows_with_missing += 1
            payload = base.iloc[row_position].to_dict()
            for column in np.asarray(columns)[row_mask]:
                payload[str(column)] = None
            try:
                request_model.model_validate(payload)
            except ValidationError:
                rejected += 1
            except Exception:
                validation_errors += 1
            else:
                accepted_with_missing += 1
        rows.append(
            {
                "missing_cell_rate": value,
                "complete_rows_considered": int(len(base)),
                "rows_with_at_least_one_missing_feature": int(rows_with_missing),
                "rows_rejected_by_serving_schema": int(rejected),
                "rows_accepted_with_missing_features": int(accepted_with_missing),
                "unexpected_validation_errors": int(validation_errors),
                "predictions_produced": 0,
                "imputation_applied": False,
                "policy": "fail-closed request validation; required feature fields",
            }
        )
    return pd.DataFrame(rows)


def bounded_numeric_input_sensitivity(
    estimator: Any,
    X: pd.DataFrame,
    y_true: Sequence[int],
    *,
    continuous_columns: Sequence[str],
    integer_columns: Sequence[str] = (),
    noise_levels: Sequence[float] = (0.05, 0.10),
    n_repeats: int = 10,
    random_seed: int = 42,
    integer_bounds: Mapping[str, tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Stress continuous inputs by bounded multiplicative noise without corrupting codes.

    Continuous amounts are multiplied by independent U(1-bound, 1+bound) factors.
    Integer-valued continuous measures (e.g. AGE) are perturbed by the same factor,
    rounded to the nearest integer and clipped to the explicitly supplied valid
    bounds. Ordinal repayment and categorical education codes are not perturbed.
    """
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a non-empty DataFrame.")
    if y_true is None or len(y_true) != len(X):
        raise ValueError("y_true must align with X.")
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    continuous = list(continuous_columns)
    integer = list(integer_columns)
    selected = continuous + integer
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(
            "Continuous and integer perturbation columns must be non-empty and unique."
        )
    missing = set(selected) - set(X.columns)
    if missing:
        raise ValueError(f"Perturbation columns are missing: {sorted(missing)}")
    if X[selected].isna().any().any():
        raise ValueError("Perturbation inputs must be complete.")
    values = X[selected].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Perturbation inputs must be finite.")
    bounds = integer_bounds or {}
    for column in integer:
        if column not in bounds or bounds[column][0] >= bounds[column][1]:
            raise ValueError(f"Explicit valid integer bounds are required for {column}.")

    baseline = np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    baseline_auc = float(roc_auc_score(y_true, baseline))
    rng = np.random.default_rng(random_seed)
    rows = []
    for bound in noise_levels:
        level = float(bound)
        if not 0 < level < 1:
            raise ValueError("Noise bounds must be between zero and one.")
        scores = []
        for _ in range(n_repeats):
            stressed = X.copy(deep=True)
            for column in continuous:
                factors = rng.uniform(1 - level, 1 + level, size=len(X))
                stressed[column] = X[column].to_numpy(dtype=float) * factors
            for column in integer:
                factors = rng.uniform(1 - level, 1 + level, size=len(X))
                lower, upper = bounds[column]
                stressed[column] = np.clip(
                    np.rint(X[column].to_numpy(dtype=float) * factors), lower, upper
                ).astype(int)
            scores.append(
                float(roc_auc_score(y_true, estimator.predict_proba(stressed)[:, 1]))
            )
        rows.append(
            {
                "noise_bound": level,
                "repeats": int(n_repeats),
                "baseline_validation_auc": baseline_auc,
                "stressed_auc_mean": float(np.mean(scores)),
                "stressed_auc_std": float(np.std(scores, ddof=1)) if n_repeats > 1 else 0.0,
                "stressed_auc_min": float(np.min(scores)),
                "stressed_auc_max": float(np.max(scores)),
                "mean_auc_change": float(np.mean(scores) - baseline_auc),
                "continuous_columns_perturbed": ";".join(continuous),
                "integer_columns_perturbed": ";".join(integer),
                "ordinal_and_categorical_codes_perturbed": False,
            }
        )
    return pd.DataFrame(rows)
