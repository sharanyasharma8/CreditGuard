"""Reference-anchored distribution diagnostics for governed monitoring batches.

PSI remains implemented in :mod:`monitoring.psi`. This module adds a KS
effect-size diagnostic for continuous features and a reference-domain
Jensen-Shannon divergence for ordinal/categorical features.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from monitoring.psi import population_stability_index


def _finite_values(values: object, label: str) -> tuple[np.ndarray, int, int]:
    """Return finite numeric observations and separate missing/infinite counts."""
    try:
        raw = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} distribution contains non-numeric observations.") from error
    missing_count = int(np.isnan(raw).sum())
    infinite_count = int(np.isinf(raw).sum())
    finite = raw[np.isfinite(raw)]
    return finite, missing_count, infinite_count


def _validate_epsilon(epsilon: float) -> float:
    if isinstance(epsilon, bool) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive number.")
    return float(epsilon)


def kolmogorov_smirnov_statistic(
    reference: object,
    current: object,
    *,
    method: str = "auto",
) -> tuple[float, float]:
    """Return the two-sample KS statistic and p-value on finite observations.

    The statistic is the effect-size diagnostic. The p-value is reported for
    context only and is not mapped to an alert, approval, rejection or action.
    """
    reference_values, _, _ = _finite_values(reference, "Reference")
    current_values, _, _ = _finite_values(current, "Current")
    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("KS comparison requires finite observations in both batches.")
    if method not in {"auto", "exact", "asymp"}:
        raise ValueError("KS method must be one of: auto, exact, asymp.")
    result = ks_2samp(
        reference_values,
        current_values,
        alternative="two-sided",
        method=method,
    )
    return float(result.statistic), float(result.pvalue)


def _jensen_shannon_from_counts(
    reference_counts: np.ndarray,
    current_counts: np.ndarray,
    epsilon: float,
) -> float:
    """Calculate base-2 Jensen-Shannon divergence with additive smoothing."""
    epsilon = _validate_epsilon(epsilon)
    reference = (reference_counts + epsilon) / (
        reference_counts.sum() + epsilon * reference_counts.size
    )
    current = (current_counts + epsilon) / (
        current_counts.sum() + epsilon * current_counts.size
    )
    midpoint = 0.5 * (reference + current)
    reference_term = np.sum(reference * np.log2(reference / midpoint))
    current_term = np.sum(current * np.log2(current / midpoint))
    return float(max(0.5 * (reference_term + current_term), 0.0))


def jensen_shannon_divergence(
    reference: object,
    current: object,
    *,
    epsilon: float = 1e-6,
) -> tuple[float, list[float], int]:
    """Compare categories on the reference domain plus one explicit unseen bin.

    The return tuple contains divergence, sorted unseen category values, and
    the number of current observations assigned to the unseen-category bin.
    """
    reference_values, _, _ = _finite_values(reference, "Reference")
    current_values, _, _ = _finite_values(current, "Current")
    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("Jensen-Shannon comparison requires finite observations in both batches.")
    epsilon = _validate_epsilon(epsilon)
    categories = np.unique(reference_values)
    unseen_mask = ~np.isin(current_values, categories)
    reference_counts = np.asarray(
        [np.count_nonzero(reference_values == category) for category in categories]
        + [0],
        dtype=float,
    )
    current_counts = np.asarray(
        [np.count_nonzero(current_values == category) for category in categories]
        + [int(unseen_mask.sum())],
        dtype=float,
    )
    divergence = _jensen_shannon_from_counts(
        reference_counts,
        current_counts,
        epsilon,
    )
    unseen_categories = np.unique(current_values[unseen_mask]).astype(float).tolist()
    return divergence, unseen_categories, int(unseen_mask.sum())


def _metric_status(
    reference_size: int,
    current_size: int,
    *,
    minimum_reference_samples: int,
    minimum_current_samples: int,
) -> str:
    if reference_size == 0:
        return "inconclusive_no_finite_reference_support"
    if current_size == 0:
        return "inconclusive_no_finite_current_support"
    if (
        reference_size < minimum_reference_samples
        or current_size < minimum_current_samples
    ):
        return "inconclusive_insufficient_sample_support"
    return "calculated"


def build_distribution_diagnostics(
    reference: Any,
    current: Any,
    *,
    feature_columns: Sequence[str],
    categorical_features: Sequence[str],
    score_column: str,
    minimum_reference_samples: int,
    minimum_current_samples: int,
    psi_bins: int,
    epsilon: float,
    ks_method: str,
    psi_thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    """Build reference-anchored PSI, KS and categorical JS metric records."""
    if (
        isinstance(minimum_reference_samples, bool)
        or not isinstance(minimum_reference_samples, int)
        or minimum_reference_samples < 1
    ):
        raise ValueError("minimum_reference_samples must be a positive integer.")
    if (
        isinstance(minimum_current_samples, bool)
        or not isinstance(minimum_current_samples, int)
        or minimum_current_samples < 1
    ):
        raise ValueError("minimum_current_samples must be a positive integer.")
    if isinstance(psi_bins, bool) or not isinstance(psi_bins, int) or psi_bins < 2:
        raise ValueError("psi_bins must be an integer of at least 2.")
    epsilon = _validate_epsilon(epsilon)
    if ks_method not in {"auto", "exact", "asymp"}:
        raise ValueError("KS method must be one of: auto, exact, asymp.")
    if not set(categorical_features).issubset(set(feature_columns)):
        raise ValueError("Categorical diagnostic features must be model features.")

    records: list[dict[str, Any]] = []
    all_features = [*feature_columns, score_column]
    for feature in all_features:
        is_categorical = feature in categorical_features
        feature_type = "categorical_ordinal" if is_categorical else (
            "continuous_score" if feature == score_column else "continuous"
        )
        reference_values, reference_missing, reference_infinite = _finite_values(
            reference[feature],
            f"Reference {feature}",
        )
        current_values, current_missing, current_infinite = _finite_values(
            current[feature],
            f"Current {feature}",
        )
        status = _metric_status(
            int(reference_values.size),
            int(current_values.size),
            minimum_reference_samples=minimum_reference_samples,
            minimum_current_samples=minimum_current_samples,
        )
        status_with_exclusions = (
            "calculated_with_nonfinite_exclusions"
            if status == "calculated"
            and (reference_missing or reference_infinite or current_missing or current_infinite)
            else status
        )
        common: dict[str, Any] = {
            "feature": feature,
            "feature_type": feature_type,
            "reference_rows": int(len(reference[feature])),
            "current_rows": int(len(current[feature])),
            "reference_sample_size": int(reference_values.size),
            "current_sample_size": int(current_values.size),
            "reference_missing_count": reference_missing,
            "reference_infinite_count": reference_infinite,
            "current_missing_count": current_missing,
            "current_infinite_count": current_infinite,
            "status": status_with_exclusions,
            "limitations": [
                "Batch distribution comparison only; no observation-time trend is inferred.",
                "Synthetic shifts demonstrate calculation behavior, not real temporal drift.",
                "A diagnostic is advisory and cannot approve/reject a model, alter policy "
                "or trigger retraining.",
            ],
        }

        metric_names = (
            ("psi", "jensen_shannon_divergence")
            if is_categorical
            else ("psi", "ks_statistic")
        )
        for metric in metric_names:
            record = {
                **common,
                "metric": metric,
                "value": None,
                "p_value": None,
                "configuration": {},
            }
            if metric == "psi":
                record["configuration"] = {
                    "binning": "reference_quantile_edges",
                    "bins": psi_bins,
                    "epsilon": epsilon,
                    "thresholds": {
                        "amber": float(psi_thresholds["amber"]),
                        "red": float(psi_thresholds["red"]),
                        "status": "provisional",
                    },
                }
            elif metric == "ks_statistic":
                record["configuration"] = {
                    "alternative": "two-sided",
                    "method": ks_method,
                    "p_value_interpretation": "descriptive_only_no_decision_threshold",
                }
            else:
                record["configuration"] = {
                    "category_domain": "unique_reference_values_plus_unseen_bucket",
                    "unseen_bucket": "__UNSEEN_CATEGORY__",
                    "log_base": 2,
                    "epsilon": epsilon,
                }
                record["reference_category_count"] = int(
                    np.unique(reference_values).size
                )
                record["unseen_categories"] = []
                record["unseen_category_observation_count"] = 0

            if status == "calculated":
                if metric == "psi":
                    record["value"] = population_stability_index(
                        reference_values,
                        current_values,
                        bins=psi_bins,
                        epsilon=epsilon,
                    )
                elif metric == "ks_statistic":
                    statistic, p_value = kolmogorov_smirnov_statistic(
                        reference_values,
                        current_values,
                        method=ks_method,
                    )
                    record["value"] = statistic
                    record["p_value"] = p_value
                else:
                    divergence, unseen, unseen_count = jensen_shannon_divergence(
                        reference_values,
                        current_values,
                        epsilon=epsilon,
                    )
                    record["value"] = divergence
                    record["unseen_categories"] = unseen
                    record["unseen_category_observation_count"] = unseen_count
            elif metric == "jensen_shannon_divergence" and current_values.size:
                categories = np.unique(reference_values)
                unseen_mask = ~np.isin(current_values, categories)
                record["unseen_categories"] = np.unique(
                    current_values[unseen_mask]
                ).astype(float).tolist()
                record["unseen_category_observation_count"] = int(unseen_mask.sum())

            record["applicability"] = (
                "effect_size_and_descriptive_p_value"
                if metric == "ks_statistic"
                else "effect_size"
            )
            records.append(record)
    return records
