"""Validation-only subgroup risk profiles and duplicate-group uncertainty."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AGE_BAND_LABELS = ("under_30", "30_39", "40_49", "50_plus")
REGISTERED_GROUPINGS = ("SEX", "AGE_BAND", "MARRIAGE")


def age_band(values: Sequence[int]) -> pd.Series:
    """Map age to the four registered, non-overlapping age bands."""
    age = pd.to_numeric(pd.Series(values), errors="coerce")
    if age.isna().any() or not np.isfinite(age.to_numpy(dtype=float)).all():
        raise ValueError("Age values must be complete finite numeric values.")
    result = pd.cut(
        age,
        bins=[-np.inf, 29, 39, 49, np.inf],
        labels=AGE_BAND_LABELS,
        right=True,
        ordered=True,
    )
    if result.isna().any():
        raise ValueError("Age values could not be assigned to a registered age band.")
    return result.astype(str)


def registered_groupings(sensitive: pd.DataFrame, age: Sequence[int]) -> dict[str, np.ndarray]:
    """Return SEX, all four AGE_BAND groups, and additional MARRIAGE diagnostics."""
    required = {"SEX", "MARRIAGE"}
    if not isinstance(sensitive, pd.DataFrame) or not required.issubset(sensitive.columns):
        raise ValueError("Sensitive sidecar must include SEX and MARRIAGE.")
    age_values = np.asarray(age)
    if age_values.ndim != 1 or len(age_values) != len(sensitive):
        raise ValueError("Age values must align with sensitive sidecar rows.")
    if sensitive[["SEX", "MARRIAGE"]].isna().any().any():
        raise ValueError("Sensitive grouping fields must not contain missing values.")
    bands = age_band(age_values).to_numpy()
    present_bands = set(bands.tolist())
    if present_bands != set(AGE_BAND_LABELS):
        raise ValueError("Validation data must contain all four registered AGE_BAND groups.")
    return {
        "SEX": sensitive["SEX"].astype(str).to_numpy(),
        "AGE_BAND": bands,
        "MARRIAGE": sensitive["MARRIAGE"].astype(str).to_numpy(),
    }


def _validate_binary_inputs(
    labels: Sequence[int],
    probabilities: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be non-empty aligned vectors.")
    if pd.isna(y).any() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Targets must contain binary labels only.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both target classes must be present.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    return y.astype(np.int8, copy=False), p


def _cluster_bootstrap_weights(
    duplicate_group_ids: Sequence[Any],
    *,
    n_resamples: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ids = pd.Series(duplicate_group_ids).reset_index(drop=True)
    if ids.empty or ids.isna().any() or len(ids) < 2:
        raise ValueError("Duplicate-group IDs must be non-empty, complete and aligned.")
    codes, unique_groups = pd.factorize(ids.astype(str), sort=True)
    group_count = len(unique_groups)
    if group_count < 2:
        raise ValueError("At least two duplicate-group clusters are required.")
    _, sizes = np.unique(codes, return_counts=True)
    rng = np.random.default_rng(random_seed)
    sampled = rng.integers(0, group_count, size=(n_resamples, group_count))
    weights = np.zeros((n_resamples, group_count), dtype=np.int16)
    np.add.at(
        weights,
        (
            np.repeat(np.arange(n_resamples), group_count),
            sampled.ravel(),
        ),
        1,
    )
    metadata = {
        "resampling_unit": "duplicate_group_id",
        "duplicate_group_count": int(group_count),
        "repeated_duplicate_group_count": int(np.sum(sizes > 1)),
        "bootstrap_resamples": int(n_resamples),
        "random_seed": int(random_seed),
    }
    return codes, weights, metadata


def _percentile_interval(
    values: Sequence[float],
    *,
    n_resamples: int,
    confidence: float,
    minimum_valid_fraction: float,
) -> tuple[float, float, int, bool]:
    samples = np.asarray(values, dtype=float)
    samples = samples[np.isfinite(samples)]
    valid = int(samples.size)
    stable = valid >= int(np.ceil(minimum_valid_fraction * n_resamples))
    if not stable:
        return float("nan"), float("nan"), valid, False
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(low), float(high), valid, True


def subgroup_risk_profiles(
    labels: Sequence[int],
    probabilities: Mapping[str, Sequence[float]],
    groupings: Mapping[str, Sequence[Any]],
    duplicate_group_ids: Sequence[Any],
    *,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
    small_group_n: int = 100,
    small_class_n: int = 20,
    minimum_valid_fraction: float = 0.95,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create threshold-free subgroup risk profiles with cluster-bootstrap CIs.

    For each model/group, the output includes n, positive/negative counts,
    ROC-AUC, mean predicted default probability and observed default rate.
    Each bootstrap draw resamples duplicate-group clusters with replacement;
    all rows from each selected cluster travel together.
    """
    y, _ = _validate_binary_inputs(labels, np.zeros(len(labels), dtype=float))
    if not probabilities:
        raise ValueError("At least one model probability vector is required.")
    if n_resamples < 50 or not 0 < confidence < 1:
        raise ValueError("Use at least 50 resamples and a confidence in (0, 1).")
    if not 0 < minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be in (0, 1].")
    n = len(y)
    probability_arrays = {
        str(name): _validate_binary_inputs(y, values)[1]
        for name, values in probabilities.items()
    }
    grouping_arrays: dict[str, np.ndarray] = {}
    for name, values in groupings.items():
        series = pd.Series(values).reset_index(drop=True)
        if len(series) != n or series.isna().any():
            raise ValueError(f"Grouping {name} must be complete and aligned.")
        grouping_arrays[str(name)] = series.astype(str).to_numpy()
    if not {"SEX", "AGE_BAND", "MARRIAGE"}.issubset(grouping_arrays):
        raise ValueError("Risk profiles require SEX, AGE_BAND and MARRIAGE groupings.")
    if set(grouping_arrays["AGE_BAND"]) != set(AGE_BAND_LABELS):
        raise ValueError("AGE_BAND must contain all four registered groups.")

    cluster_codes, bootstrap_cluster_weights, bootstrap_metadata = (
        _cluster_bootstrap_weights(
            duplicate_group_ids,
            n_resamples=n_resamples,
            random_seed=random_seed,
        )
    )
    if len(cluster_codes) != n:
        raise ValueError("Duplicate-group IDs must align with validation rows.")
    row_weights = bootstrap_cluster_weights[:, cluster_codes].astype(float)
    rows: list[dict[str, Any]] = []
    for model_name, p in probability_arrays.items():
        for grouping_name in ("SEX", "AGE_BAND", "MARRIAGE"):
            groups = grouping_arrays[grouping_name]
            categories = sorted(pd.unique(groups).tolist())
            for category in categories:
                mask = groups == category
                group_y = y[mask]
                group_p = p[mask]
                count = int(mask.sum())
                positives = int(group_y.sum())
                negatives = count - positives
                auc_point = (
                    float(roc_auc_score(group_y, group_p))
                    if positives > 0 and negatives > 0
                    else float("nan")
                )
                predicted_point = float(group_p.mean()) if count else float("nan")
                observed_point = float(group_y.mean()) if count else float("nan")
                boot_auc: list[float] = []
                boot_predicted: list[float] = []
                boot_observed: list[float] = []
                boot_brier: list[float] = []
                brier_point = float(np.mean((group_p - group_y) ** 2))
                selected_weights = row_weights[:, mask]
                for resample in range(n_resamples):
                    weights = selected_weights[resample]
                    total = float(weights.sum())
                    if total <= 0:
                        continue
                    positive_weight = float(np.dot(weights, group_y))
                    negative_weight = total - positive_weight
                    boot_predicted.append(float(np.dot(weights, group_p) / total))
                    boot_observed.append(float(positive_weight / total))
                    boot_brier.append(
                        float(np.dot(weights, (group_p - group_y) ** 2) / total)
                    )
                    if positive_weight > 0 and negative_weight > 0:
                        boot_auc.append(
                            float(
                                roc_auc_score(
                                    group_y,
                                    group_p,
                                    sample_weight=weights,
                                )
                            )
                        )

                auc_low, auc_high, auc_valid, auc_stable = _percentile_interval(
                    boot_auc,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    minimum_valid_fraction=minimum_valid_fraction,
                )
                pred_low, pred_high, pred_valid, pred_stable = _percentile_interval(
                    boot_predicted,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    minimum_valid_fraction=minimum_valid_fraction,
                )
                observed_low, observed_high, observed_valid, observed_stable = (
                    _percentile_interval(
                        boot_observed,
                        n_resamples=n_resamples,
                        confidence=confidence,
                        minimum_valid_fraction=minimum_valid_fraction,
                    )
                )
                brier_low, brier_high, brier_valid, brier_stable = (
                    _percentile_interval(
                        boot_brier,
                        n_resamples=n_resamples,
                        confidence=confidence,
                        minimum_valid_fraction=minimum_valid_fraction,
                    )
                )
                small_reasons = []
                if count < small_group_n:
                    small_reasons.append(f"n<{small_group_n}")
                if positives < small_class_n:
                    small_reasons.append(f"positive_count<{small_class_n}")
                if negatives < small_class_n:
                    small_reasons.append(f"negative_count<{small_class_n}")
                if positives == 0 or negatives == 0:
                    small_reasons.append("auc_undefined_single_class")
                if (
                    not auc_stable
                    or not pred_stable
                    or not observed_stable
                    or not brier_stable
                ):
                    small_reasons.append("insufficient_valid_cluster_bootstrap_resamples")
                rows.append(
                    {
                        "model": model_name,
                        "grouping": grouping_name,
                        "subgroup": str(category),
                        "sample_size": count,
                        "positive_count": positives,
                        "negative_count": negatives,
                        "selection_rate_not_applicable_without_threshold": True,
                        "roc_auc": auc_point,
                        "roc_auc_ci_95_lower": auc_low,
                        "roc_auc_ci_95_upper": auc_high,
                        "roc_auc_ci_valid_resamples": auc_valid,
                        "brier_score": brier_point,
                        "brier_ci_95_lower": brier_low,
                        "brier_ci_95_upper": brier_high,
                        "brier_ci_valid_resamples": brier_valid,
                        "mean_predicted_default_rate": predicted_point,
                        "mean_predicted_default_rate_ci_95_lower": pred_low,
                        "mean_predicted_default_rate_ci_95_upper": pred_high,
                        "mean_predicted_default_rate_ci_valid_resamples": pred_valid,
                        "observed_default_rate": observed_point,
                        "observed_default_rate_ci_95_lower": observed_low,
                        "observed_default_rate_ci_95_upper": observed_high,
                        "observed_default_rate_ci_valid_resamples": observed_valid,
                        "small_sample_flag": bool(count < small_group_n),
                        "small_class_count_flag": bool(
                            positives < small_class_n or negatives < small_class_n
                        ),
                        "unstable_estimate_flag": bool(small_reasons),
                        "instability_reasons": ";".join(small_reasons),
                    }
                )
    metadata = {
        **bootstrap_metadata,
        "scope": "validation_only",
        "confidence": confidence,
        "confidence_interval": "percentile cluster bootstrap over duplicate_group_id",
        "minimum_valid_bootstrap_fraction": minimum_valid_fraction,
        "small_group_n_threshold": small_group_n,
        "small_class_count_threshold": small_class_n,
        "sensitive_groupings": {
            name: categories.tolist()
            for name, categories in (
                (key, np.asarray(sorted(pd.unique(value).tolist())))
                for key, value in grouping_arrays.items()
            )
        },
        "age_band_labels": list(AGE_BAND_LABELS),
        "test_data_accessed": False,
    }
    return pd.DataFrame(rows), metadata


def subgroup_probability_metrics(
    y_true: Sequence[int],
    probability: Sequence[float],
    sensitive: pd.DataFrame,
    *,
    duplicate_group_ids: Sequence[Any] | None = None,
    minimum_group_size: int = 100,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Backwards-compatible single-model subgroup risk profile."""
    y, p = _validate_binary_inputs(y_true, probability)
    groups = registered_groupings(sensitive, sensitive["AGE"])
    group_ids = (
        list(duplicate_group_ids)
        if duplicate_group_ids is not None
        else [f"row-{index}" for index in range(len(y))]
    )
    profiles, _ = subgroup_risk_profiles(
        y,
        {"model": p},
        groups,
        group_ids,
        n_resamples=n_resamples,
        random_seed=random_seed,
        confidence=confidence,
        small_group_n=minimum_group_size,
    )
    profiles["group"] = profiles["subgroup"]
    return profiles.rename(
        columns={
            "positive_count": "default_count",
            "negative_count": "non_default_count",
            "roc_auc_ci_95_lower": "roc_auc_ci_lower",
            "roc_auc_ci_95_upper": "roc_auc_ci_upper",
            "roc_auc_ci_valid_resamples": "roc_auc_valid_bootstrap_resamples",
            "observed_default_rate_ci_95_lower": "observed_default_rate_ci_lower",
            "observed_default_rate_ci_95_upper": "observed_default_rate_ci_upper",
            "brier_ci_95_lower": "brier_ci_lower",
            "brier_ci_95_upper": "brier_ci_upper",
            "small_sample_flag": "small_sample_warning",
        }
    )


def subgroup_metrics(
    y_true: Sequence[int],
    probability: Sequence[float],
    decision: Sequence[int],
    sensitive: pd.DataFrame,
    *,
    threshold: float,
    small_group_size: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return thresholded subgroup rates plus demographic-parity/EO differences."""
    y, p = _validate_binary_inputs(y_true, probability)
    pred = np.asarray(decision, dtype=int)
    if pred.ndim != 1 or len(pred) != len(y) or not set(np.unique(pred)).issubset({0, 1}):
        raise ValueError("Decisions must be aligned binary labels.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1).")
    if small_group_size < 1:
        raise ValueError("small_group_size must be positive.")
    if not np.array_equal(pred, (p >= threshold).astype(int)):
        raise ValueError("Decisions must match the supplied probability threshold.")
    groups = registered_groupings(sensitive, sensitive["AGE"])
    rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    for name, values in groups.items():
        categories = sorted(pd.unique(values).tolist())
        rates = []
        for category in categories:
            mask = values == category
            group_y = y[mask]
            group_pred = pred[mask]
            positive = int(group_y.sum())
            negative = int(len(group_y) - positive)
            tp = int(np.sum((group_y == 1) & (group_pred == 1)))
            fp = int(np.sum((group_y == 0) & (group_pred == 1)))
            sr = float(group_pred.mean()) if len(group_pred) else float("nan")
            tpr = float(tp / positive) if positive else float("nan")
            fpr = float(fp / negative) if negative else float("nan")
            precision = float(tp / (tp + fp)) if tp + fp else float("nan")
            rates.append(
                {
                    "grouping": name,
                    "subgroup": str(category),
                    "group": str(category),
                    "sample_size": int(len(group_y)),
                    "positive_count": positive,
                    "negative_count": negative,
                    "selection_rate": sr,
                    "true_positive_rate": tpr,
                    "false_positive_rate": fpr,
                    "tpr": tpr,
                    "fpr": fpr,
                    "precision": precision,
                    "roc_auc": (
                        float(roc_auc_score(group_y, p[mask]))
                        if positive > 0 and negative > 0
                        else float("nan")
                    ),
                    "mean_predicted_default_rate": float(p[mask].mean()),
                    "observed_default_rate": float(group_y.mean()),
                    "small_sample_flag": bool(len(group_y) < small_group_size),
                    "small_sample_warning": bool(len(group_y) < small_group_size),
                    "threshold": float(threshold),
                }
            )
        rows.extend(rates)
        sr_values = np.asarray([row["selection_rate"] for row in rates])
        tpr_values = np.asarray([row["true_positive_rate"] for row in rates])
        fpr_values = np.asarray([row["false_positive_rate"] for row in rates])
        dp = (
            float(np.max(sr_values) - np.min(sr_values))
            if np.isfinite(sr_values).all()
            else float("nan")
        )
        eo = (
            float(max(np.max(tpr_values) - np.min(tpr_values),
                      np.max(fpr_values) - np.min(fpr_values)))
            if np.isfinite(tpr_values).all() and np.isfinite(fpr_values).all()
            else float("nan")
        )
        gaps.append(
            {
                "grouping": name,
                "threshold": float(threshold),
                "demographic_parity_difference": dp,
                "equalized_odds_difference": eo,
                "undefined_denominator_flag": bool(not np.isfinite(dp) or not np.isfinite(eo)),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def bootstrap_disparity_intervals(
    y_true: Sequence[int],
    probability: Sequence[float],
    sensitive: pd.DataFrame,
    *,
    threshold: float,
    duplicate_group_ids: Sequence[Any] | None = None,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Bootstrap demographic-parity and equalized-odds gaps by duplicate group."""
    y, p = _validate_binary_inputs(y_true, probability)
    if not 0 < threshold < 1 or n_resamples < 50 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap threshold, resample count or confidence.")
    groups = registered_groupings(sensitive, sensitive["AGE"])
    group_ids = (
        list(duplicate_group_ids)
        if duplicate_group_ids is not None
        else [f"row-{index}" for index in range(len(y))]
    )
    codes, weights, meta = _cluster_bootstrap_weights(
        group_ids,
        n_resamples=n_resamples,
        random_seed=random_seed,
    )
    if len(codes) != len(y):
        raise ValueError("Duplicate-group IDs must align with validation rows.")
    rows: list[dict[str, Any]] = []
    prediction = (p >= threshold).astype(np.int8)
    for grouping_name, values in groups.items():
        categories = sorted(pd.unique(values).tolist())
        samples = {"demographic_parity_difference": [], "equalized_odds_difference": []}
        for draw in range(n_resamples):
            row_weight = weights[draw, codes].astype(float)
            sr_values, tpr_values, fpr_values = [], [], []
            for category in categories:
                mask = values == category
                weight = row_weight[mask]
                total = float(weight.sum())
                positive = float(np.dot(weight, y[mask]))
                negative = total - positive
                tp = float(np.dot(weight, y[mask] * prediction[mask]))
                fp = float(np.dot(weight, (1 - y[mask]) * prediction[mask]))
                sr_values.append(
                    float(np.dot(weight, prediction[mask]) / total) if total else float("nan")
                )
                tpr_values.append(tp / positive if positive else float("nan"))
                fpr_values.append(fp / negative if negative else float("nan"))
            if np.isfinite(sr_values).all():
                samples["demographic_parity_difference"].append(
                    float(max(sr_values) - min(sr_values))
                )
            if np.isfinite(tpr_values).all() and np.isfinite(fpr_values).all():
                samples["equalized_odds_difference"].append(
                    float(
                        max(
                            max(tpr_values) - min(tpr_values),
                            max(fpr_values) - min(fpr_values),
                        )
                    )
                )
        for metric, values_list in samples.items():
            lower, upper, valid, _ = _percentile_interval(
                values_list,
                n_resamples=n_resamples,
                confidence=confidence,
                minimum_valid_fraction=0.50,
            )
            stable = valid >= int(np.ceil(0.95 * n_resamples))
            rows.append(
                {
                    "grouping": grouping_name,
                    "metric": metric,
                    "threshold": float(threshold),
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "ci_valid_resamples": valid,
                    "lower": lower,
                    "upper": upper,
                    "resamples": valid,
                    "bootstrap_resamples": n_resamples,
                    "confidence": confidence,
                    "unstable_estimate_flag": not stable,
                    **meta,
                }
            )
    return pd.DataFrame(rows)
