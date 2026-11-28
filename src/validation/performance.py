"""Independent binary-classification performance metrics and uncertainty estimates.

The percentile bootstrap is an ordinary row bootstrap. Draws containing only one
target class are discarded and replaced; the requested count refers to valid draws.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


class PerformanceInputError(ValueError):
    """Raised when validation labels or predictions are invalid."""


def _vectors(y_true: Sequence[int], probability: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise PerformanceInputError("Labels and probabilities must be non-empty aligned vectors.")
    if pd.isna(y).any() or not set(np.unique(y).tolist()).issubset({0, 1}):
        raise PerformanceInputError("Labels must be binary (0/1) and contain no missing values.")
    if set(np.unique(y)) != {0, 1}:
        raise PerformanceInputError("Both target classes must be present.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise PerformanceInputError("Probabilities must be finite values in [0, 1].")
    return y.astype(int), p


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney ROC-AUC with average ranks for tied scores."""
    ranks = pd.Series(p).rank(method="average").to_numpy()
    positive = y == 1
    n_positive = int(positive.sum())
    n_negative = len(y) - n_positive
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def _ks(y: np.ndarray, p: np.ndarray) -> float:
    """Maximum absolute difference between empirical positive and negative CDFs."""
    order = np.argsort(-p, kind="stable")
    labels, scores = y[order], p[order]
    boundaries = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    positives = np.cumsum(labels == 1)[boundaries] / np.sum(labels == 1)
    negatives = np.cumsum(labels == 0)[boundaries] / np.sum(labels == 0)
    return float(np.max(np.abs(positives - negatives)))


def _average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """Stepwise area under the precision-recall curve, grouping tied thresholds."""
    order = np.argsort(-p, kind="stable")
    labels, scores = y[order], p[order]
    boundaries = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    cumulative_tp = np.cumsum(labels == 1)[boundaries]
    cumulative_fp = np.cumsum(labels == 0)[boundaries]
    recall = cumulative_tp / np.sum(y == 1)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    previous_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous_recall) * precision))


def calculate_performance(
    y_true: Sequence[int], probability: Sequence[float], threshold: float = 0.5
) -> dict[str, Any]:
    """Calculate discrimination, classification and probability metrics independently."""
    y, p = _vectors(y_true, probability)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    prediction = (p >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (prediction == 1)))
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = _auc(y, p)
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "threshold": float(threshold),
        "roc_auc": auc,
        "gini": float(2 * auc - 1),
        "ks": _ks(y, p),
        "pr_auc": _average_precision(y, p),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / len(y)),
        "brier_score": float(np.mean((p - y) ** 2)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def bootstrap_confidence_intervals(
    y_true: Sequence[int],
    probability: Sequence[float],
    *,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Return percentile CIs using ordinary row bootstrap.

    A resample containing one class is not a valid AUC/KS resample and is skipped.
    It is replaced by another draw. The result always records exactly n_resamples
    valid draws or raises if the input is too small/skewed to obtain them reliably.
    """
    y, p = _vectors(y_true, probability)
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("n_resamples must be positive and confidence must be in (0, 1).")
    rng = np.random.default_rng(random_seed)
    values: dict[str, list[float]] = {
        "roc_auc": [], "pr_auc": [], "ks": [], "brier_score": []
    }
    attempts = 0
    maximum_attempts = max(n_resamples * 50, n_resamples + 100)
    while len(values["roc_auc"]) < n_resamples and attempts < maximum_attempts:
        attempts += 1
        sampled = rng.integers(0, len(y), size=len(y))
        sampled_y = y[sampled]
        if len(np.unique(sampled_y)) < 2:
            continue
        metrics = calculate_performance(sampled_y, p[sampled])
        for name in values:
            values[name].append(float(metrics[name]))
    if len(values["roc_auc"]) != n_resamples:
        raise RuntimeError(
            "Could not obtain the requested valid bootstrap draws; "
            "the target prevalence may be too extreme for this sample size."
        )
    alpha = (1 - confidence) / 2
    point = calculate_performance(y, p)
    records = []
    for name, samples in values.items():
        low, high = np.quantile(samples, [alpha, 1 - alpha])
        records.append({
            "metric": name, "estimate": float(point[name]),
            "lower": float(low), "upper": float(high),
            "confidence": float(confidence), "resamples": int(n_resamples),
            "attempts": int(attempts),
        })
    return pd.DataFrame(records)




def bootstrap_group_confidence_intervals(
    y_true: Sequence[int],
    probability: Sequence[float],
    duplicate_group_ids: Sequence[Any],
    *,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Return percentile CIs by resampling complete duplicate-feature groups.

    Each draw samples the same number of groups as the validation set, with
    replacement, and retains every row from each selected group. A repeated
    group can therefore contribute multiple copies of its complete row block.
    One-class draws are replaced because ROC-AUC and KS are undefined for them.

    The number of rows in a draw may vary when group sizes differ. This is the
    ordinary cluster-bootstrap estimand for row-level metrics with duplicate
    groups as the sampling units; it is not the same as resampling individual
    rows. The caller should compare these intervals with the row bootstrap.
    """
    y, p = _vectors(y_true, probability)
    raw_groups = pd.Series(duplicate_group_ids, dtype="object")
    if raw_groups.ndim != 1 or len(raw_groups) != len(y):
        raise PerformanceInputError(
            "Duplicate-group IDs must be a one-dimensional vector aligned with labels."
        )
    if raw_groups.isna().any():
        raise PerformanceInputError("Duplicate-group IDs must not contain missing values.")
    group_values = raw_groups.astype(str).to_numpy()
    if np.any(np.char.strip(group_values.astype(str)) == ""):
        raise PerformanceInputError("Duplicate-group IDs must not be blank.")
    group_codes, unique_groups = pd.factorize(group_values, sort=False)
    group_rows = [
        np.flatnonzero(group_codes == code)
        for code in range(len(unique_groups))
    ]
    group_count = len(group_rows)
    if group_count < 2:
        raise PerformanceInputError(
            "Group bootstrap requires at least two distinct duplicate groups."
        )
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("n_resamples must be positive and confidence must be in (0, 1).")

    rng = np.random.default_rng(random_seed)
    values: dict[str, list[float]] = {
        "roc_auc": [], "pr_auc": [], "ks": [], "brier_score": []
    }
    sampled_row_counts: list[int] = []
    attempts = 0
    maximum_attempts = max(n_resamples * 50, n_resamples + 100)
    while len(values["roc_auc"]) < n_resamples and attempts < maximum_attempts:
        attempts += 1
        sampled_groups = rng.integers(0, group_count, size=group_count)
        sampled_rows = np.concatenate([group_rows[index] for index in sampled_groups])
        sampled_y = y[sampled_rows]
        if len(np.unique(sampled_y)) < 2:
            continue
        metrics = calculate_performance(sampled_y, p[sampled_rows])
        for name in values:
            values[name].append(float(metrics[name]))
        sampled_row_counts.append(int(len(sampled_rows)))

    if len(values["roc_auc"]) != n_resamples:
        raise RuntimeError(
            "Could not obtain the requested valid group-bootstrap draws; "
            "the number or class composition of independent groups may be too small."
        )

    alpha = (1 - confidence) / 2
    point = calculate_performance(y, p)
    records = []
    for name, samples in values.items():
        lower, upper = np.quantile(samples, [alpha, 1 - alpha])
        records.append({
            "metric": name,
            "estimate": float(point[name]),
            "lower": float(lower),
            "upper": float(upper),
            "confidence": float(confidence),
            "resamples": int(n_resamples),
            "attempts": int(attempts),
            "sampling_unit": "duplicate_group_id",
            "group_count": int(group_count),
            "validation_rows": int(len(y)),
            "mean_resample_rows": float(np.mean(sampled_row_counts)),
            "minimum_resample_rows": int(min(sampled_row_counts)),
            "maximum_resample_rows": int(max(sampled_row_counts)),
        })
    return pd.DataFrame(records)


def gains_lift_table(
    y_true: Sequence[int], probability: Sequence[float], n_bins: int = 10
) -> pd.DataFrame:
    """Rank observations by risk and calculate descending-risk decile capture and lift."""
    y, p = _vectors(y_true, probability)
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    order = np.argsort(-p, kind="stable")
    chunks = np.array_split(order, min(n_bins, len(order)))
    baseline = float(y.mean())
    captured = 0
    total_defaults = int(y.sum())
    rows = []
    for rank, indices in enumerate(chunks, start=1):
        defaults = int(y[indices].sum())
        captured += defaults
        rate = defaults / len(indices)
        rows.append({
            "risk_decile": rank, "observations": int(len(indices)),
            "defaults": defaults, "observed_default_rate": float(rate),
            "mean_predicted_probability": float(p[indices].mean()),
            "lift": float(rate / baseline) if baseline else float("nan"),
            "cumulative_capture_rate": (
                float(captured / total_defaults) if total_defaults else float("nan")
            ),
            "cumulative_population_share": float(sum(map(len, chunks[:rank])) / len(y)),
        })
    return pd.DataFrame(rows)


def _classification_summary(y: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y == 1) & (prediction == 1)))
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y)), "accuracy": float((tp + tn) / len(y)),
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def majority_class_benchmark(y_true: Sequence[int]) -> dict[str, Any]:
    """Return a benchmark that always predicts the majority class."""
    raw = np.asarray(y_true)
    if (
        raw.ndim != 1
        or len(raw) == 0
        or pd.isna(raw).any()
        or not set(np.unique(raw)).issubset({0, 1})
    ):
        raise PerformanceInputError("A non-empty binary target is required.")
    y = raw.astype(int)
    label = int(np.mean(y) >= 0.5)
    return {
        "benchmark": "majority_class", "predicted_class": label,
        **_classification_summary(y, np.full(len(y), label, dtype=int)),
    }


def delayed_payment_benchmark(
    y_true: Sequence[int], pay_1: Sequence[float]
) -> dict[str, Any]:
    """Flag positive PAY_1 codes as delayed; this is a stated benchmark assumption."""
    raw_y = np.asarray(y_true)
    pay = np.asarray(pay_1, dtype=float)
    if (
        raw_y.ndim != 1
        or pay.ndim != 1
        or len(raw_y) == 0
        or len(raw_y) != len(pay)
        or pd.isna(raw_y).any()
        or not set(np.unique(raw_y)).issubset({0, 1})
    ):
        raise PerformanceInputError("PAY_1 and labels must be non-empty aligned binary vectors.")
    y = raw_y.astype(int)
    if not np.isfinite(pay).all():
        raise PerformanceInputError("PAY_1 values must be finite.")
    return {
        "benchmark": "PAY_1_positive_code",
        "assumption": "PAY_1 > 0 flags a delay",
        **_classification_summary(y, (pay > 0).astype(int)),
    }


def compare_split_performance(
    splits: Mapping[str, Mapping[str, Sequence[Any]]], threshold: float
) -> pd.DataFrame:
    """Compare training and validation predictions before the final test gate opens.

    This helper deliberately rejects the test split. Final test scoring must be
    implemented by the separate approved evaluator after authorization is consumed.
    """
    if "test" in splits:
        raise PerformanceInputError(
            "Final test predictions cannot be scored by this pre-authorization helper."
        )
    unknown = set(splits) - {"train", "validation"}
    if unknown:
        raise PerformanceInputError(f"Unsupported split names: {sorted(unknown)}.")
    if not splits:
        raise PerformanceInputError("At least one non-test split is required.")
    rows = []
    for split_name in ("train", "validation"):
        if split_name not in splits:
            continue
        part = splits[split_name]
        metrics = calculate_performance(part["y_true"], part["probability"], threshold)
        rows.append({"split": split_name, **metrics})
    return pd.DataFrame(rows)
