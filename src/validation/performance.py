"""Independent binary-classification performance metrics and uncertainty estimates."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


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


def calculate_performance(
    y_true: Sequence[int], probability: Sequence[float], threshold: float = 0.5
) -> dict[str, Any]:
    """Calculate discrimination, classification and probability metrics independently."""
    y, p = _vectors(y_true, probability)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    prediction = (p >= threshold).astype(int)
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "threshold": float(threshold),
        "roc_auc": auc,
        "gini": float(2 * auc - 1),
        "ks": float(np.max(tpr - fpr)),
        "pr_auc": float(average_precision_score(y, p)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "brier_score": float(brier_score_loss(y, p)),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def bootstrap_confidence_intervals(
    y_true: Sequence[int],
    probability: Sequence[float],
    *,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Return stratified percentile bootstrap intervals for AUC, PR-AUC, KS and Brier."""
    y, p = _vectors(y_true, probability)
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("n_resamples must be positive and confidence must be in (0, 1).")
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(random_seed)
    records: list[dict[str, float | str]] = []
    values: dict[str, list[float]] = {
        "roc_auc": [], "pr_auc": [], "ks": [], "brier_score": []
    }
    for _ in range(n_resamples):
        sampled = np.concatenate([
            rng.choice(group, size=len(group), replace=True) for group in groups
        ])
        rng.shuffle(sampled)
        metrics = calculate_performance(y[sampled], p[sampled])
        for name in values:
            values[name].append(float(metrics[name]))
    alpha = (1 - confidence) / 2
    for name, samples in values.items():
        low, high = np.quantile(samples, [alpha, 1 - alpha])
        records.append({
            "metric": name,
            "estimate": float(calculate_performance(y, p)[name]),
            "lower": float(low),
            "upper": float(high),
            "confidence": float(confidence),
            "resamples": int(n_resamples),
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
            "risk_decile": rank,
            "observations": int(len(indices)),
            "defaults": defaults,
            "observed_default_rate": float(rate),
            "mean_predicted_probability": float(p[indices].mean()),
            "lift": float(rate / baseline) if baseline else float("nan"),
            "cumulative_capture_rate": (
                float(captured / total_defaults) if total_defaults else float("nan")
            ),
            "cumulative_population_share": float(sum(map(len, chunks[:rank])) / len(y)),
        })
    return pd.DataFrame(rows)


def _classification_summary(y: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1]),
    }


def majority_class_benchmark(y_true: Sequence[int]) -> dict[str, Any]:
    """Return an accuracy/classification benchmark that always predicts the majority class."""
    y = np.asarray(y_true, dtype=int)
    if y.ndim != 1 or len(y) == 0 or not set(np.unique(y)).issubset({0, 1}):
        raise PerformanceInputError("A non-empty binary target is required.")
    label = int(np.mean(y) >= 0.5)
    return {"benchmark": "majority_class", "predicted_class": label,
            **_classification_summary(y, np.full(len(y), label, dtype=int))}


def delayed_payment_benchmark(
    y_true: Sequence[int], pay_1: Sequence[float]
) -> dict[str, Any]:
    """Flag positive PAY_1 codes as delayed; this is a stated benchmark assumption."""
    y = np.asarray(y_true, dtype=int)
    pay = np.asarray(pay_1, dtype=float)
    if y.ndim != 1 or pay.ndim != 1 or len(y) == 0 or len(y) != len(pay):
        raise PerformanceInputError("PAY_1 and labels must be non-empty aligned vectors.")
    if not np.isfinite(pay).all() or not set(np.unique(y)).issubset({0, 1}):
        raise PerformanceInputError("Invalid PAY_1 or binary target values.")
    prediction = (pay > 0).astype(int)
    return {"benchmark": "PAY_1_positive_code", "assumption": "PAY_1 > 0 flags a delay",
            **_classification_summary(y, prediction)}


def compare_split_performance(
    splits: Mapping[str, Mapping[str, Sequence[Any]]], threshold: float
) -> pd.DataFrame:
    """Compare provided train, validation and test predictions without loading any data."""
    rows = []
    for split_name in ("train", "validation", "test"):
        if split_name not in splits:
            continue
        part = splits[split_name]
        metrics = calculate_performance(part["y_true"], part["probability"], threshold)
        rows.append({"split": split_name, **metrics})
    return pd.DataFrame(rows)
