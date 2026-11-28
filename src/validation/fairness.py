"""Fairlearn-based subgroup metrics and bootstrap disparity intervals."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, demographic_parity_difference, equalized_odds_difference
from sklearn.metrics import precision_score, roc_auc_score


def age_band(values: Sequence[int]) -> pd.Series:
    """Map age to the specified age groups."""
    age = pd.to_numeric(pd.Series(values), errors="coerce")
    if age.isna().any() or not np.isfinite(age.to_numpy(dtype=float)).all():
        raise ValueError("Age values must be complete finite numeric values.")
    return pd.cut(
        age, bins=[-np.inf, 29, 39, 49, np.inf],
        labels=["under_30", "30_39", "40_49", "50_plus"], right=True,
    ).astype("object")


def _safe_auc(y_true: Sequence[int], probability: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=int)
    return float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else float("nan")


def subgroup_probability_metrics(
    y_true: Sequence[int],
    probability: Sequence[float],
    sensitive: pd.DataFrame,
    *,
    minimum_group_size: int = 100,
) -> pd.DataFrame:
    """Report threshold-free probability diagnostics for SEX, MARRIAGE and age bands.

    This helper deliberately does not require a decision threshold and does not
    calculate selection-rate, TPR or FPR disparities. Those decision metrics need
    a separately frozen operating threshold from the calibration owner.
    """
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    required = {"SEX", "MARRIAGE", "AGE"}
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be non-empty aligned vectors.")
    if not isinstance(sensitive, pd.DataFrame) or len(sensitive) != len(y):
        raise ValueError("Sensitive attributes must be an aligned DataFrame.")
    if not required.issubset(sensitive.columns):
        raise ValueError("Sensitive attributes must include SEX, MARRIAGE and AGE.")
    if sensitive[list(required)].isna().any().any():
        raise ValueError("Sensitive attributes must not contain missing values.")
    if pd.isna(y).any() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Targets must contain binary labels only.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both target classes must be present.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    if not isinstance(minimum_group_size, int) or minimum_group_size < 1:
        raise ValueError("minimum_group_size must be a positive integer.")

    groupings = {
        "SEX": sensitive["SEX"].astype(str).to_numpy(),
        "MARRIAGE": sensitive["MARRIAGE"].astype(str).to_numpy(),
        "AGE_BAND": age_band(sensitive["AGE"]).to_numpy(),
    }
    rows = []
    for name, groups in groupings.items():
        for group_value in pd.unique(groups):
            mask = groups == group_value
            group_y, group_p = y[mask].astype(int), p[mask]
            rows.append({
                "grouping": name,
                "group": str(group_value),
                "sample_size": int(mask.sum()),
                "positive_count": int(group_y.sum()),
                "negative_count": int((group_y == 0).sum()),
                "observed_default_rate": float(group_y.mean()),
                "mean_predicted_default_rate": float(group_p.mean()),
                "roc_auc": _safe_auc(group_y, group_p),
                "brier_score": float(np.mean((group_p - group_y) ** 2)),
                "small_sample_warning": bool(mask.sum() < minimum_group_size),
                "minimum_group_size": int(minimum_group_size),
            })
    return pd.DataFrame(rows)


def subgroup_metrics(
    y_true: Sequence[int],
    probability: Sequence[float],
    decision: Sequence[int],
    sensitive: pd.DataFrame,
    *,
    threshold: float,
    small_group_size: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use Fairlearn MetricFrame by SEX, MARRIAGE and age band."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    pred = np.asarray(decision, dtype=int)
    if y.ndim != 1 or p.ndim != 1 or pred.ndim != 1:
        raise ValueError("Targets, probabilities and decisions must be one-dimensional.")
    if not (len(y) == len(p) == len(pred) == len(sensitive)) or len(y) == 0:
        raise ValueError("Targets, probabilities, decisions and sensitive data must align.")
    if not {"SEX", "MARRIAGE", "AGE"}.issubset(sensitive.columns):
        raise ValueError("Sensitive attributes must include SEX, MARRIAGE and AGE.")
    if sensitive[["SEX", "MARRIAGE", "AGE"]].isna().any().any():
        raise ValueError("Sensitive attributes must not contain missing values.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1).")
    if pd.isna(y).any() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Targets must contain binary labels only.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both target classes must be present.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    if not set(np.unique(pred)).issubset({0, 1}):
        raise ValueError("Decisions must be binary.")
    if not np.array_equal(pred.astype(int), (p >= threshold).astype(int)):
        raise ValueError("Decisions must match the supplied probability threshold.")
    groupings = {
        "SEX": sensitive["SEX"].astype(str),
        "MARRIAGE": sensitive["MARRIAGE"].astype(str),
        "AGE_BAND": age_band(sensitive["AGE"]),
    }
    rows, gaps = [], []
    for grouping_name, grouping in groupings.items():
        frame = MetricFrame(
            metrics={
                "selection_rate": lambda truth, prediction: float(np.mean(prediction)),
                "tpr": lambda truth, prediction: float(
                    np.sum((truth == 1) & (prediction == 1)) / max(np.sum(truth == 1), 1)
                ),
                "fpr": lambda truth, prediction: float(
                    np.sum((truth == 0) & (prediction == 1)) / max(np.sum(truth == 0), 1)
                ),
                "precision": lambda truth, prediction: float(
                    precision_score(truth, prediction, zero_division=0)
                ),
            },
            y_true=y, y_pred=pred, sensitive_features=grouping,
        )
        for group_value in frame.by_group.index:
            mask = grouping.to_numpy() == group_value
            group_y, group_p = y[mask], p[mask]
            rows.append({
                "grouping": grouping_name, "group": str(group_value),
                "sample_size": int(mask.sum()), **frame.by_group.loc[group_value].to_dict(),
                "roc_auc": _safe_auc(group_y, group_p),
                "mean_predicted_default_rate": float(group_p.mean()),
                "observed_default_rate": float(group_y.mean()),
                "small_sample_warning": bool(mask.sum() < small_group_size),
                "threshold": float(threshold),
            })
        gaps.append({
            "grouping": grouping_name,
            "demographic_parity_difference": float(
                demographic_parity_difference(y, pred, sensitive_features=grouping)
            ),
            "equalized_odds_difference": float(
                equalized_odds_difference(y, pred, sensitive_features=grouping)
            ),
        })
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def bootstrap_disparity_intervals(
    y_true: Sequence[int],
    probability: Sequence[float],
    sensitive: pd.DataFrame,
    *,
    threshold: float,
    n_resamples: int = 1000,
    random_seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Bootstrap DP and EO gaps separately within each sensitive group."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0:
        raise ValueError("Fairness inputs must be non-empty one-dimensional arrays.")
    if len(y) != len(p) or len(y) != len(sensitive):
        raise ValueError("Fairness inputs must align.")
    if not {"SEX", "MARRIAGE", "AGE"}.issubset(sensitive.columns):
        raise ValueError("Sensitive attributes must include SEX, MARRIAGE and AGE.")
    if sensitive[["SEX", "MARRIAGE", "AGE"]].isna().any().any():
        raise ValueError("Sensitive attributes must not contain missing values.")
    if pd.isna(y).any() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Targets must contain binary labels only.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both target classes must be present.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1).")
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap configuration.")
    rng = np.random.default_rng(random_seed)
    alpha = (1 - confidence) / 2
    rows = []
    for name, groups in {
        "SEX": sensitive["SEX"].astype(str).to_numpy(),
        "MARRIAGE": sensitive["MARRIAGE"].astype(str).to_numpy(),
        "AGE_BAND": age_band(sensitive["AGE"]).to_numpy(),
    }.items():
        indices = [np.flatnonzero(groups == group) for group in pd.unique(groups)]
        samples = {"demographic_parity_difference": [], "equalized_odds_difference": []}
        for _ in range(n_resamples):
            chosen = np.concatenate([
                rng.choice(index, size=len(index), replace=True) for index in indices
            ])
            prediction = (p[chosen] >= threshold).astype(int)
            for metric, function in (
                ("demographic_parity_difference", demographic_parity_difference),
                ("equalized_odds_difference", equalized_odds_difference),
            ):
                try:
                    samples[metric].append(float(function(
                        y[chosen], prediction, sensitive_features=groups[chosen]
                    )))
                except ValueError:
                    continue
        for metric, values in samples.items():
            if values:
                lower, upper = np.quantile(values, [alpha, 1 - alpha])
                rows.append({
                    "grouping": name, "metric": metric, "lower": float(lower),
                    "upper": float(upper), "resamples": len(values),
                    "confidence": confidence,
                })
    return pd.DataFrame(rows)
