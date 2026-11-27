"""Independent calibration diagnostics for frozen probability outputs."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.metrics import brier_score_loss, log_loss


class CalibrationInputError(ValueError):
    """Raised when labels and probabilities are not valid aligned vectors."""


def _vectors(y_true: Sequence[int], probability: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise CalibrationInputError("Labels and probabilities must be non-empty aligned vectors.")
    if pd.isna(y).any() or set(np.unique(y).tolist()) != {0, 1}:
        raise CalibrationInputError("Both binary classes must be present without missing labels.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise CalibrationInputError("Probabilities must be finite and in [0, 1].")
    return y.astype(int), np.clip(p, 1e-6, 1 - 1e-6)


def reliability_table(
    y_true: Sequence[int], probability: Sequence[float], n_bins: int = 10
) -> pd.DataFrame:
    """Compute quantile-binned mean predicted and observed default rates."""
    y, p = _vectors(y_true, probability)
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    frame = pd.DataFrame({"y_true": y, "probability": p})
    if np.all(p == p[0]):
        frame["bin"] = 0
    else:
        frame["bin"] = pd.qcut(
            frame["probability"], q=n_bins, labels=False, duplicates="drop"
        )
    result = frame.groupby("bin", observed=True).agg(
        observations=("y_true", "size"),
        mean_predicted=("probability", "mean"),
        observed_rate=("y_true", "mean"),
        minimum_probability=("probability", "min"),
        maximum_probability=("probability", "max"),
    ).reset_index()
    result["absolute_gap"] = (result["mean_predicted"] - result["observed_rate"]).abs()
    return result


def calibration_metrics(
    y_true: Sequence[int], probability: Sequence[float], n_bins: int = 10
) -> dict[str, float | int]:
    """Calculate log loss, Brier, ECE, calibration slope and intercept."""
    y, p = _vectors(y_true, probability)
    bins = reliability_table(y, p, n_bins=n_bins)
    weights = bins["observations"].to_numpy() / len(y)
    ece = float(np.sum(weights * bins["absolute_gap"].to_numpy()))
    x = sm.add_constant(logit(p), has_constant="add")
    try:
        fitted = sm.Logit(y, x).fit(disp=False, maxiter=200)
        intercept, slope = map(float, fitted.params)
    except (ValueError, np.linalg.LinAlgError, sm.tools.sm_exceptions.PerfectSeparationError):
        intercept, slope = float("nan"), float("nan")
    return {
        "n": int(len(y)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "ece": ece,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def score_decile_table(
    y_true: Sequence[int], probability: Sequence[float], n_bins: int = 10
) -> pd.DataFrame:
    """Report observed and predicted default rate by descending score decile."""
    y, p = _vectors(y_true, probability)
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    order = np.argsort(-p, kind="stable")
    chunks = np.array_split(order, min(n_bins, len(order)))
    rows = []
    for rank, indices in enumerate(chunks, start=1):
        rows.append({
            "score_decile": rank,
            "observations": int(len(indices)),
            "mean_predicted_default_rate": float(p[indices].mean()),
            "observed_default_rate": float(y[indices].mean()),
        })
    return pd.DataFrame(rows)


def compare_probability_outputs(
    y_true: Sequence[int],
    raw_probability: Sequence[float],
    calibrated_probability: Sequence[float],
) -> pd.DataFrame:
    """Compare frozen raw and calibrated probabilities; no calibrator is fitted here."""
    raw = calibration_metrics(y_true, raw_probability)
    calibrated = calibration_metrics(y_true, calibrated_probability)
    return pd.DataFrame([
        {"probability_type": "uncalibrated", **raw},
        {"probability_type": "calibrated", **calibrated},
    ])
