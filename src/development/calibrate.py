"""Validation-only probability calibration and decision-threshold selection."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

LOGGER = logging.getLogger(__name__)
MODELS = ("logistic_regression", "random_forest", "xgboost")
SIMPLICITY = {name: index for index, name in enumerate(MODELS, start=1)}
THRESHOLDS = tuple(np.round(np.arange(0.10, 0.91, 0.10), 2))
PREDICTION_COLUMNS = (
    "model_name",
    "validation_position",
    "row_index",
    "y_true",
    "raw_probability",
)


class CalibrationInputError(ValueError):
    """Raised when validation predictions or split evidence are inconsistent."""


class CalibrationTradeoffError(RuntimeError):
    """Raised when calibration metrics do not identify one common method."""


class UnregisteredCriteriaError(RuntimeError):
    """Raised when development candidate selection is attempted before registration."""


def _vectors(
    labels: Sequence[int],
    probs: Sequence[float],
    clip: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    p = np.asarray(probs, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise CalibrationInputError("Labels and probabilities must be non-empty aligned vectors.")
    if pd.isna(y).any() or not set(np.unique(y).tolist()).issubset({0, 1}):
        raise CalibrationInputError(
            "Labels must contain binary values 0 and 1 without missing data."
        )
    if len(np.unique(y)) != 2:
        raise CalibrationInputError("Both target classes must be present.")
    if not 0 < clip < 0.5 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise CalibrationInputError("Probabilities must be finite values within [0, 1].")
    return y.astype(int), np.clip(p, clip, 1 - clip)


def _key_tokens(values: Sequence[Any]) -> list[str]:
    tokens = []
    for value in values:
        if pd.isna(value):
            raise CalibrationInputError("Validation row keys cannot contain missing values.")
        if isinstance(value, np.generic):
            value = value.item()
        tokens.append(json.dumps(value, sort_keys=True, default=str))
    return tokens


class IdentityCalibrator:
    """Clip raw probabilities without fitting a calibration mapping."""

    def __init__(self, clip: float = 1e-6):
        self.clip = clip

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> IdentityCalibrator:
        _vectors(labels, probs, self.clip)
        return self

    def predict(self, probs: Sequence[float]) -> np.ndarray:
        values = np.asarray(probs, dtype=float)
        if (
            values.ndim != 1
            or not np.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()
        ):
            raise CalibrationInputError("Invalid probabilities supplied to calibrator.")
        return np.clip(values, self.clip, 1 - self.clip)


class PlattCalibrator(IdentityCalibrator):
    """Fit sigmoid scaling to logits of clipped raw probabilities."""

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> PlattCalibrator:
        y, p = _vectors(labels, probs, self.clip)
        x = logit(p)
        prevalence = np.clip(y.mean(), self.clip, 1 - self.clip)
        initial = np.array([logit(prevalence), 1.0])

        def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
            z = beta[0] + beta[1] * x
            residual = expit(z) - y
            loss = np.mean(np.logaddexp(0, z) - y * z)
            gradient = np.array([residual.mean(), np.mean(residual * x)])
            return float(loss), gradient

        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=((-30, 30), (-30, 30)),
            options={"maxiter": 2000},
        )
        if not result.success:
            raise RuntimeError(f"Platt calibration failed: {result.message}")
        self.intercept_, self.slope_ = map(float, result.x)
        return self

    def predict(self, probs: Sequence[float]) -> np.ndarray:
        if not hasattr(self, "slope_"):
            raise RuntimeError("Fit PlattCalibrator before prediction.")
        raw = IdentityCalibrator.predict(self, probs)
        return np.clip(
            expit(self.intercept_ + self.slope_ * logit(raw)),
            self.clip,
            1 - self.clip,
        )


class IsotonicCalibrator(IdentityCalibrator):
    """Fit monotonic isotonic regression to clipped raw probabilities."""

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> IsotonicCalibrator:
        y, p = _vectors(labels, probs, self.clip)
        self.model_ = IsotonicRegression(
            y_min=0,
            y_max=1,
            increasing=True,
            out_of_bounds="clip",
        ).fit(p, y)
        return self

    def predict(self, probs: Sequence[float]) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("Fit IsotonicCalibrator before prediction.")
        raw = IdentityCalibrator.predict(self, probs)
        return np.clip(self.model_.predict(raw), self.clip, 1 - self.clip)

    @property
    def distinct_output_levels(self) -> int:
        return int(np.unique(self.model_.y_thresholds_).size)


def fit_calibrator(
    method: str,
    probs: Sequence[float],
    labels: Sequence[int],
    clip: float = 1e-6,
) -> IdentityCalibrator:
    classes = {
        "none": IdentityCalibrator,
        "platt": PlattCalibrator,
        "isotonic": IsotonicCalibrator,
    }
    if method not in classes:
        raise ValueError(f"Unsupported calibration method: {method}")
    return classes[method](clip).fit(probs, labels)


def reliability_bins(
    labels: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
    clip: float = 1e-6,
) -> pd.DataFrame:
    y, p = _vectors(labels, probs, clip)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two.")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) == 1:
        bin_ids = np.zeros(len(p), dtype=int)
    else:
        bin_ids = np.digitize(p, edges[1:-1], right=True)
    rows = []
    for index in np.unique(bin_ids):
        mask = bin_ids == index
        rows.append(
            {
                "bin": int(index) + 1,
                "count": int(mask.sum()),
                "mean_predicted_probability": float(p[mask].mean()),
                "observed_default_rate": float(y[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def _calibration_line(
    labels: np.ndarray,
    probs: np.ndarray,
    clip: float,
) -> tuple[float, float]:
    values = logit(np.clip(probs, clip, 1 - clip))
    if np.unique(values).size < 2:
        return float("nan"), float("nan")

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        z = beta[0] + beta[1] * values
        residual = expit(z) - labels
        loss = np.mean(np.logaddexp(0, z) - labels * z)
        gradient = np.array([residual.mean(), np.mean(residual * values)])
        return float(loss), gradient

    initial = [float(logit(np.clip(labels.mean(), clip, 1 - clip))), 1.0]
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=((-30, 30), (-30, 30)),
        options={"maxiter": 2000},
    )
    if not result.success:
        return float("nan"), float("nan")
    return float(result.x[0]), float(result.x[1])


def calibration_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
    clip: float = 1e-6,
) -> dict[str, float | int]:
    y, p = _vectors(labels, probs, clip)
    bins = reliability_bins(y, p, n_bins, clip)
    ece = np.average(
        np.abs(bins.observed_default_rate - bins.mean_predicted_probability),
        weights=bins["count"],
    )
    intercept, slope = _calibration_line(y, p, clip)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "expected_calibration_error": float(ece),
        "calibration_bin_count": int(len(bins)),
    }


def cross_fit_calibration(
    labels: Sequence[int],
    raw_probability: Sequence[float],
    duplicate_group_ids: Sequence[Any],
    row_keys: Sequence[Any] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, IdentityCalibrator], dict[str, int]]:
    """Return group-held-out calibration predictions and full-validation calibrators."""
    y, probs = _vectors(labels, raw_probability)
    groups = np.asarray(duplicate_group_ids, dtype=object)
    if groups.ndim != 1 or len(groups) != len(y) or pd.isna(groups).any():
        raise CalibrationInputError("Duplicate-group IDs must be complete and aligned with labels.")
    group_labels = pd.DataFrame({"group": groups, "label": y}).groupby("group")[
        "label"
    ].nunique()
    if (group_labels > 1).any():
        raise CalibrationInputError("A duplicate group contains inconsistent target labels.")
    if n_splits < 2:
        raise CalibrationInputError("n_splits must be at least two.")
    group_counts = pd.DataFrame({"group": groups, "label": y}).drop_duplicates()
    groups_per_class = group_counts.groupby("label")["group"].nunique()
    if len(groups_per_class) != 2 or (groups_per_class < n_splits).any():
        raise CalibrationInputError(
            "Each target class must contain at least n_splits independent duplicate groups."
        )
    if row_keys is None:
        keys = np.arange(len(y))
    else:
        keys = np.asarray(row_keys, dtype=object)
        if keys.ndim != 1 or len(keys) != len(y) or len(set(_key_tokens(keys))) != len(keys):
            raise CalibrationInputError("Row keys must be unique and aligned with labels.")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    oof = {
        "platt_probability": np.full(len(y), np.nan),
        "isotonic_probability": np.full(len(y), np.nan),
    }
    fold_ids = np.full(len(y), -1, dtype=int)
    counts = np.zeros(len(y), dtype=int)

    for fold, (fit_rows, hold_rows) in enumerate(
        splitter.split(np.zeros(len(y)), y, groups=groups),
        start=1,
    ):
        fit_groups = set(groups[fit_rows])
        hold_groups = set(groups[hold_rows])
        if fit_groups.intersection(hold_groups):
            raise RuntimeError("A duplicate group crossed a calibration fold boundary.")
        if len(np.unique(y[fit_rows])) != 2 or len(np.unique(y[hold_rows])) != 2:
            raise CalibrationInputError(
                "Every grouped fold must contain both target classes in fit and held-out rows."
            )
        counts[hold_rows] += 1
        fold_ids[hold_rows] = fold
        for method, column in (
            ("platt", "platt_probability"),
            ("isotonic", "isotonic_probability"),
        ):
            model = fit_calibrator(method, probs[fit_rows], y[fit_rows])
            oof[column][hold_rows] = model.predict(probs[hold_rows])

    if not np.all(counts == 1) or np.isnan(oof["platt_probability"]).any():
        raise RuntimeError("Each validation row must receive exactly one held-out prediction.")
    if np.isnan(oof["isotonic_probability"]).any():
        raise RuntimeError("Isotonic calibration did not produce every held-out prediction.")

    predictions = pd.DataFrame(
        {
            "validation_position": np.arange(len(y), dtype=np.int64),
            "row_index": keys,
            "duplicate_group_id": groups,
            "y_true": y,
            "raw_probability": probs,
            "platt_probability": oof["platt_probability"],
            "isotonic_probability": oof["isotonic_probability"],
            "fold": fold_ids,
        }
    )
    columns = {
        "raw": "raw_probability",
        "platt": "platt_probability",
        "isotonic": "isotonic_probability",
    }
    rows = [
        {
            "method": method,
            "metric_scope": (
                "held_out_validation" if method == "raw"
                else "group_out_of_fold_validation"
            ),
            **calibration_metrics(y, predictions[column], n_bins),
        }
        for method, column in columns.items()
    ]
    metrics = pd.DataFrame(rows)

    final_models = {
        method: fit_calibrator(method, probs, y)
        for method in ("platt", "isotonic")
    }
    diagnostics = {
        "validation_rows": int(len(y)),
        "duplicate_groups": int(pd.Series(groups).nunique()),
        "folds": int(n_splits),
        "isotonic_distinct_output_levels": final_models["isotonic"].distinct_output_levels,
        "final_fit_rows": int(len(y)),
    }
    return predictions, metrics, final_models, diagnostics


def choose_calibration_method(
    metrics: pd.DataFrame,
    tolerance: float = 1e-12,
) -> str:
    """Choose one calibrated method only when log loss and Brier share a unique winner."""
    candidates = metrics.loc[metrics["method"].isin(["platt", "isotonic"])]
    winners = []
    for metric in ("log_loss", "brier_score"):
        subset = candidates.dropna(subset=[metric])
        if subset.empty:
            raise CalibrationTradeoffError(f"No usable {metric} results.")
        values = subset[metric].to_numpy(dtype=float)
        minimum = values.min()
        best = subset.loc[
            np.isclose(values, minimum, rtol=0, atol=tolerance),
            "method",
        ].tolist()
        if len(best) != 1:
            raise CalibrationTradeoffError(f"{metric} tie requires an explicit review.")
        winners.append(best[0])
    if winners[0] != winners[1]:
        raise CalibrationTradeoffError(
            f"Log loss favours {winners[0]}, Brier score favours {winners[1]}."
        )
    return winners[0]


def threshold_cost_table(
    labels: Sequence[int],
    probs: Sequence[float],
    thresholds: Sequence[float] = THRESHOLDS,
    false_negative_cost: float = 5.0,
    false_positive_cost: float = 1.0,
) -> pd.DataFrame:
    y, p = _vectors(labels, probs)
    values = np.asarray(thresholds, dtype=float)
    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("Thresholds must be finite values within [0, 1].")
    if len(np.unique(values)) != len(values):
        raise ValueError("Thresholds must be unique.")
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("False-negative and false-positive costs must be non-negative.")

    rows = []
    for threshold in values:
        predicted = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        cost = false_negative_cost * fn + false_positive_cost * fp
        rows.append(
            {
                "threshold": float(threshold),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": float(precision_score(y, predicted, zero_division=0)),
                "recall": float(recall_score(y, predicted, zero_division=0)),
                "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
                "f1": float(f1_score(y, predicted, zero_division=0)),
                "accuracy": float(accuracy_score(y, predicted)),
                "total_expected_cost": float(cost),
                "average_expected_cost": float(cost / len(y)),
            }
        )
    return pd.DataFrame(rows).sort_values("threshold", ignore_index=True)


def select_cost_minimizing_threshold(table: pd.DataFrame) -> float:
    required = {"threshold", "average_expected_cost"}
    if table.empty or not required.issubset(table.columns):
        raise ValueError("A non-empty threshold cost table is required.")
    costs = table["average_expected_cost"].to_numpy(dtype=float)
    if not np.isfinite(costs).all():
        raise ValueError("Threshold costs must be finite.")
    tied = table.loc[np.isclose(costs, costs.min(), rtol=0, atol=1e-12)].copy()
    tied["distance"] = (tied["threshold"].astype(float) - 0.5).abs()
    return float(
        tied.sort_values(
            ["distance", "threshold"],
            ascending=[True, False],
        ).iloc[0]["threshold"]
    )


def _normalise_prediction_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    producer_name = "probability_raw"
    canonical_name = "raw_probability"
    if producer_name in data.columns:
        if canonical_name in data.columns:
            left = pd.to_numeric(data[producer_name], errors="coerce")
            right = pd.to_numeric(data[canonical_name], errors="coerce")
            if not np.allclose(left, right, equal_nan=True):
                raise CalibrationInputError(
                    "The producer and canonical probability columns disagree."
                )
            data = data.drop(columns=[producer_name])
        else:
            data = data.rename(columns={producer_name: canonical_name})
    return data


def validate_validation_predictions(
    frame: pd.DataFrame,
    *,
    expected_row_keys: Sequence[Any],
    expected_labels: Sequence[int],
    duplicate_group_ids: Sequence[Any],
    expected_models: Sequence[str] | None = None,
    split_name: str = "validation",
) -> pd.DataFrame:
    """Validate training output against source-row keys and persisted validation labels."""
    if split_name.strip().lower() != "validation":
        raise CalibrationInputError("Only validation predictions may be calibrated.")
    data = _normalise_prediction_probabilities(frame)
    missing = set(PREDICTION_COLUMNS) - set(data.columns)
    if missing:
        raise CalibrationInputError(f"Prediction artifact is missing columns: {sorted(missing)}")
    if data[list(PREDICTION_COLUMNS)].isna().any().any():
        raise CalibrationInputError("Prediction artifact contains missing required values.")

    row_keys = list(expected_row_keys)
    key_tokens = _key_tokens(row_keys)
    if not row_keys or len(set(key_tokens)) != len(key_tokens):
        raise CalibrationInputError("Expected validation row keys must be non-empty and unique.")
    labels, _ = _vectors(expected_labels, np.full(len(expected_labels), 0.5))
    if len(labels) != len(row_keys):
        raise CalibrationInputError("Expected validation labels do not match the row-key count.")
    groups = np.asarray(duplicate_group_ids, dtype=object)
    if len(groups) != len(row_keys) or pd.isna(groups).any():
        raise CalibrationInputError("Validation duplicate-group IDs are missing or misaligned.")

    data["model_name"] = data["model_name"].astype(str)
    if not set(data["model_name"]).issubset(MODELS):
        raise CalibrationInputError("Prediction artifact contains an unknown candidate model.")
    model_names = sorted(data["model_name"].unique())
    if not model_names:
        raise CalibrationInputError("Prediction artifact contains no candidate models.")
    if expected_models is not None and set(model_names) != set(expected_models):
        raise CalibrationInputError(
                "Prediction candidates do not match the trained model manifests."
            )

    expected_positions = np.arange(len(row_keys), dtype=np.int64)
    expected_tokens = key_tokens
    validated = []
    for name in model_names:
        part = data.loc[data["model_name"] == name].copy()
        if part.duplicated(["validation_position"]).any():
            raise CalibrationInputError(f"{name} contains duplicate validation positions.")
        if part.duplicated(["row_index"]).any():
            raise CalibrationInputError(f"{name} contains duplicate validation row keys.")
        positions = pd.to_numeric(part["validation_position"], errors="coerce")
        if positions.isna().any() or not np.equal(positions, positions.astype(int)).all():
            raise CalibrationInputError(f"{name} has invalid validation positions.")
        part["validation_position"] = positions.astype(int)
        part = part.sort_values("validation_position").reset_index(drop=True)
        if not np.array_equal(part["validation_position"].to_numpy(), expected_positions):
            raise CalibrationInputError(f"{name} has missing or extra validation positions.")
        if _key_tokens(part["row_index"].tolist()) != expected_tokens:
            raise CalibrationInputError(f"{name} validation row keys do not match split evidence.")
        y, probs = _vectors(part["y_true"].to_numpy(), part["raw_probability"].to_numpy())
        if not np.array_equal(y, labels):
            raise CalibrationInputError(f"{name} validation labels do not match split evidence.")
        part["y_true"] = y
        part["raw_probability"] = probs
        part["duplicate_group_id"] = groups
        validated.append(part)

    result = pd.concat(validated, ignore_index=True)
    result["validation_position"] = result["validation_position"].astype(np.int64)
    return result


def _json_index_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return format(value, ".17g")
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def _membership_hash(row_keys: Sequence[Any]) -> str:
    values = [_json_index_value(value) for value in row_keys]
    values.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_split_evidence(
    manifest: Mapping[str, Any],
    index_rows: pd.DataFrame,
) -> tuple[list[Any], np.ndarray, str]:
    """Read validation keys and groups without loading or using test outcomes."""
    required = {"source_row_index", "split", "duplicate_group_id"}
    missing = required - set(index_rows.columns)
    if missing:
        raise CalibrationInputError(f"Split index file is missing columns: {sorted(missing)}")
    if index_rows[list(required)].isna().any().any():
        raise CalibrationInputError("Split index file contains missing row or group identifiers.")
    if index_rows["source_row_index"].duplicated().any():
        raise CalibrationInputError("Split index file contains duplicated source row keys.")
    if set(index_rows["split"].astype(str)) != {"train", "validation", "test"}:
        raise CalibrationInputError(
            "Split index file must contain train, validation and test rows."
        )
    if (
        manifest.get("split_overlap") is not False
        or manifest.get("all_rows_assigned_once") is not True
    ):
        raise CalibrationInputError(
            "Split manifest does not confirm complete non-overlapping splits."
        )
    source_hash = manifest.get("source_dataframe_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise CalibrationInputError("Split manifest has no valid source-data checksum.")
    saved_splits = manifest.get("splits", {})
    if set(saved_splits) != {"train", "validation", "test"}:
        raise CalibrationInputError("Split manifest is missing one or more split records.")

    group_splits = index_rows.groupby("duplicate_group_id")["split"].nunique()
    if (group_splits > 1).any():
        raise CalibrationInputError("A duplicate group crosses saved data-split boundaries.")

    for split_name in ("train", "validation", "test"):
        part = index_rows.loc[index_rows["split"] == split_name]
        row_keys = saved_splits[split_name].get("source_row_indices")
        expected_hash = saved_splits[split_name].get("membership_sha256")
        if not isinstance(row_keys, list) or not row_keys:
            raise CalibrationInputError(f"Split manifest has no row keys for {split_name}.")
        if _key_tokens(part["source_row_index"].tolist()) != _key_tokens(row_keys):
            raise CalibrationInputError(
                f"Saved {split_name} row keys do not match the split manifest."
            )
        if _membership_hash(row_keys) != expected_hash:
            raise CalibrationInputError(f"Saved {split_name} membership hash is invalid.")

    validation = index_rows.loc[index_rows["split"] == "validation"].copy()
    row_keys = saved_splits["validation"]["source_row_indices"]
    group_ids = validation["duplicate_group_id"].to_numpy()
    return row_keys, group_ids, str(saved_splits["validation"]["membership_sha256"])


def validate_label_distribution(
    labels: Sequence[int],
    target_distribution: Mapping[str, Any],
) -> None:
    values, _ = _vectors(labels, np.full(len(labels), 0.5))
    actual = {str(label): int(count) for label, count in pd.Series(values).value_counts().items()}
    expected = {
        str(label): int(details["count"])
        for label, details in target_distribution.items()
    }
    if actual != expected:
        raise CalibrationInputError(
            "Training prediction labels do not match the validation target distribution "
            "in the split manifest."
        )


def select_champion(candidates: pd.DataFrame, criteria: Mapping[str, Any]):
    """Rank a development candidate under registered criteria; this is not approval."""
    if str(criteria.get("status", "")).lower() != "registered":
        raise UnregisteredCriteriaError(
            "Candidate ranking is blocked until criteria are registered."
        )
    selection = criteria["selection"]
    tolerance = float(selection["roc_auc_tolerance"])
    low = float(selection["calibration_slope"]["minimum"])
    high = float(selection["calibration_slope"]["maximum"])
    required = {
        "model_name",
        "cv_neg_log_loss",
        "cv_roc_auc",
        "validation_roc_auc",
        "calibration_method",
        "calibration_log_loss",
        "calibration_brier_score",
        "calibration_slope",
        "calibration_intercept",
    }
    if not required.issubset(candidates.columns) or candidates["model_name"].duplicated().any():
        raise ValueError("Candidate table lacks required fields or contains duplicate models.")
    if not set(candidates["model_name"]).issubset(SIMPLICITY):
        raise ValueError("Candidate table contains an unknown model.")
    result = candidates.copy()
    result["validation_roc_auc"] = pd.to_numeric(
        result["validation_roc_auc"], errors="coerce"
    )
    result["calibration_slope"] = pd.to_numeric(
        result["calibration_slope"], errors="coerce"
    )
    if result["validation_roc_auc"].notna().sum() == 0:
        result["auc_difference_from_best"] = np.nan
        result["complexity_rank"] = result["model_name"].map(SIMPLICITY)
        result["eligible"] = False
        result["selection_outcome"] = "No eligible development candidate"
        return None, result

    best_auc = result["validation_roc_auc"].max()
    result["auc_difference_from_best"] = best_auc - result["validation_roc_auc"]
    result["complexity_rank"] = result["model_name"].map(SIMPLICITY)
    result["eligible"] = (
        result["validation_roc_auc"].notna()
        & (result["auc_difference_from_best"] <= tolerance)
        & result["calibration_slope"].between(low, high, inclusive="both")
    )
    result["selection_outcome"] = np.where(
        result["eligible"],
        "Eligible development candidate",
        "Not eligible",
    )
    eligible = result.loc[result["eligible"]].sort_values(
        ["complexity_rank", "cv_neg_log_loss"],
        ascending=[True, True],
        na_position="last",
    )
    if eligible.empty:
        result["selection_outcome"] = "No eligible development candidate"
        return None, result
    candidate = str(eligible.iloc[0]["model_name"])
    result.loc[
        result["model_name"] == candidate,
        "selection_outcome",
    ] = "Preferred development candidate; independent review required"
    return candidate, result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def persist_calibrator(
    calibrator: IdentityCalibrator,
    *,
    output_dir: Path,
    model_name: str,
    model_version: str,
    original_model_path: Path,
    original_model_sha256: str,
    training_model_identifier: str,
    validation_split_hash: str,
    split_manifest_sha256: str,
    validation_predictions_sha256: str,
    duplicate_group_count: int,
    oof_metrics: Mapping[str, Any],
    threshold: float,
    false_negative_cost: float,
    false_positive_cost: float,
    random_seed: int = 42,
    source_commit: str = "",
    source_dataframe_sha256: str = "",
) -> tuple[Path, Path]:
    if not original_model_path.is_file() or not validation_split_hash:
        raise FileNotFoundError("A verified model artifact and validation split hash are required.")
    actual_model_hash = sha256_file(original_model_path)
    if actual_model_hash != original_model_sha256:
        raise CalibrationInputError(f"Model artifact checksum mismatch for {model_name}.")
    if not split_manifest_sha256 or not validation_predictions_sha256:
        raise CalibrationInputError("Split and prediction artifact checksums are required.")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{model_name}_calibrator.joblib"
    manifest_path = output_dir / f"{model_name}_calibration_manifest.json"
    joblib.dump(calibrator, model_path)

    if isinstance(calibrator, IsotonicCalibrator):
        method = "isotonic"
    elif isinstance(calibrator, PlattCalibrator):
        method = "platt"
    else:
        method = "none"

    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "pandas", "joblib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"

    manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "original_model_artifact": str(original_model_path),
        "original_model_sha256": actual_model_hash,
        "calibration_method": method,
        "calibrator_artifact": str(model_path),
        "calibrator_sha256": sha256_file(model_path),
        "training_model_identifier": training_model_identifier,
        "source_dataframe_sha256": source_dataframe_sha256,
        "validation_split_sha256": validation_split_hash,
        "split_manifest_sha256": split_manifest_sha256,
        "validation_predictions_sha256": validation_predictions_sha256,
        "duplicate_group_count": int(duplicate_group_count),
        "calibration_metrics_scope": "group_out_of_fold_validation",
        "calibration_metrics": dict(oof_metrics),
        "final_calibrator_fit_rows": int(oof_metrics.get("validation_rows", 0)),
        "selected_threshold": float(threshold),
        "false_negative_cost": float(false_negative_cost),
        "false_positive_cost": float(false_positive_cost),
        "random_seed": int(random_seed),
        "python_version": platform.python_version(),
        "dependency_versions": versions,
        "training_source_commit": source_commit,
        "calibration_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return model_path, manifest_path


def _write_reliability_plot(
    frame: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    columns = {
        "Raw": "raw_probability",
        "Platt": "platt_probability",
        "Isotonic": "isotonic_probability",
    }
    fig, ax = plt.subplots(figsize=(7, 6))
    for label, column in columns.items():
        bins = reliability_bins(frame["y_true"], frame[column])
        ax.plot(
            bins["mean_predicted_probability"],
            bins["observed_default_rate"],
            marker="o",
            label=label,
        )
    ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    ax.set(
        title=f"{model_name} group-out-of-fold reliability",
        xlabel="Mean predicted probability",
        ylabel="Observed default rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_mapping_plot(
    frame: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    order = np.argsort(frame["raw_probability"].to_numpy())
    raw = frame["raw_probability"].to_numpy()[order]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        raw,
        frame["platt_probability"].to_numpy()[order],
        label="Platt",
    )
    ax.plot(
        raw,
        frame["isotonic_probability"].to_numpy()[order],
        label="Isotonic",
    )
    ax.plot([0, 1], [0, 1], "--", label="Identity")
    ax.set(
        title=f"{model_name} calibration mappings",
        xlabel="Raw probability",
        ylabel="Calibrated probability",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_calibration_workflow(
    predictions: pd.DataFrame,
    *,
    row_keys: Sequence[Any],
    labels: Sequence[int],
    duplicate_group_ids: Sequence[Any],
    validation_split_hash: str,
    split_manifest_sha256: str,
    validation_predictions_sha256: str,
    source_dataframe_sha256: str,
    model_metadata: Mapping[str, Mapping[str, Any]],
    cv_metrics: pd.DataFrame,
    criteria: Mapping[str, Any],
    output_dir: Path,
    calibrated_artifact_dir: Path,
    false_negative_cost: float = 5.0,
    false_positive_cost: float = 1.0,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Path]:
    """Calibrate verified validation predictions and write measured outputs."""
    import matplotlib.pyplot as plt

    if not validation_split_hash or not split_manifest_sha256:
        raise CalibrationInputError("Verified validation split evidence is required.")
    candidate_names = list(model_metadata)
    if not candidate_names:
        raise CalibrationInputError("No trained candidate model manifests were supplied.")

    data = validate_validation_predictions(
        predictions,
        expected_row_keys=row_keys,
        expected_labels=labels,
        duplicate_group_ids=duplicate_group_ids,
        expected_models=candidate_names,
        split_name="validation",
    )

    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metric_tables = []
    reliability_tables = []
    oof_tables = []
    selected_rows = []
    threshold_tables = []
    threshold_summaries = []
    candidate_rows = []
    written: dict[str, Path] = {}

    for model_name in candidate_names:
        part = data.loc[data["model_name"] == model_name].sort_values(
            "validation_position"
        ).reset_index(drop=True)
        oof, metrics, final_models, diagnostics = cross_fit_calibration(
            part["y_true"].to_numpy(),
            part["raw_probability"].to_numpy(),
            part["duplicate_group_id"].to_numpy(),
            row_keys=part["row_index"].tolist(),
            n_splits=n_splits,
            random_state=random_state,
        )
        metrics.insert(0, "model_name", model_name)
        metric_tables.append(metrics)
        oof.insert(0, "model_name", model_name)
        oof_tables.append(oof)

        for method, column in (
            ("raw", "raw_probability"),
            ("platt", "platt_probability"),
            ("isotonic", "isotonic_probability"),
        ):
            bins = reliability_bins(oof["y_true"], oof[column])
            bins.insert(0, "method", method)
            bins.insert(0, "model_name", model_name)
            reliability_tables.append(bins)

        _write_reliability_plot(
            oof,
            model_name,
            figures_dir / f"reliability_{model_name}.png",
        )
        _write_mapping_plot(
            oof,
            model_name,
            figures_dir / f"mapping_{model_name}.png",
        )

        selected_method = None
        selection_status = "selected"
        try:
            selected_method = choose_calibration_method(metrics)
        except CalibrationTradeoffError as error:
            selection_status = f"review_required: {error}"

        selected_rows.append(
            {
                "model_name": model_name,
                "selected_method": selected_method or "REVIEW_REQUIRED",
                "status": selection_status,
                **diagnostics,
            }
        )

        selected_thresholds = {}
        probability_columns = {
            "raw": "raw_probability",
            "platt": "platt_probability",
            "isotonic": "isotonic_probability",
        }
        for method, column in probability_columns.items():
            costs = threshold_cost_table(
                oof["y_true"].to_numpy(),
                oof[column].to_numpy(),
                false_negative_cost=false_negative_cost,
                false_positive_cost=false_positive_cost,
            )
            threshold = select_cost_minimizing_threshold(costs)
            selected_thresholds[method] = threshold
            costs.insert(0, "calibration_method", method)
            costs.insert(0, "model_name", model_name)
            costs["is_selected_method"] = method == selected_method
            costs["is_default_threshold"] = np.isclose(costs["threshold"], 0.5)
            costs["is_selected_threshold"] = np.isclose(
                costs["threshold"], threshold
            )
            costs["false_negative_cost"] = false_negative_cost
            costs["false_positive_cost"] = false_positive_cost
            threshold_tables.append(costs)

            for decision, value in (
                ("default_0.50", 0.50),
                ("cost_minimizing", threshold),
            ):
                row = costs.loc[np.isclose(costs["threshold"], value)]
                values = row.iloc[0].to_dict()
                threshold_summaries.append(
                    {
                        "model_name": model_name,
                        "calibration_method": method,
                        "is_selected_method": method == selected_method,
                        "decision": decision,
                        **values,
                    }
                )

        if selected_method is None:
            continue
        selected_threshold = selected_thresholds[selected_method]

        method_metrics = metrics.loc[metrics["method"] == selected_method].iloc[0]
        raw_metrics = metrics.loc[metrics["method"] == "raw"].iloc[0]
        cv_row = cv_metrics.loc[cv_metrics["model"] == model_name]
        if len(cv_row) != 1:
            raise CalibrationInputError(
                f"Cross-validation summary is missing one unique row for {model_name}."
            )
        candidate_rows.append(
            {
                "model_name": model_name,
                "cv_neg_log_loss": float(cv_row.iloc[0]["cv_neg_log_loss_mean"]),
                "cv_roc_auc": float(cv_row.iloc[0]["cv_roc_auc_mean"]),
                "validation_roc_auc": float(raw_metrics["roc_auc"]),
                "calibration_method": selected_method,
                "calibration_log_loss": float(method_metrics["log_loss"]),
                "calibration_brier_score": float(method_metrics["brier_score"]),
                "calibration_slope": float(method_metrics["calibration_slope"]),
                "calibration_intercept": float(method_metrics["calibration_intercept"]),
            }
        )

        meta = model_metadata[model_name]
        artifact_path, manifest_path = persist_calibrator(
            final_models[selected_method],
            output_dir=calibrated_artifact_dir,
            model_name=model_name,
            model_version=str(meta["model_version"]),
            original_model_path=Path(meta["artifact_path"]),
            original_model_sha256=str(meta["artifact_sha256"]),
            training_model_identifier=str(meta["training_model_identifier"]),
            validation_split_hash=validation_split_hash,
            split_manifest_sha256=split_manifest_sha256,
            validation_predictions_sha256=validation_predictions_sha256,
            duplicate_group_count=diagnostics["duplicate_groups"],
            oof_metrics={
                **method_metrics.to_dict(),
                "validation_rows": diagnostics["validation_rows"],
                "duplicate_groups": diagnostics["duplicate_groups"],
                "folds": diagnostics["folds"],
            },
            threshold=selected_threshold,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
            random_seed=random_state,
            source_commit=str(meta.get("source_git_commit", "")),
            source_dataframe_sha256=source_dataframe_sha256,
        )
        written[f"{model_name}_calibrator"] = artifact_path
        written[f"{model_name}_manifest"] = manifest_path

    comparison = pd.concat(metric_tables, ignore_index=True)
    reliability = pd.concat(reliability_tables, ignore_index=True)
    oof_predictions = pd.concat(oof_tables, ignore_index=True)
    selected = pd.DataFrame(selected_rows)
    comparison_path = tables_dir / "calibration_comparison.csv"
    reliability_path = tables_dir / "calibration_reliability_bins.csv"
    oof_path = tables_dir / "calibration_oof_predictions.csv"
    selected_path = tables_dir / "selected_calibration_methods.csv"
    comparison.to_csv(comparison_path, index=False)
    reliability.to_csv(reliability_path, index=False)
    oof_predictions.to_csv(oof_path, index=False)
    selected.to_csv(selected_path, index=False)
    written.update(
        {
            "calibration_comparison": comparison_path,
            "calibration_reliability_bins": reliability_path,
            "calibration_oof_predictions": oof_path,
            "selected_calibration_methods": selected_path,
        }
    )

    if threshold_tables:
        threshold_path = tables_dir / "threshold_cost_comparison.csv"
        summary_path = tables_dir / "threshold_decision_comparison.csv"
        costs = pd.concat(threshold_tables, ignore_index=True)
        summaries = pd.DataFrame(threshold_summaries)
        costs.to_csv(threshold_path, index=False)
        summaries.to_csv(summary_path, index=False)
        threshold_figure, axis = plt.subplots(figsize=(8, 5))
        for (model_name, method), rows in costs.groupby(
            ["model_name", "calibration_method"]
        ):
            axis.plot(
                rows["threshold"],
                rows["average_expected_cost"],
                marker="o",
                label=f"{model_name} — {method}",
            )
        axis.set(
            title="Threshold versus average validation cost",
            xlabel="Decision threshold",
            ylabel="Average expected cost per validation row",
        )
        axis.legend()
        threshold_figure.tight_layout()
        threshold_figure.savefig(
            figures_dir / "threshold_expected_cost.png",
            dpi=160,
        )
        plt.close(threshold_figure)
        written["threshold_cost_comparison"] = threshold_path
        written["threshold_decision_comparison"] = summary_path

    criteria_path = tables_dir / "development_candidate_selection.csv"
    if str(criteria.get("status", "")).lower() != "registered":
        blocked = pd.DataFrame(
            [
                {
                    "model_name": name,
                    "selection_status": "blocked",
                    "reason": "Validation criteria are not registered.",
                }
                for name in candidate_names
            ]
        )
        blocked.to_csv(criteria_path, index=False)
    elif len(candidate_rows) == len(candidate_names):
        candidate = pd.DataFrame(candidate_rows)
        preferred, ranking = select_champion(candidate, criteria)
        ranking.insert(0, "preferred_development_candidate", preferred)
        ranking["final_approval"] = "Not assessed; independent validation is required."
        ranking.to_csv(criteria_path, index=False)
    else:
        pd.DataFrame(
            [
                {
                    "model_name": name,
                    "selection_status": "blocked",
                    "reason": "A calibration method was not resolved for every candidate.",
                }
                for name in candidate_names
            ]
        ).to_csv(criteria_path, index=False)
    written["development_candidate_selection"] = criteria_path
    return written


def run_calibration_from_artifacts(
    project_root: Path = Path("."),
    *,
    params_path: Path | None = None,
    predictions_path: Path | None = None,
    cv_metrics_path: Path | None = None,
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
    output_dir: Path | None = None,
    calibrated_artifact_dir: Path | None = None,
    n_splits: int = 5,
) -> dict[str, Path]:
    """Calibrate the saved validation predictions using persisted split evidence only."""
    import yaml

    root = Path(project_root).resolve()
    params_file = Path(params_path) if params_path else root / "params.yaml"
    if not params_file.is_absolute():
        params_file = root / params_file
    with params_file.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle) or {}

    prediction_file = Path(
        predictions_path or root / "data/processed/validation_predictions.parquet"
    )
    cv_file = Path(cv_metrics_path or root / "reports/tables/model_cv_comparison.csv")
    model_dir = Path(models_dir or root / "models")
    data_dir = Path(
        processed_dir
        or root / params.get("data", {}).get("processed_path", "data/processed")
    )
    reports_dir = Path(output_dir or root / "reports")
    calibrated_dir = Path(calibrated_artifact_dir or root / "models/calibrated")
    paths = (prediction_file, cv_file, model_dir, data_dir, reports_dir, calibrated_dir)
    resolved = tuple(path if path.is_absolute() else root / path for path in paths)
    prediction_file, cv_file, model_dir, data_dir, reports_dir, calibrated_dir = resolved
    if not prediction_file.is_file():
        raise FileNotFoundError(
            f"Validation prediction artifact not found: {prediction_file}"
        )
    if not cv_file.is_file():
        raise FileNotFoundError(f"Model comparison file not found: {cv_file}")

    split_manifest_path = data_dir / "split_manifest.json"
    split_indices_path = data_dir / "split_indices.csv"
    if not split_manifest_path.is_file() or not split_indices_path.is_file():
        raise FileNotFoundError(
            "Persisted split_manifest.json and split_indices.csv are required."
        )
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    split_indices = pd.read_csv(split_indices_path)
    row_keys, duplicate_groups, validation_hash = validate_split_evidence(
        split_manifest,
        split_indices,
    )

    prediction_frame = pd.read_parquet(prediction_file)
    prediction_frame = _normalise_prediction_probabilities(prediction_frame)
    required_prediction_fields = {"model_name", "validation_position", "y_true"}
    missing = required_prediction_fields - set(prediction_frame.columns)
    if missing:
        raise CalibrationInputError(
            f"Validation predictions are missing fields: {sorted(missing)}"
        )
    first_model = str(prediction_frame["model_name"].iloc[0])
    first_rows = prediction_frame.loc[
        prediction_frame["model_name"].astype(str) == first_model
    ].sort_values("validation_position")
    labels = first_rows["y_true"].to_numpy()
    validate_label_distribution(
        labels,
        split_manifest["splits"]["validation"]["target_distribution"],
    )

    cv_table = pd.read_csv(cv_file)
    required_cv_columns = {
        "model",
        "status",
        "cv_neg_log_loss_mean",
        "cv_roc_auc_mean",
    }
    missing = required_cv_columns - set(cv_table.columns)
    if missing:
        raise CalibrationInputError(
            f"Model comparison file is missing columns: {sorted(missing)}"
        )
    trained = cv_table.loc[cv_table["status"] == "trained"].copy()
    if trained.empty:
        raise CalibrationInputError("No fitted candidate models are available for calibration.")

    model_metadata: dict[str, dict[str, Any]] = {}
    for model_name in MODELS:
        rows = trained.loc[trained["model"] == model_name]
        if rows.empty:
            continue
        if len(rows) != 1:
            raise CalibrationInputError(f"Model comparison has duplicate rows for {model_name}.")
        model_path = model_dir / f"{model_name}.joblib"
        manifest_path = model_dir / f"{model_name}.manifest.json"
        if not model_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Model artifact or manifest is missing for {model_name}.")
        model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hash = sha256_file(model_path)
        if model_manifest.get("model_name") != model_name:
            raise CalibrationInputError(f"Model manifest identity mismatch for {model_name}.")
        if model_manifest.get("artifact_sha256") != actual_hash:
            raise CalibrationInputError(f"Model checksum mismatch for {model_name}.")
        if model_manifest.get("validation_split_sha256") != validation_hash:
            raise CalibrationInputError(f"Model validation split hash mismatch for {model_name}.")
        if model_manifest.get("test_split_accessed") is not False:
            raise CalibrationInputError(
                f"Training manifest does not confirm that test data was untouched for {model_name}."
            )
        if not model_manifest.get("mlflow_run_id"):
            raise CalibrationInputError(f"Model training identifier is missing for {model_name}.")
        model_metadata[model_name] = {
            "artifact_path": model_path,
            "artifact_sha256": actual_hash,
            "model_version": model_manifest.get("model_version", ""),
            "training_model_identifier": model_manifest["mlflow_run_id"],
            "source_git_commit": model_manifest.get("source_git_commit", ""),
        }

    if not model_metadata:
        raise CalibrationInputError("No trained models have verified manifests.")

    criteria_path = root / "config/validation_criteria.yaml"
    if not criteria_path.is_file():
        raise FileNotFoundError(f"Validation criteria file not found: {criteria_path}")
    with criteria_path.open("r", encoding="utf-8") as handle:
        criteria = yaml.safe_load(handle) or {}

    thresholds = params.get("threshold_selection", {})
    return run_calibration_workflow(
        prediction_frame,
        row_keys=row_keys,
        labels=labels,
        duplicate_group_ids=duplicate_groups,
        validation_split_hash=validation_hash,
        split_manifest_sha256=sha256_file(split_manifest_path),
        validation_predictions_sha256=sha256_file(prediction_file),
        source_dataframe_sha256=str(split_manifest["source_dataframe_sha256"]),
        model_metadata=model_metadata,
        cv_metrics=cv_table,
        criteria=criteria,
        output_dir=reports_dir,
        calibrated_artifact_dir=calibrated_dir,
        false_negative_cost=float(thresholds.get("false_negative_cost", 5.0)),
        false_positive_cost=float(thresholds.get("false_positive_cost", 1.0)),
        n_splits=n_splits,
        random_state=int(params.get("reproducibility", {}).get("random_seed", 42)),
    )
