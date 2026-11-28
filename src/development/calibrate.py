"""Validation-only probability calibration and decision-threshold selection."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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

from development.calibration_contract import (
    CalibrationInputError,
    UnverifiedTrainingHandoffError,
    load_verified_training_handoff,
    membership_hash,
    sha256_file,
    validate_cv_metrics_artifact,
    validate_prediction_artifact,
    validate_split_evidence,
    validate_validation_label_evidence,
)
from development.calibration_security import require_calibration_authorization

LOGGER = logging.getLogger(__name__)
MODELS = ("logistic_regression", "random_forest", "xgboost")
SIMPLICITY = {name: index for index, name in enumerate(MODELS, start=1)}
THRESHOLDS = tuple(np.round(np.arange(0.10, 0.91, 0.10), 2))


def _read_verified_artifact_bytes(
    path: Path,
    expected_sha256: str,
    artifact_name: str,
) -> bytes:
    """Return the exact bytes whose digest matches the signed handoff."""
    content = path.read_bytes()
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if actual_sha256 != expected_sha256:
        raise CalibrationInputError(
            f"Signed handoff artifact changed before parsing: {artifact_name}."
        )
    return content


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

    def fit(
        self, probs: Sequence[float], labels: Sequence[int], *, authorization: Any = None
    ) -> IdentityCalibrator:
        require_calibration_authorization(authorization)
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

    def fit(
        self, probs: Sequence[float], labels: Sequence[int], *, authorization: Any = None
    ) -> PlattCalibrator:
        require_calibration_authorization(authorization)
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
            0.0,
            1.0,
        )


class IsotonicCalibrator(IdentityCalibrator):
    """Fit monotonic isotonic regression to clipped raw probabilities."""

    def fit(
        self, probs: Sequence[float], labels: Sequence[int], *, authorization: Any = None
    ) -> IsotonicCalibrator:
        require_calibration_authorization(authorization)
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
        return np.clip(self.model_.predict(raw), 0.0, 1.0)

    @property
    def distinct_output_levels(self) -> int:
        return int(np.unique(self.model_.y_thresholds_).size)


def fit_calibrator(
    method: str,
    probs: Sequence[float],
    labels: Sequence[int],
    clip: float = 1e-6,
    *,
    authorization: Any = None,
) -> IdentityCalibrator:
    require_calibration_authorization(authorization)
    classes = {
        "none": IdentityCalibrator,
        "platt": PlattCalibrator,
        "isotonic": IsotonicCalibrator,
    }
    if method not in classes:
        raise ValueError(f"Unsupported calibration method: {method}")
    return classes[method](clip).fit(probs, labels, authorization=authorization)


def reliability_bins(
    labels: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
    clip: float = 1e-6,
    *,
    authorization: Any = None,
) -> pd.DataFrame:
    require_calibration_authorization(authorization)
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
    *,
    authorization: Any = None,
) -> tuple[float, float]:
    require_calibration_authorization(authorization)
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
    *,
    authorization: Any = None,
) -> dict[str, float | int]:
    require_calibration_authorization(authorization)
    y, p = _vectors(labels, probs, clip)
    bins = reliability_bins(y, p, n_bins, clip, authorization=authorization)
    ece = np.average(
        np.abs(bins.observed_default_rate - bins.mean_predicted_probability),
        weights=bins["count"],
    )
    intercept, slope = _calibration_line(
        y, p, clip, authorization=authorization
    )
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
    *,
    authorization: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, IdentityCalibrator], dict[str, int]]:
    """Return group-held-out calibration predictions and full-validation calibrators."""
    require_calibration_authorization(authorization)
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
            model = fit_calibrator(
                method,
                probs[fit_rows],
                y[fit_rows],
                authorization=authorization,
            )
            oof[column][hold_rows] = model.predict(probs[hold_rows])

    if not np.all(counts == 1) or np.isnan(oof["platt_probability"]).any():
        raise RuntimeError("Each validation row must receive exactly one held-out prediction.")
    if np.isnan(oof["isotonic_probability"]).any():
        raise RuntimeError("Isotonic calibration did not produce every held-out prediction.")

    predictions = pd.DataFrame(
        {
            "validation_position": np.arange(len(y), dtype=np.int64),
            "row_key": keys,
            "duplicate_group_id": groups,
            "target_label": y,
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
            **calibration_metrics(y, predictions[column], n_bins, authorization=authorization),
        }
        for method, column in columns.items()
    ]
    metrics = pd.DataFrame(rows)

    final_models = {
        method: fit_calibrator(method, probs, y, authorization=authorization)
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
    *,
    authorization: Any = None,
) -> str:
    """Choose one calibrated method only when log loss and Brier share a unique winner."""
    require_calibration_authorization(authorization)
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
    *,
    authorization: Any = None,
) -> pd.DataFrame:
    require_calibration_authorization(authorization)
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


def select_cost_minimizing_threshold(
    table: pd.DataFrame, *, authorization: Any = None
) -> float:
    require_calibration_authorization(authorization)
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


def _membership_hash(row_keys: Sequence[Any]) -> str:
    """Compatibility alias for the canonical split-membership hash."""
    return membership_hash(row_keys)


def select_champion(
    candidates: pd.DataFrame,
    criteria: Mapping[str, Any],
    *,
    authorization: Any = None,
):
    """Rank a development candidate under registered criteria; this is not approval."""
    require_calibration_authorization(authorization)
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
        "cv_log_loss",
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
    simplicity_order = tuple(selection.get("simplicity_order", MODELS))
    if (
        not simplicity_order
        or len(set(simplicity_order)) != len(simplicity_order)
        or not set(simplicity_order).issubset(MODELS)
    ):
        raise ValueError("Registered simplicity_order must contain unique supported models.")
    complexity = {name: index for index, name in enumerate(simplicity_order, start=1)}
    if not set(candidates["model_name"]).issubset(complexity):
        raise ValueError("Candidate table contains a model outside registered simplicity_order.")
    result = candidates.copy()
    result["validation_roc_auc"] = pd.to_numeric(
        result["validation_roc_auc"], errors="coerce"
    )
    result["calibration_slope"] = pd.to_numeric(
        result["calibration_slope"], errors="coerce"
    )
    if result["validation_roc_auc"].notna().sum() == 0:
        result["auc_difference_from_best"] = np.nan
        result["complexity_rank"] = result["model_name"].map(complexity)
        result["eligible"] = False
        result["selection_outcome"] = "No eligible development candidate"
        return None, result

    best_auc = result["validation_roc_auc"].max()
    result["auc_difference_from_best"] = best_auc - result["validation_roc_auc"]
    result["complexity_rank"] = result["model_name"].map(complexity)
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
        ["complexity_rank", "cv_log_loss"],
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


def _portable_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _portable_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _persist_calibrator_authorized(
    calibrator: IdentityCalibrator,
    *,
    authorization: Any,
    output_dir: Path,
    model_name: str,
    model_version: str,
    original_model_path: Path,
    original_model_sha256: str,
    model_manifest_sha256: str,
    model_metadata_record: Mapping[str, Any],
    training_model_identifier: str,
    dataset_sha256: str,
    training_split_sha256: str,
    validation_split_sha256: str,
    validation_labels_sha256: str,
    split_manifest_sha256: str,
    validation_predictions_sha256: str,
    feature_names_and_order: Sequence[str],
    oof_metrics: Mapping[str, Any],
    threshold: float,
    threshold_objective: Mapping[str, Any],
    false_negative_cost: float,
    false_positive_cost: float,
    random_seed: int = 42,
    source_commit: str = "",
    training_source_revision: str = "",
    integration_provenance: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export only after protected handoff authorization."""
    require_calibration_authorization(
        authorization,
        model_name=model_name,
        model_artifact_sha256=original_model_sha256,
        model_manifest_sha256=model_manifest_sha256,
        model_metadata_record=model_metadata_record,
    )
    signed_metadata = model_metadata_record
    expected_metadata_fields = {
        "artifact_path": Path(original_model_path).resolve(),
        "artifact_sha256": original_model_sha256,
        "manifest_path": Path(signed_metadata["manifest_path"]).resolve(),
        "model_manifest_sha256": model_manifest_sha256,
        "model_version": model_version,
        "training_model_identifier": training_model_identifier,
        "feature_names_and_order": list(feature_names_and_order),
        "source_git_commit": source_commit,
        "training_source_revision": training_source_revision,
        "integration_provenance": dict(integration_provenance or {}),
    }
    metadata_mismatches = []
    for name, expected in expected_metadata_fields.items():
        actual = signed_metadata.get(name)
        if name in {"artifact_path", "manifest_path"}:
            try:
                actual = Path(actual).resolve()
            except (TypeError, ValueError, OSError):
                metadata_mismatches.append(name)
                continue
        if actual != expected:
            metadata_mismatches.append(name)
    if metadata_mismatches:
        raise CalibrationInputError(
            "Portable calibrator metadata differs from the signed candidate handoff: "
            + ", ".join(metadata_mismatches)
        )
    if not original_model_path.is_file():
        raise FileNotFoundError(f"Original model artifact not found: {original_model_path}")
    actual_model_hash = sha256_file(original_model_path)
    if actual_model_hash != original_model_sha256:
        raise CalibrationInputError(f"Model artifact checksum mismatch for {model_name}.")

    hash_values = {
        "model_manifest_sha256": model_manifest_sha256,
        "dataset_sha256": dataset_sha256,
        "training_split_sha256": training_split_sha256,
        "validation_split_sha256": validation_split_sha256,
        "validation_labels_sha256": validation_labels_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "validation_predictions_sha256": validation_predictions_sha256,
    }
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in hash_values.values()
    ):
        raise CalibrationInputError("Portable calibrator provenance requires valid SHA256 hashes.")
    if not 0.1 <= threshold <= 0.9 or not np.isclose(
        threshold, np.round(threshold, 1)
    ):
        raise CalibrationInputError(
            "Selected threshold must be one of the configured 0.1–0.9 values."
        )
    if false_negative_cost != 5.0 or false_positive_cost != 1.0:
        raise CalibrationInputError("Registered threshold costs must remain FN=5 and FP=1.")

    if isinstance(calibrator, PlattCalibrator):
        method = "platt"
        parameters = {
            "intercept": float(calibrator.intercept_),
            "slope": float(calibrator.slope_),
        }
    elif isinstance(calibrator, IsotonicCalibrator):
        method = "isotonic"
        x_thresholds = [float(value) for value in calibrator.model_.X_thresholds_]
        y_thresholds = [float(value) for value in calibrator.model_.y_thresholds_]
        valid_isotonic = (
            len(x_thresholds) >= 2
            and len(x_thresholds) == len(y_thresholds)
            and np.isfinite(x_thresholds + y_thresholds).all()
            and all(0.0 <= value <= 1.0 for value in x_thresholds + y_thresholds)
            and all(
                right > left
                for left, right in zip(x_thresholds, x_thresholds[1:])
            )
            and all(
                right >= left
                for left, right in zip(y_thresholds, y_thresholds[1:])
            )
        )
        if not valid_isotonic:
            raise CalibrationInputError(
                "Isotonic parameters do not satisfy the serving JSON contract."
            )
        parameters = {
            "x_thresholds": x_thresholds,
            "y_thresholds": y_thresholds,
        }
    else:
        raise CalibrationInputError("Only Platt or isotonic calibrators can be exported.")

    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{model_name}_calibrator.json"
    manifest_path = output_dir / f"{model_name}_calibration_manifest.json"
    # This four-field mapping is the serving contract; do not place development
    # classes or project-specific metadata in the runtime calibration file.
    artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": method,
        "clip": float(calibrator.clip),
        "parameters": parameters,
    }
    artifact_tmp = artifact_path.with_suffix(".json.tmp")
    artifact_tmp.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    artifact_tmp.replace(artifact_path)
    artifact_hash = sha256_file(artifact_path)

    manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "original_model_artifact": str(original_model_path),
        "original_model_sha256": actual_model_hash,
        "calibration_method": method,
        "calibrator_artifact": str(artifact_path),
        "calibrator_sha256": artifact_hash,
        **hash_values,
        "source_git_commit": source_commit,
        "training_source_revision": training_source_revision,
        "integration_provenance": _portable_json_value(integration_provenance or {}),
        "training_model_identifier": training_model_identifier,
        "feature_names_and_order": list(feature_names_and_order),
        "selected_threshold": float(threshold),
        "false_negative_cost": float(false_negative_cost),
        "false_positive_cost": float(false_positive_cost),
        "threshold_objective": _portable_json_value(threshold_objective),
        "serving_approved": False,
        "calibration_metrics_scope": "group_out_of_fold_validation",
        "final_calibrator_fit_scope": "complete_validation_split",
        "out_of_fold_metrics": _portable_json_value(oof_metrics),
        "final_calibrator_fit_rows": int(oof_metrics["validation_rows"]),
        "duplicate_group_count": int(oof_metrics["duplicate_groups"]),
        "fold_count": int(oof_metrics["folds"]),
        "version_info": {
            "python_version": platform.python_version(),
            "dependencies": versions,
            "random_seed": int(random_seed),
            "training_source_commit": source_commit,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest_tmp.replace(manifest_path)
    return artifact_path, manifest_path


def persist_calibrator(*args: Any, **kwargs: Any) -> tuple[Path, Path]:
    """Reject direct persistence outside the protected artifact runner."""
    raise UnverifiedTrainingHandoffError(
        "Direct calibrator persistence is disabled; use the protected artifact runner."
    )


def _write_reliability_plot(
    frame: pd.DataFrame,
    model_name: str,
    output_path: Path,
    *,
    authorization: Any = None,
) -> None:
    import matplotlib.pyplot as plt

    columns = {
        "Raw": "raw_probability",
        "Platt": "platt_probability",
        "Isotonic": "isotonic_probability",
    }
    fig, ax = plt.subplots(figsize=(7, 6))
    for label, column in columns.items():
        bins = reliability_bins(
            frame["target_label"], frame[column], authorization=authorization
        )
        ax.plot(
            bins["mean_predicted_probability"],
            bins["observed_default_rate"],
            marker="o",
            label=label,
        )
    ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    ax.set(
        title=f"{model_name} validation reliability",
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
    *,
    authorization: Any = None,
) -> None:
    require_calibration_authorization(authorization)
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


def run_calibration_workflow(*args: Any, **kwargs: Any) -> dict[str, Path]:
    """Reject caller-supplied DataFrames as an unauthorized calibration route."""
    raise UnverifiedTrainingHandoffError(
        "Direct raw-data calibration is disabled; use the protected artifact runner."
    )


def _run_calibration_workflow_authorized(
    *,
    authorization: Any,
    n_splits: int = 5,
) -> dict[str, Path]:
    """Calculate only from the immutable bundle carried by verifier-issued authorization."""
    import yaml

    authorization_record = require_calibration_authorization(authorization)
    verified = authorization_record["verified_handoff"]
    root = Path(authorization_record["project_root"])
    artifacts = verified["artifacts"]
    expected_hashes = verified["hashes"]
    artifact_hashes = verified["artifact_hashes"]
    model_metadata = verified["model_metadata"]

    # Verify each producer file as one byte snapshot and parse that same snapshot
    # below. A hash-then-reopen sequence would permit a concurrent path swap.
    artifact_payloads = {
        artifact_name: _read_verified_artifact_bytes(
            artifact_path,
            artifact_hashes[artifact_name],
            artifact_name,
        )
        for artifact_name, artifact_path in artifacts.items()
    }
    for model_name, metadata in model_metadata.items():
        if sha256_file(Path(metadata["artifact_path"])) != metadata["artifact_sha256"]:
            raise CalibrationInputError(
                f"Signed candidate model changed after authorization: {model_name}."
            )
        if sha256_file(Path(metadata["manifest_path"])) != metadata["model_manifest_sha256"]:
            raise CalibrationInputError(
                f"Signed candidate manifest changed after authorization: {model_name}."
            )

    with (root / "params.yaml").open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle) or {}
    split_manifest = json.loads(artifact_payloads["split_manifest"].decode("utf-8"))
    split_indices = pd.read_csv(io.BytesIO(artifact_payloads["split_indices"]))
    row_keys, duplicate_group_ids = validate_split_evidence(
        split_manifest,
        split_indices,
        expected_hashes,
    )
    validation_labels = pd.read_csv(io.BytesIO(artifact_payloads["validation_labels"]))
    validate_validation_label_evidence(validation_labels, row_keys)
    if len(duplicate_group_ids) != len(validation_labels):
        raise CalibrationInputError(
            "Duplicate-group evidence does not align with canonical labels."
        )

    predictions = pd.read_parquet(io.BytesIO(artifact_payloads["predictions"]))
    cv_metrics = validate_cv_metrics_artifact(
        pd.read_csv(io.BytesIO(artifact_payloads["cv_metrics"])),
        tuple(model_metadata),
    )
    criteria_path = root / "config/validation_criteria.yaml"
    if not criteria_path.is_file():
        raise FileNotFoundError(f"Validation criteria file not found: {criteria_path}")
    with criteria_path.open("r", encoding="utf-8") as handle:
        criteria = yaml.safe_load(handle) or {}

    threshold_config = params.get("threshold_selection", {})
    false_negative_cost = float(threshold_config.get("false_negative_cost", -1))
    false_positive_cost = float(threshold_config.get("false_positive_cost", -1))
    if false_negative_cost != 5.0 or false_positive_cost != 1.0:
        raise CalibrationInputError("params.yaml must retain FN=5 and FP=1.")

    data = validate_prediction_artifact(
        predictions,
        validation_labels,
        row_keys,
        duplicate_group_ids,
        expected_hashes,
        model_metadata,
    )
    output_dir = root / "reports"
    calibrated_artifact_dir = root / "models/calibrated"
    random_state = int(params.get("reproducibility", {}).get("random_seed", 42))
    candidate_names = list(model_metadata)
    if not candidate_names:
        raise CalibrationInputError("No supervisor-verified candidate manifests were supplied.")
    if set(candidate_names) - set(MODELS):
        raise CalibrationInputError("A candidate model is not in the registered model list.")
    import matplotlib.pyplot as plt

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
            part["target_label"].to_numpy(),
            part["raw_probability"].to_numpy(),
            part["duplicate_group_id"].to_numpy(),
            row_keys=part["row_key"].tolist(),
            n_splits=n_splits,
            random_state=random_state,
            authorization=authorization,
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
            bins = reliability_bins(
                oof["target_label"], oof[column], authorization=authorization
            )
            bins.insert(0, "method", method)
            bins.insert(0, "model_name", model_name)
            reliability_tables.append(bins)

        _write_reliability_plot(
            oof,
            model_name,
            figures_dir / f"reliability_{model_name}.png",
            authorization=authorization,
        )
        _write_mapping_plot(
            oof,
            model_name,
            figures_dir / f"mapping_{model_name}.png",
            authorization=authorization,
        )

        selected_method = None
        selection_status = "selected"
        try:
            selected_method = choose_calibration_method(
                metrics, authorization=authorization
            )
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
                oof["target_label"].to_numpy(),
                oof[column].to_numpy(),
                false_negative_cost=false_negative_cost,
                false_positive_cost=false_positive_cost,
                authorization=authorization,
            )
            threshold = select_cost_minimizing_threshold(
                costs, authorization=authorization
            )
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
        cv_row = cv_metrics.loc[cv_metrics["model_name"] == model_name]
        if len(cv_row) != 1:
            raise CalibrationInputError(
                f"Cross-validation summary is missing one unique row for {model_name}."
            )
        candidate_rows.append(
            {
                "model_name": model_name,
                "cv_log_loss": float(cv_row.iloc[0]["cv_log_loss_mean"]),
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
        selected_costs = threshold_cost_table(
            oof["target_label"].to_numpy(),
            oof[f"{selected_method}_probability"].to_numpy(),
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
            authorization=authorization,
        )
        selected_cost_row = selected_costs.loc[
            np.isclose(selected_costs["threshold"], selected_threshold)
        ].iloc[0]
        default_cost_row = selected_costs.loc[
            np.isclose(selected_costs["threshold"], 0.50)
        ].iloc[0]
        threshold_objective = {
            "name": "weighted_false_negative_false_positive_cost",
            "selection_rule": (
                "Minimum average cost on 0.1–0.9; ties prefer the threshold nearest "
                "0.50, then the higher threshold."
            ),
            "selected_total_cost": float(selected_cost_row["total_expected_cost"]),
            "selected_average_cost": float(selected_cost_row["average_expected_cost"]),
            "default_0_50_total_cost": float(default_cost_row["total_expected_cost"]),
            "default_0_50_average_cost": float(default_cost_row["average_expected_cost"]),
            "selected_confusion_matrix": {
                "tn": int(selected_cost_row["tn"]),
                "fp": int(selected_cost_row["fp"]),
                "fn": int(selected_cost_row["fn"]),
                "tp": int(selected_cost_row["tp"]),
            },
        }
        artifact_path, manifest_path = _persist_calibrator_authorized(
            final_models[selected_method],
            authorization=authorization,
            output_dir=calibrated_artifact_dir,
            model_name=model_name,
            model_version=str(meta["model_version"]),
            original_model_path=Path(meta["artifact_path"]),
            original_model_sha256=str(meta["artifact_sha256"]),
            model_manifest_sha256=str(meta["model_manifest_sha256"]),
            model_metadata_record=meta,
            training_model_identifier=str(meta["training_model_identifier"]),
            dataset_sha256=str(expected_hashes["dataset_sha256"]),
            training_split_sha256=str(expected_hashes["training_split_sha256"]),
            validation_split_sha256=str(expected_hashes["validation_split_sha256"]),
            validation_labels_sha256=str(expected_hashes["validation_labels_sha256"]),
            split_manifest_sha256=str(expected_hashes["split_manifest_sha256"]),
            validation_predictions_sha256=str(expected_hashes["validation_predictions_sha256"]),
            feature_names_and_order=meta["feature_names_and_order"],
            oof_metrics={
                **method_metrics.to_dict(),
                "validation_rows": diagnostics["validation_rows"],
                "duplicate_groups": diagnostics["duplicate_groups"],
                "folds": diagnostics["folds"],
            },
            threshold=selected_threshold,
            threshold_objective=threshold_objective,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
            random_seed=random_state,
            source_commit=str(meta.get("source_git_commit", "")),
            training_source_revision=str(meta.get("training_source_revision", "")),
            integration_provenance=meta.get("integration_provenance", {}),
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
        preferred, ranking = select_champion(
            candidate, criteria, authorization=authorization
        )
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_calibration_from_artifacts(*, n_splits: int = 5) -> dict[str, Path]:
    """Authorize the fixed signed handoff, then let the worker read only that bundle."""
    verified = load_verified_training_handoff()
    return _run_calibration_workflow_authorized(
        authorization=verified["authorization"],
        n_splits=n_splits,
    )
