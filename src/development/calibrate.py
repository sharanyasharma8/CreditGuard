"""Validation-only probability calibration, threshold selection and champion gating."""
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
from sklearn.model_selection import StratifiedKFold

LOGGER = logging.getLogger(__name__)
MODELS = ("logistic_regression", "random_forest", "xgboost")
SIMPLICITY = {name: i for i, name in enumerate(MODELS, start=1)}
THRESHOLDS = tuple(np.round(np.arange(0.1, 1.0, 0.1), 1))
COLUMNS = ("model_name", "row_index", "y_true", "raw_probability")


class CalibrationInputError(ValueError):
    """Malformed or inconsistent validation input."""


class CalibrationTradeoffError(RuntimeError):
    """Calibration metrics do not support one unique common choice."""


class UnregisteredCriteriaError(RuntimeError):
    """Champion selection is forbidden until criteria are registered."""


def _xy(y_true: Sequence[int], probability: Sequence[float], clip: float = 1e-6):
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise CalibrationInputError("Targets and probabilities must be non-empty, aligned vectors.")
    if pd.isna(y).any() or not set(np.unique(y).tolist()).issubset({0, 1}):
        raise CalibrationInputError(
            "Targets must contain binary values 0 and 1 without missing data."
        )
    if len(np.unique(y)) != 2:
        raise CalibrationInputError("Both target classes must be present.")
    if not 0 < clip < 0.5 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise CalibrationInputError("Probabilities must be finite values within [0, 1].")
    return y.astype(int), np.clip(p, clip, 1 - clip)


class IdentityCalibrator:
    """Clipped identity mapping for the uncalibrated benchmark."""
    def __init__(self, clip: float = 1e-6):
        self.clip = clip

    def fit(self, probabilities, y_true):
        _xy(y_true, probabilities, self.clip)
        return self

    def predict(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise CalibrationInputError("Invalid probabilities supplied to calibrator.")
        return np.clip(p, self.clip, 1 - self.clip)


class PlattCalibrator(IdentityCalibrator):
    """Sigmoid mapping fitted to logits of clipped raw probabilities."""
    def fit(self, probabilities, y_true):
        y, p = _xy(y_true, probabilities, self.clip)
        x = logit(p)
        prevalence = np.clip(y.mean(), self.clip, 1 - self.clip)
        initial = np.array([logit(prevalence), 1.0])

        def objective(beta):
            z = beta[0] + beta[1] * x
            residual = expit(z) - y
            return (
                float(np.mean(np.logaddexp(0, z) - y * z)),
                np.array([residual.mean(), np.mean(residual * x)]),
            )

        fitted = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          bounds=((-30, 30), (-30, 30)), options={"maxiter": 2000})
        if not fitted.success:
            raise RuntimeError(f"Platt calibration failed: {fitted.message}")
        self.intercept_, self.slope_ = map(float, fitted.x)
        return self

    def predict(self, probabilities):
        if not hasattr(self, "slope_"):
            raise RuntimeError("Fit PlattCalibrator before prediction.")
        p = self.predict_raw(probabilities)
        return np.clip(expit(self.intercept_ + self.slope_ * logit(p)), self.clip, 1-self.clip)

    def predict_raw(self, probabilities):
        return IdentityCalibrator.predict(self, probabilities)


class IsotonicCalibrator(IdentityCalibrator):
    """Isotonic mapping fitted to clipped raw probabilities; extrapolation is clipped."""
    def fit(self, probabilities, y_true):
        y, p = _xy(y_true, probabilities, self.clip)
        self.model_ = IsotonicRegression(y_min=0, y_max=1, increasing=True,
                                         out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, probabilities):
        if not hasattr(self, "model_"):
            raise RuntimeError("Fit IsotonicCalibrator before prediction.")
        p = self.predict_raw(probabilities)
        return np.clip(self.model_.predict(p), self.clip, 1-self.clip)

    def predict_raw(self, probabilities):
        return IdentityCalibrator.predict(self, probabilities)

    @property
    def distinct_output_levels(self):
        return int(np.unique(self.model_.y_thresholds_).size)


def fit_calibrator(method: str, probability, y_true, clip: float = 1e-6):
    classes = {"none": IdentityCalibrator, "platt": PlattCalibrator,
               "isotonic": IsotonicCalibrator}
    if method not in classes:
        raise ValueError(f"Unsupported calibration method: {method}")
    return classes[method](clip).fit(probability, y_true)


def reliability_bins(y_true, probability, n_bins: int = 10, clip: float = 1e-6):
    y, p = _xy(y_true, probability, clip)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two.")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    ids = (
        np.zeros(len(p), dtype=int)
        if len(edges) == 1
        else np.digitize(p, edges[1:-1], right=True)
    )
    rows = []
    for index in np.unique(ids):
        mask = ids == index
        rows.append({
            "bin": int(index) + 1, "count": int(mask.sum()),
            "mean_predicted_probability": float(p[mask].mean()),
            "observed_default_rate": float(y[mask].mean()),
        })
    return pd.DataFrame(rows)


def _calibration_line(y, p, clip):
    x = logit(np.clip(p, clip, 1 - clip))
    if np.unique(x).size < 2:
        return float("nan"), float("nan")

    def objective(beta):
        z = beta[0] + beta[1] * x
        residual = expit(z) - y
        return (float(np.mean(np.logaddexp(0, z) - y*z)),
                np.array([residual.mean(), np.mean(residual*x)]))
    fit = minimize(objective, [float(logit(np.clip(y.mean(), clip, 1-clip))), 1.0],
                   jac=True, method="L-BFGS-B", bounds=((-30, 30), (-30, 30)),
                   options={"maxiter": 2000})
    if not fit.success:
        return float("nan"), float("nan")
    return float(fit.x[0]), float(fit.x[1])


def calibration_metrics(y_true, probability, n_bins: int = 10, clip: float = 1e-6):
    y, p = _xy(y_true, probability, clip)
    bins = reliability_bins(y, p, n_bins, clip)
    ece = np.average(np.abs(bins.observed_default_rate-bins.mean_predicted_probability),
                     weights=bins["count"])
    intercept, slope = _calibration_line(y, p, clip)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "calibration_intercept": intercept, "calibration_slope": slope,
        "expected_calibration_error": float(ece), "calibration_bin_count": len(bins),
    }


def cross_fit_calibration(y_true, raw_probability, n_splits: int = 5,
                          random_state: int = 42, n_bins: int = 10):
    """Return one held-out prediction per validation row and full-validation calibrators."""
    y, p = _xy(y_true, raw_probability)
    if n_splits < 2 or np.bincount(y, minlength=2).min() < n_splits:
        raise CalibrationInputError("Each binary class needs at least n_splits rows.")
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    outputs = {m: np.full(len(y), np.nan) for m in ("platt", "isotonic")}
    fold_ids = np.full(len(y), -1)
    counts = np.zeros(len(y), dtype=int)
    for fold, (fit_idx, hold_idx) in enumerate(splitter.split(p, y), start=1):
        if np.intersect1d(fit_idx, hold_idx).size:
            raise RuntimeError("Cross-fit leakage: fitting and held-out rows overlap.")
        counts[hold_idx] += 1
        fold_ids[hold_idx] = fold
        for method in outputs:
            calibrator = fit_calibrator(method, p[fit_idx], y[fit_idx])
            outputs[method][hold_idx] = calibrator.predict(p[hold_idx])
    if not np.all(counts == 1) or any(np.isnan(v).any() for v in outputs.values()):
        raise RuntimeError("Each validation row must receive exactly one held-out prediction.")
    predictions = pd.DataFrame({
        "y_true": y, "raw_probability": p, "platt_probability": outputs["platt"],
        "isotonic_probability": outputs["isotonic"], "fold": fold_ids,
    })
    columns = {"none": "raw_probability", "platt": "platt_probability",
               "isotonic": "isotonic_probability"}
    metrics = pd.DataFrame([
        {"method": method, **calibration_metrics(y, predictions[column], n_bins)}
        for method, column in columns.items()
    ])
    final = {m: fit_calibrator(m, p, y) for m in columns}
    diagnostics = {"isotonic_distinct_output_levels": final["isotonic"].distinct_output_levels}
    return predictions, metrics, final, diagnostics


def choose_calibration_method(metrics: pd.DataFrame, tolerance: float = 1e-12):
    """Require a unique, common winner on log loss and Brier; otherwise require review."""
    winners = []
    for metric in ("log_loss", "brier_score"):
        subset = metrics.dropna(subset=[metric])
        if subset.empty:
            raise CalibrationTradeoffError(f"No usable {metric} results.")
        values = subset[metric].to_numpy(float)
        minimum = values.min()
        best = subset.loc[np.isclose(values, minimum, rtol=0, atol=tolerance), "method"].tolist()
        if len(best) != 1:
            raise CalibrationTradeoffError(f"{metric} tie requires an explicit owner decision.")
        winners.append(best[0])
    if winners[0] != winners[1]:
        raise CalibrationTradeoffError(
            f"Log loss favours {winners[0]}, Brier score favours {winners[1]}; review required."
        )
    return winners[0]


def threshold_cost_table(y_true, probability, thresholds=THRESHOLDS,
                         false_negative_cost: float = 5.0,
                         false_positive_cost: float = 1.0):
    y, p = _xy(y_true, probability)
    t = np.asarray(thresholds, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or ((t < 0) | (t > 1)).any():
        raise ValueError("Thresholds must be finite values within [0, 1].")
    if len(np.unique(t)) != len(t) or false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("Thresholds must be unique and costs non-negative.")
    rows = []
    for threshold in t:
        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        cost = false_negative_cost * fn + false_positive_cost * fp
        rows.append({
            "threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "specificity": tn/(tn+fp) if tn+fp else 0.0,
            "f1": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
            "total_expected_cost": cost, "average_expected_cost": cost/len(y),
        })
    return pd.DataFrame(rows).sort_values("threshold", ignore_index=True)


def select_cost_minimizing_threshold(table: pd.DataFrame):
    if table.empty or not {"threshold", "average_expected_cost"}.issubset(table.columns):
        raise ValueError("A non-empty threshold cost table is required.")
    values = table.average_expected_cost.to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Threshold costs must be finite.")
    tied = table.loc[np.isclose(values, values.min(), rtol=0, atol=1e-12)].copy()
    tied["distance"] = (tied.threshold.astype(float) - 0.5).abs()
    return float(
        tied.sort_values(
            ["distance", "threshold"], ascending=[True, False]
        ).iloc[0].threshold
    )


def validate_validation_predictions(frame: pd.DataFrame, split_name: str):
    if split_name.strip().lower() != "validation":
        raise CalibrationInputError(
            "Calibration and selection require validation predictions only."
        )
    missing = set(COLUMNS) - set(frame.columns)
    if missing or frame[list(COLUMNS)].isna().any().any():
        raise CalibrationInputError(
            f"Prediction frame missing/empty required fields: {sorted(missing)}"
        )
    data = frame.loc[:, COLUMNS].copy()
    if data.duplicated(["model_name", "row_index"]).any():
        raise CalibrationInputError("Duplicate model/row prediction.")
    if set(data.model_name.astype(str)) != set(MODELS):
        raise CalibrationInputError(f"Exactly these candidate models are required: {MODELS}.")
    aligned = {}
    for name in MODELS:
        group = data.loc[data.model_name == name].copy().sort_values("row_index")
        y, p = _xy(group.y_true.to_numpy(), group.raw_probability.to_numpy())
        group["y_true"], group["raw_probability"] = y, p
        aligned[name] = group.set_index("row_index")
    reference = aligned[MODELS[0]]
    for name, group in aligned.items():
        if not group.index.equals(reference.index) or not np.array_equal(
            group.y_true, reference.y_true
        ):
            raise CalibrationInputError(f"{name} validation rows or labels do not align.")
    return pd.concat([g.reset_index() for g in aligned.values()], ignore_index=True)


def select_champion(candidates: pd.DataFrame, criteria: Mapping[str, Any]):
    """Apply only owner-registered criteria. The test set is not an input."""
    if str(criteria.get("status", "")).lower() != "registered":
        raise UnregisteredCriteriaError(
            "Champion selection blocked: criteria status must be registered."
        )
    selection = criteria["selection"]
    tolerance = float(selection["roc_auc_tolerance"])
    low = float(selection["calibration_slope"]["minimum"])
    high = float(selection["calibration_slope"]["maximum"])
    required = {"model_name", "cv_neg_log_loss", "cv_roc_auc", "validation_roc_auc",
                "calibration_method", "calibration_log_loss", "calibration_brier_score",
                "calibration_slope", "calibration_intercept"}
    if not required.issubset(candidates.columns) or candidates.model_name.duplicated().any():
        raise ValueError("Candidate table lacks required fields or has duplicate models.")
    if not set(candidates.model_name).issubset(SIMPLICITY):
        raise ValueError("Unknown candidate model.")
    result = candidates.copy()
    result["validation_roc_auc"] = pd.to_numeric(result.validation_roc_auc, errors="coerce")
    result["calibration_slope"] = pd.to_numeric(result.calibration_slope, errors="coerce")
    if result.validation_roc_auc.notna().sum() == 0:
        result["auc_difference_from_best"] = np.nan
        result["complexity_rank"] = result.model_name.map(SIMPLICITY)
        result["eligible"] = False
        result["selection_outcome"] = "No eligible champion: validation AUC unavailable"
        return None, result
    best = result.validation_roc_auc.max()
    result["auc_difference_from_best"] = best - result.validation_roc_auc
    result["complexity_rank"] = result.model_name.map(SIMPLICITY)
    result["eligible"] = (
        result.validation_roc_auc.notna()
        & (result.auc_difference_from_best <= tolerance)
        & result.calibration_slope.between(low, high, inclusive="both")
    )
    result["selection_outcome"] = np.where(result.eligible, "Eligible", "Not eligible")
    eligible = result.loc[result.eligible].sort_values(["complexity_rank", "cv_neg_log_loss"],
                                                       ascending=[True, True], na_position="last")
    if eligible.empty:
        result["selection_outcome"] = "No eligible champion"
        return None, result
    champion = str(eligible.iloc[0].model_name)
    result.loc[result.model_name == champion, "selection_outcome"] = "Selected champion"
    return champion, result


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def persist_calibrator(calibrator, *, output_dir: Path, model_name: str,
                       model_version: str, original_model_path: Path,
                       training_model_identifier: str, validation_split_hash: str,
                       metrics: Mapping[str, Any], threshold: float,
                       false_negative_cost: float = 5.0,
                       false_positive_cost: float = 1.0, random_seed: int = 42,
                       source_commit: str = ""):
    if not original_model_path.is_file() or not validation_split_hash:
        raise FileNotFoundError(
            "Real original model artefact and validation split hash are required."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{model_name}_calibrator.joblib"
    manifest_path = output_dir / f"{model_name}_manifest.json"
    joblib.dump(calibrator, model_path)
    method = ("none" if isinstance(calibrator, IdentityCalibrator) else
              "platt" if isinstance(calibrator, PlattCalibrator) else "isotonic")
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    manifest = {
        "model_name": model_name, "model_version": model_version,
        "original_model_artifact": str(original_model_path),
        "original_model_sha256": sha256_file(original_model_path),
        "calibration_method": method, "calibrator_artifact": str(model_path),
        "calibrator_sha256": sha256_file(model_path),
        "training_model_identifier": training_model_identifier,
        "validation_split_hash": validation_split_hash, "calibration_metrics": dict(metrics),
        "selected_threshold": float(threshold),
        "false_negative_cost": float(false_negative_cost),
        "false_positive_cost": float(false_positive_cost), "random_seed": int(random_seed),
        "python_version": platform.python_version(), "dependency_versions": versions,
        "source_git_commit": source_commit,
        "calibration_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return model_path, manifest_path


def run_calibration_workflow(frame: pd.DataFrame, *, output_dir: Path,
                             split_name: str, cv_metrics: pd.DataFrame | None = None,
                             criteria: Mapping[str, Any] | None = None,
                             false_negative_cost: float = 5.0,
                             false_positive_cost: float = 1.0,
                             n_splits: int = 5, random_state: int = 42):
    """Write measured CSVs/figures from actual Account 3 validation predictions."""
    import matplotlib.pyplot as plt

    data = validate_validation_predictions(frame, split_name)
    tables_dir, figures_dir = output_dir/"tables", output_dir/"figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, reliability_rows, selected_rows, threshold_rows = [], [], [], []
    champion_rows = []
    for name in MODELS:
        group = data.loc[data.model_name == name].sort_values("row_index")
        pred, metrics, _calibrators, diagnostics = cross_fit_calibration(
            group.y_true.to_numpy(), group.raw_probability.to_numpy(),
            n_splits=n_splits, random_state=random_state)
        metrics.insert(0, "model_name", name)
        metric_rows.append(metrics)
        columns = {"none":"raw_probability", "platt":"platt_probability",
                   "isotonic":"isotonic_probability"}
        for method, column in columns.items():
            bins = reliability_bins(pred.y_true, pred[column])
            bins.insert(0, "method", method)
            bins.insert(0, "model_name", name)
            reliability_rows.append(bins)
        fig, ax = plt.subplots(figsize=(7, 6))
        for method, column in columns.items():
            bins = reliability_bins(pred.y_true, pred[column])
            ax.plot(bins.mean_predicted_probability, bins.observed_default_rate,
                    marker="o", label=method)
        ax.plot([0,1],[0,1],"--",label="Perfect calibration")
        ax.set(title=f"{name} reliability (out-of-fold validation)",
               xlabel="Mean predicted probability", ylabel="Observed default rate",
               xlim=(0,1), ylim=(0,1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir/f"reliability_{name}.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7,5))
        order=np.argsort(pred.raw_probability.to_numpy())
        raw=pred.raw_probability.to_numpy()[order]
        ax.plot(raw,pred.platt_probability.to_numpy()[order],label="Platt")
        ax.plot(raw,pred.isotonic_probability.to_numpy()[order],label="Isotonic")
        ax.plot([0,1],[0,1],"--",label="Identity")
        ax.set(title=f"{name} calibration mappings",xlabel="Raw probability",
               ylabel="Calibrated probability",xlim=(0,1),ylim=(0,1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir/f"mapping_{name}.png", dpi=160)
        plt.close(fig)
        try:
            method=choose_calibration_method(metrics)
        except CalibrationTradeoffError as error:
            selected_rows.append({"model_name":name,"selected_method":"REVIEW_REQUIRED","status":str(error),
                                  **diagnostics})
            continue
        selected_rows.append({"model_name":name,"selected_method":method,
                              "status":"selected by agreeing log loss and Brier",**diagnostics})
        col=columns[method]
        costs=threshold_cost_table(pred.y_true,pred[col],false_negative_cost=false_negative_cost,
                                   false_positive_cost=false_positive_cost)
        costs.insert(0, "model_name", name)
        costs.insert(1, "calibration_method", method)
        costs["selected_threshold"]=select_cost_minimizing_threshold(costs)
        threshold_rows.append(costs)
        row=metrics.loc[metrics.method==method].iloc[0]
        champion_rows.append({"model_name":name,"calibration_method":method,
                              **{k:row[k] for k in ("log_loss","brier_score","roc_auc",
                                                    "calibration_slope","calibration_intercept")}})
    pd.concat(metric_rows,ignore_index=True).to_csv(tables_dir/"calibration_comparison.csv",index=False)
    pd.concat(reliability_rows,ignore_index=True).to_csv(tables_dir/"calibration_reliability_bins.csv",index=False)
    pd.DataFrame(selected_rows).to_csv(tables_dir/"selected_calibration_methods.csv",index=False)
    written={"calibration_comparison":tables_dir/"calibration_comparison.csv",
             "calibration_reliability_bins":tables_dir/"calibration_reliability_bins.csv",
             "selected_calibration_methods":tables_dir/"selected_calibration_methods.csv"}
    if threshold_rows:
        costs=pd.concat(threshold_rows,ignore_index=True)
        costs.to_csv(tables_dir/"threshold_cost_comparison.csv",index=False)
        fig,ax=plt.subplots(figsize=(8,5))
        for name,part in costs.groupby("model_name"):
            ax.plot(part.threshold,part.average_expected_cost,marker="o",label=name)
        ax.set(title="Threshold versus average expected misclassification cost",
               xlabel="Decision threshold",
               ylabel="Average expected cost per validation observation")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir/"threshold_expected_cost.png", dpi=160)
        plt.close(fig)
        written["threshold_cost_comparison"]=tables_dir/"threshold_cost_comparison.csv"
    if cv_metrics is not None and len(champion_rows)==3 and criteria is not None:
        cal=pd.DataFrame(champion_rows).rename(columns={
            "log_loss":"calibration_log_loss","brier_score":"calibration_brier_score",
            "roc_auc":"validation_roc_auc","calibration_method":"calibration_method"})
        candidate=cal.merge(cv_metrics,on="model_name",validate="one_to_one")
        if str(criteria.get("status","")).lower()=="registered":
            winner, scored=select_champion(candidate,criteria)
            scored.to_csv(tables_dir/"champion_selection.csv",index=False)
            written["champion_selection"]=tables_dir/"champion_selection.csv"
            LOGGER.info("Development-stage champion: %s",winner)
        else:
            LOGGER.info("Champion selection skipped: criteria are not registered.")
    return written


def persist_selected_calibration_artifacts(
    prediction_frame: pd.DataFrame,
    *,
    output_dir: Path,
    model_artifact_paths: Mapping[str, Path],
    training_model_identifiers: Mapping[str, str],
    model_versions: Mapping[str, str],
    validation_split_hash: str,
    split_name: str = "validation",
    false_negative_cost: float = 5.0,
    false_positive_cost: float = 1.0,
    n_splits: int = 5,
    random_state: int = 42,
    source_commit: str = "",
):
    """Cross-fit, select and persist all three calibrators using real validation inputs.

    All candidate artifact references, model identifiers, versions and a validation
    split hash are mandatory. The original model artefacts are only checksummed and
    referenced; they are never modified. Calibration disagreements are surfaced as
    errors instead of silently producing a manifest.
    """
    aligned = validate_validation_predictions(prediction_frame, split_name)
    if not validation_split_hash.strip():
        raise ValueError("A non-empty validation split hash is required.")
    persisted = {}
    for model_name in MODELS:
        required_maps = (model_artifact_paths, training_model_identifiers, model_versions)
        if any(model_name not in mapping for mapping in required_maps):
            raise ValueError(f"Account 3 metadata is incomplete for {model_name}.")
        group = aligned.loc[aligned.model_name == model_name].sort_values("row_index")
        predictions, metrics, calibrators, _ = cross_fit_calibration(
            group.y_true.to_numpy(), group.raw_probability.to_numpy(),
            n_splits=n_splits, random_state=random_state,
        )
        method = choose_calibration_method(metrics)
        column = {"none": "raw_probability", "platt": "platt_probability",
                  "isotonic": "isotonic_probability"}[method]
        costs = threshold_cost_table(
            predictions.y_true, predictions[column],
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
        )
        threshold = select_cost_minimizing_threshold(costs)
        metric_row = metrics.loc[metrics.method == method].iloc[0].to_dict()
        paths = persist_calibrator(
            calibrators[method], output_dir=output_dir, model_name=model_name,
            model_version=str(model_versions[model_name]),
            original_model_path=Path(model_artifact_paths[model_name]),
            training_model_identifier=str(training_model_identifiers[model_name]),
            validation_split_hash=validation_split_hash,
            metrics=metric_row, threshold=threshold,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
            random_seed=random_state, source_commit=source_commit,
        )
        persisted[model_name] = {
            "calibration_method": method,
            "selected_threshold": threshold,
            "calibration_metrics": metric_row,
            "calibrator_path": paths[0],
            "manifest_path": paths[1],
        }
    return persisted
