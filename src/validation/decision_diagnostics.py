"""Development candidate disposition and validation-only fairness diagnostics.

This module consumes already-fitted candidate probabilities and row-key-aligned
validation sidecars. It never fits/retrains candidate models, calibrates scores,
selects an operating threshold, or reads final-test outcomes.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

CANDIDATES = ("logistic_regression", "random_forest", "xgboost")
DEFAULT_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.10, 0.901, 0.05))
FAIRNESS_METRICS = ("selection_rate", "true_positive_rate", "false_positive_rate", "precision")
EXPECTED_SIMPLICITY_ORDER = CANDIDATES


class DecisionDiagnosticsError(ValueError):
    """Raised when candidate or validation-only fairness inputs violate contract."""


def _as_binary_labels(values: Sequence[Any]) -> np.ndarray:
    labels = np.asarray(values)
    if labels.ndim != 1 or labels.size == 0:
        raise DecisionDiagnosticsError(
            "Validation labels must be a non-empty one-dimensional array."
        )
    if not np.isin(labels, [0, 1]).all() or set(np.unique(labels).tolist()) != {0, 1}:
        raise DecisionDiagnosticsError(
            "Validation labels must contain both binary classes 0 and 1."
        )
    return labels.astype(np.int8, copy=False)


def _as_probabilities(values: Sequence[Any], *, expected_size: int) -> np.ndarray:
    probabilities = np.asarray(values, dtype=float)
    if probabilities.ndim != 1 or probabilities.size != expected_size:
        raise DecisionDiagnosticsError("Each probability vector must align to validation labels.")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise DecisionDiagnosticsError("Probabilities must be finite and between zero and one.")
    return probabilities


def raw_calibration_diagnostics(
    labels: Sequence[Any], probabilities: Sequence[Any]
) -> dict[str, float]:
    """Estimate raw calibration intercept/slope from validation outcomes only.

    The binomial GLM is diagnostic only: it does not transform or replace the
    supplied candidate probabilities and is never used to fit a serving calibrator.
    """
    y = _as_binary_labels(labels)
    p = _as_probabilities(probabilities, expected_size=len(y))
    clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
    log_odds = np.log(clipped / (1.0 - clipped))
    design = sm.add_constant(log_odds, has_constant="add")
    fit = sm.GLM(y, design, family=sm.families.Binomial()).fit(maxiter=200, disp=0)
    return {
        "calibration_intercept": float(fit.params[0]),
        "calibration_slope": float(fit.params[1]),
        "calibration_intercept_standard_error": float(fit.bse[0]),
        "calibration_slope_standard_error": float(fit.bse[1]),
        "calibration_converged": bool(fit.converged),
    }


def compare_candidates(
    criteria: Mapping[str, Any],
    cv_metrics: Mapping[str, Mapping[str, Any]],
    validation_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Apply the registered validation-AUC tolerance, calibration band and order.

    CV negative log loss is reported/ranked as the primary training-only tuning
    metric. The registered champion_rule itself explicitly selects from candidates
    within the validation ROC-AUC tolerance using calibration and simplicity order.
    """
    if not isinstance(criteria, Mapping) or not isinstance(criteria.get("selection"), Mapping):
        raise DecisionDiagnosticsError("Registered validation criteria lack a selection mapping.")
    rule = criteria["selection"]
    if rule.get("primary_cv_metric") != "neg_log_loss" or rule.get("secondary_metric") != "roc_auc":
        raise DecisionDiagnosticsError(
            "Registered CV metric definitions are not the expected rule."
        )
    tolerance = float(rule.get("roc_auc_tolerance"))
    order = tuple(rule.get("simplicity_order", ()))
    slope_rule = rule.get("calibration_slope", {})
    minimum_slope = float(slope_rule.get("minimum"))
    maximum_slope = float(slope_rule.get("maximum"))
    if slope_rule.get("data_split") != "validation":
        raise DecisionDiagnosticsError(
            "Registered calibration-slope diagnostic must use validation data."
        )
    if not np.isfinite(tolerance) or tolerance < 0:
        raise DecisionDiagnosticsError(
            "Registered ROC-AUC tolerance must be finite and non-negative."
        )
    if (
        not np.isfinite(minimum_slope)
        or not np.isfinite(maximum_slope)
        or minimum_slope > maximum_slope
    ):
        raise DecisionDiagnosticsError("Registered calibration-slope bounds are invalid.")
    if set(order) != set(CANDIDATES) or len(order) != len(CANDIDATES):
        raise DecisionDiagnosticsError(
            "Simplicity order must contain the three registered candidates exactly once."
        )
    if set(cv_metrics) != set(CANDIDATES) or set(validation_metrics) != set(CANDIDATES):
        raise DecisionDiagnosticsError(
            "CV and validation metrics must cover all three candidates exactly."
        )

    raw: dict[str, dict[str, Any]] = {}
    for candidate in CANDIDATES:
        cv = cv_metrics[candidate]
        validation = validation_metrics[candidate]
        convergence_value = validation.get("calibration_converged")
        if not isinstance(convergence_value, (bool, np.bool_)):
            raise DecisionDiagnosticsError(
                f"Calibration convergence status is missing or invalid for {candidate}."
            )
        calibration_converged = bool(convergence_value)
        cv_loss = float(cv["cv_log_loss_mean"])
        cv_auc = float(cv["cv_roc_auc_mean"])
        validation_auc = float(validation["validation_roc_auc"])
        slope = float(validation["calibration_slope"])
        intercept = float(validation["calibration_intercept"])
        if not all(
            np.isfinite(value)
            for value in (cv_loss, cv_auc, validation_auc, slope, intercept)
        ):
            raise DecisionDiagnosticsError(f"Non-finite candidate metrics for {candidate}.")
        raw[candidate] = {
            "candidate": candidate,
            "cv_folds": int(cv.get("cv_folds", 0)),
            "cv_negative_log_loss_mean": -cv_loss,
            "cv_log_loss_mean": cv_loss,
            "cv_log_loss_std": float(cv.get("cv_log_loss_std", float("nan"))),
            "cv_roc_auc_mean": cv_auc,
            "cv_roc_auc_std": float(cv.get("cv_roc_auc_std", float("nan"))),
            "validation_roc_auc": validation_auc,
            "validation_log_loss": float(validation.get("validation_log_loss", float("nan"))),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "calibration_intercept_standard_error": float(
                validation.get("calibration_intercept_standard_error", float("nan"))
            ),
            "calibration_slope_standard_error": float(
                validation.get("calibration_slope_standard_error", float("nan"))
            ),
            "calibration_converged": calibration_converged,
        }

    cv_ranked = sorted(
        CANDIDATES,
        key=lambda name: (raw[name]["cv_negative_log_loss_mean"], raw[name]["cv_roc_auc_mean"]),
        reverse=True,
    )
    cv_rank = {name: rank for rank, name in enumerate(cv_ranked, start=1)}
    best_validation_auc = max(item["validation_roc_auc"] for item in raw.values())
    auc_floor = best_validation_auc - tolerance
    for candidate, item in raw.items():
        within_tolerance = item["validation_roc_auc"] >= auc_floor - 1e-12
        slope_in_band = minimum_slope <= item["calibration_slope"] <= maximum_slope
        convergence_pass = item["calibration_converged"] is True
        slope_pass = bool(convergence_pass and slope_in_band)
        item["cv_negative_log_loss_rank"] = cv_rank[candidate]
        item["within_validation_roc_auc_tolerance"] = bool(within_tolerance)
        item["calibration_convergence_pass"] = bool(convergence_pass)
        item["calibration_slope_in_band"] = bool(slope_in_band)
        item["calibration_slope_pass"] = slope_pass
        item["registered_rule_eligible"] = bool(within_tolerance and slope_pass)
        item["simplicity_rank"] = order.index(candidate) + 1

    eligible_by_simplicity = [name for name in order if raw[name]["registered_rule_eligible"]]
    selected = eligible_by_simplicity[0] if eligible_by_simplicity else None
    disposition = (
        "development_candidate_selected" if selected else "no_candidate_satisfies_registered_rule"
    )
    candidates = sorted(raw.values(), key=lambda item: item["candidate"])
    return {
        "status": "completed",
        "registered_rule": {
            "primary_cv_metric": "neg_log_loss",
            "secondary_metric": "roc_auc",
            "validation_roc_auc_tolerance": tolerance,
            "best_validation_roc_auc": best_validation_auc,
            "minimum_eligible_validation_roc_auc": auc_floor,
            "simplicity_order": list(order),
            "calibration_slope_minimum": minimum_slope,
            "calibration_slope_maximum": maximum_slope,
        },
        "cv_negative_log_loss_ranking": cv_ranked,
        "auc_tolerance_candidates": [
            name for name in CANDIDATES if raw[name]["within_validation_roc_auc_tolerance"]
        ],
        "eligible_candidates_after_calibration": eligible_by_simplicity,
        "selected_development_candidate": selected,
        "development_disposition": disposition,
        "production_champion_declared": False,
        "threshold_selected_or_recommended": False,
        "selection_interpretation": (
            "CV negative log loss is the primary training-only tuning/ranking metric. "
            "The registered candidate disposition is applied as written: validation ROC-AUC "
            "tolerance, then a valid converged raw calibration-slope diagnostic within the "
            "registered band, then simplicity order. A non-converged or missing diagnostic "
            "cannot pass the slope gate."
        ),
        "candidates": candidates,
    }


def build_sensitive_groupings(
    sensitive: pd.DataFrame, age: Sequence[Any]
) -> dict[str, pd.Series]:
    """Create registered SEX, MARRIAGE and AGE-band validation group labels."""
    if (
        not isinstance(sensitive, pd.DataFrame)
        or not {"SEX", "MARRIAGE"}.issubset(sensitive.columns)
    ):
        raise DecisionDiagnosticsError("Sensitive sidecar must include SEX and MARRIAGE columns.")
    age_values = np.asarray(age, dtype=float)
    if (
        age_values.ndim != 1
        or len(age_values) != len(sensitive)
        or not np.isfinite(age_values).all()
    ):
        raise DecisionDiagnosticsError(
            "AGE values must be finite and aligned to sensitive sidecar rows."
        )
    if sensitive[["SEX", "MARRIAGE"]].isna().any().any():
        raise DecisionDiagnosticsError("Sensitive grouping fields must not contain missing values.")
    age_band = pd.cut(
        age_values,
        bins=[-np.inf, 29, 39, 49, np.inf],
        labels=["under_30", "30_39", "40_49", "50_plus"],
        right=True,
        ordered=True,
    ).astype(str)
    return {
        "SEX": sensitive["SEX"].astype(str).reset_index(drop=True),
        "MARRIAGE": sensitive["MARRIAGE"].astype(str).reset_index(drop=True),
        "AGE_BAND": pd.Series(age_band, name="AGE_BAND").reset_index(drop=True),
    }


def _category_sort_key(value: str) -> tuple[int, Any]:
    """Keep numeric code categories and ordered age bands human-readable."""
    if value.isdigit():
        return 0, int(value)
    age_order = {"under_30": 0, "30_39": 1, "40_49": 2, "50_plus": 3}
    if value in age_order:
        return 1, age_order[value]
    return 2, value


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan, dtype=float)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def _interval(values: np.ndarray) -> tuple[float, float, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan"), 0
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper), int(finite.size)


def threshold_fairness_sweep(
    labels: Sequence[Any],
    probabilities: Mapping[str, Sequence[Any]],
    groupings: Mapping[str, Sequence[Any]],
    duplicate_group_ids: Sequence[Any],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    bootstrap_resamples: int = 1000,
    random_seed: int = 42,
    small_group_n: int = 100,
    small_class_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute threshold-dependent group metrics and cluster-bootstrap intervals.

    A bootstrap draw samples duplicate_group_id clusters with replacement and
    carries every validation row in each sampled cluster. Metrics are defined as
    selection rate, TPR, FPR and precision. Undefined denominators remain NaN.
    """
    y = _as_binary_labels(labels)
    n = len(y)
    if not probabilities or any(not str(name).strip() for name in probabilities):
        raise DecisionDiagnosticsError("At least one named model probability vector is required.")
    if not groupings:
        raise DecisionDiagnosticsError("At least one sensitive grouping is required.")
    if bootstrap_resamples < 50:
        raise DecisionDiagnosticsError(
            "At least 50 bootstrap resamples are required for percentile intervals."
        )
    if small_group_n < 1 or small_class_n < 1:
        raise DecisionDiagnosticsError("Small-sample thresholds must be positive integers.")
    threshold_values = np.asarray(thresholds, dtype=float)
    if (
        threshold_values.ndim != 1
        or threshold_values.size == 0
        or not np.isfinite(threshold_values).all()
        or (threshold_values <= 0).any()
        or (threshold_values >= 1).any()
        or (np.diff(threshold_values) <= 0).any()
    ):
        raise DecisionDiagnosticsError(
            "Thresholds must be strictly increasing and between zero and one."
        )
    probability_arrays = {
        name: _as_probabilities(values, expected_size=n) for name, values in probabilities.items()
    }
    group_values: dict[str, np.ndarray] = {}
    for name, values in groupings.items():
        series = pd.Series(values).reset_index(drop=True)
        if len(series) != n or series.isna().any():
            raise DecisionDiagnosticsError(
                f"Grouping {name} must be non-missing and aligned to validation rows."
            )
        group_values[str(name)] = series.astype(str).to_numpy()

    group_ids = pd.Series(duplicate_group_ids).reset_index(drop=True)
    if len(group_ids) != n or group_ids.isna().any():
        raise DecisionDiagnosticsError(
            "Duplicate-group IDs must be non-missing and aligned to validation rows."
        )
    group_codes, unique_group_values = pd.factorize(group_ids.astype(str), sort=True)
    group_count = len(unique_group_values)
    if group_count < 2:
        raise DecisionDiagnosticsError("At least two duplicate-group clusters are required.")
    _, cluster_sizes = np.unique(group_codes, return_counts=True)
    repeated_group_count = int(np.sum(cluster_sizes > 1))

    rng = np.random.default_rng(random_seed)
    sampled_clusters = rng.integers(0, group_count, size=(bootstrap_resamples, group_count))
    bootstrap_weights = np.zeros((bootstrap_resamples, group_count), dtype=np.int16)
    np.add.at(
        bootstrap_weights,
        (np.repeat(np.arange(bootstrap_resamples), group_count), sampled_clusters.ravel()),
        1,
    )
    bootstrap_weights = bootstrap_weights.astype(np.float64, copy=False)

    metric_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    for model_name, probability in probability_arrays.items():
        for threshold in threshold_values:
            predicted = probability >= threshold
            for grouping_name, observed_groups in group_values.items():
                categories = sorted(set(observed_groups), key=_category_sort_key)
                cell_columns: list[np.ndarray] = []
                for category in categories:
                    in_group = observed_groups == category
                    cell_conditions = (
                        in_group & (y == 1) & predicted,
                        in_group & (y == 0) & predicted,
                        in_group & (y == 1) & ~predicted,
                        in_group & (y == 0) & ~predicted,
                    )
                    for condition in cell_conditions:
                        cell_columns.append(
                            np.bincount(
                                group_codes[condition], minlength=group_count
                            ).astype(np.float64)
                        )
                cluster_cell_counts = np.column_stack(cell_columns)
                bootstrap_cell_counts = (bootstrap_weights @ cluster_cell_counts).reshape(
                    bootstrap_resamples, len(categories), 4
                )
                point_cell_counts = cluster_cell_counts.sum(axis=0).reshape(len(categories), 4)

                tp, fp, fn, tn = (point_cell_counts[:, index] for index in range(4))
                group_n = tp + fp + fn + tn
                positives = tp + fn
                negatives = fp + tn
                point_metrics = {
                    "selection_rate": _ratio(tp + fp, group_n),
                    "true_positive_rate": _ratio(tp, positives),
                    "false_positive_rate": _ratio(fp, negatives),
                    "precision": _ratio(tp, tp + fp),
                }
                btp, bfp, bfn, btn = (bootstrap_cell_counts[:, :, index] for index in range(4))
                bootstrap_metrics = {
                    "selection_rate": _ratio(btp + bfp, btp + bfp + bfn + btn),
                    "true_positive_rate": _ratio(btp, btp + bfn),
                    "false_positive_rate": _ratio(bfp, bfp + btn),
                    "precision": _ratio(btp, btp + bfp),
                }

                for metric_name in FAIRNESS_METRICS:
                    metric_values = point_metrics[metric_name]
                    bootstrap_values = bootstrap_metrics[metric_name]
                    for idx, category in enumerate(categories):
                        lower, upper, valid = _interval(bootstrap_values[:, idx])
                        small_reasons = []
                        if group_n[idx] < small_group_n:
                            small_reasons.append(f"n<{small_group_n}")
                        if positives[idx] < small_class_n:
                            small_reasons.append(f"positive_count<{small_class_n}")
                        if negatives[idx] < small_class_n:
                            small_reasons.append(f"negative_count<{small_class_n}")
                        if not np.isfinite(metric_values[idx]):
                            small_reasons.append("point_estimate_undefined")
                        if valid < int(0.95 * bootstrap_resamples):
                            small_reasons.append("fewer_than_95_percent_valid_bootstrap_estimates")
                        metric_rows.append({
                            "model": model_name,
                            "grouping": grouping_name,
                            "subgroup": category,
                            "threshold": float(threshold),
                            "sample_size": int(group_n[idx]),
                            "positive_count": int(positives[idx]),
                            "negative_count": int(negatives[idx]),
                            "metric": metric_name,
                            "estimate": float(metric_values[idx]),
                            "ci_95_lower": lower,
                            "ci_95_upper": upper,
                            "ci_valid_resamples": valid,
                            "bootstrap_resamples": int(bootstrap_resamples),
                            "small_sample_flag": bool(
                                group_n[idx] < small_group_n
                                or positives[idx] < small_class_n
                                or negatives[idx] < small_class_n
                            ),
                            "unstable_estimate_flag": bool(small_reasons),
                            "instability_reasons": ";".join(small_reasons),
                        })

                    point_gap = (
                        float(np.max(metric_values) - np.min(metric_values))
                        if np.isfinite(metric_values).all() else float("nan")
                    )
                    complete_bootstrap = np.isfinite(bootstrap_values).all(axis=1)
                    bootstrap_gaps = np.full(bootstrap_resamples, np.nan, dtype=float)
                    if complete_bootstrap.any():
                        values = bootstrap_values[complete_bootstrap]
                        bootstrap_gaps[complete_bootstrap] = values.max(axis=1) - values.min(axis=1)
                    gap_lower, gap_upper, gap_valid = _interval(bootstrap_gaps)
                    gap_rows.append({
                        "model": model_name,
                        "grouping": grouping_name,
                        "threshold": float(threshold),
                        "metric": metric_name,
                        "maximum_subgroup_gap": point_gap,
                        "ci_95_lower": gap_lower,
                        "ci_95_upper": gap_upper,
                        "ci_valid_resamples": gap_valid,
                        "subgroups_compared": len(categories),
                        "gap_requires_all_subgroups_defined": True,
                        "unstable_estimate_flag": bool(
                            not np.isfinite(point_gap)
                            or gap_valid < int(0.95 * bootstrap_resamples)
                        ),
                        "bootstrap_resamples": int(bootstrap_resamples),
                    })
                selection_bootstrap = bootstrap_metrics["selection_rate"]
                tpr_bootstrap = bootstrap_metrics["true_positive_rate"]
                fpr_bootstrap = bootstrap_metrics["false_positive_rate"]
                selection_point = point_metrics["selection_rate"]
                tpr_point = point_metrics["true_positive_rate"]
                fpr_point = point_metrics["false_positive_rate"]
                dp_point = (
                    float(np.max(selection_point) - np.min(selection_point))
                    if np.isfinite(selection_point).all()
                    else float("nan")
                )
                eo_point = (
                    float(
                        max(
                            np.max(tpr_point) - np.min(tpr_point),
                            np.max(fpr_point) - np.min(fpr_point),
                        )
                    )
                    if np.isfinite(tpr_point).all() and np.isfinite(fpr_point).all()
                    else float("nan")
                )
                dp_valid = np.isfinite(selection_bootstrap).all(axis=1)
                dp_bootstrap = np.full(bootstrap_resamples, np.nan, dtype=float)
                dp_bootstrap[dp_valid] = (
                    selection_bootstrap[dp_valid].max(axis=1)
                    - selection_bootstrap[dp_valid].min(axis=1)
                )
                eo_valid = (
                    np.isfinite(tpr_bootstrap).all(axis=1)
                    & np.isfinite(fpr_bootstrap).all(axis=1)
                )
                eo_bootstrap = np.full(bootstrap_resamples, np.nan, dtype=float)
                if eo_valid.any():
                    tpr_gap = (
                        tpr_bootstrap[eo_valid].max(axis=1)
                        - tpr_bootstrap[eo_valid].min(axis=1)
                    )
                    fpr_gap = (
                        fpr_bootstrap[eo_valid].max(axis=1)
                        - fpr_bootstrap[eo_valid].min(axis=1)
                    )
                    eo_bootstrap[eo_valid] = np.maximum(tpr_gap, fpr_gap)
                for metric_name, point_gap_value, bootstrap_gap_values in (
                    ("demographic_parity_difference", dp_point, dp_bootstrap),
                    ("equalized_odds_difference", eo_point, eo_bootstrap),
                ):
                    lower, upper, valid = _interval(bootstrap_gap_values)
                    gap_rows.append({
                        "model": model_name,
                        "grouping": grouping_name,
                        "threshold": float(threshold),
                        "metric": metric_name,
                        "maximum_subgroup_gap": point_gap_value,
                        "ci_95_lower": lower,
                        "ci_95_upper": upper,
                        "ci_valid_resamples": valid,
                        "subgroups_compared": len(categories),
                        "gap_requires_all_subgroups_defined": True,
                        "unstable_estimate_flag": bool(
                            not np.isfinite(point_gap_value)
                            or valid < int(0.95 * bootstrap_resamples)
                        ),
                        "bootstrap_resamples": int(bootstrap_resamples),
                        "gap_definition": (
                            "max(selection_rate)-min(selection_rate)"
                            if metric_name == "demographic_parity_difference"
                            else "max(TPR range, FPR range)"
                        ),
                    })

    metrics_frame = pd.DataFrame(metric_rows).sort_values(
        ["model", "grouping", "threshold", "subgroup", "metric"], ignore_index=True
    )
    gaps_frame = pd.DataFrame(gap_rows).sort_values(
        ["model", "grouping", "threshold", "metric"], ignore_index=True
    )
    metadata = {
        "status": "completed",
        "scope": "validation_only",
        "models": list(probability_arrays),
        "metrics": list(FAIRNESS_METRICS),
        "group_gap_metrics": [
            "demographic_parity_difference",
            "equalized_odds_difference",
        ],
        "thresholds": [float(value) for value in threshold_values],
        "threshold_grid_is_diagnostic_only": True,
        "operating_threshold_selected_or_recommended": False,
        "sensitive_groupings": {
            name: sorted(set(values), key=_category_sort_key)
            for name, values in group_values.items()
        },
        "validation_row_count": int(n),
        "validation_positive_count": int(y.sum()),
        "validation_negative_count": int(n - y.sum()),
        "duplicate_group_count": int(group_count),
        "repeated_duplicate_group_count": repeated_group_count,
        "resampling_unit": "duplicate_group_id",
        "bootstrap_resamples": int(bootstrap_resamples),
        "random_seed": int(random_seed),
        "confidence_interval": "percentile 95% interval from duplicate-group bootstrap",
        "small_group_n_threshold": int(small_group_n),
        "small_class_count_threshold": int(small_class_n),
        "precision_undefined_when_no_positive_predictions": True,
        "maximum_gap_definition": (
            "max(subgroup metric) - min(subgroup metric); "
            "unavailable if any subgroup metric is undefined"
        ),
        "demographic_parity_definition": (
            "max subgroup selection rate minus min subgroup selection rate"
        ),
        "equalized_odds_definition": "maximum of the subgroup TPR range and subgroup FPR range",
        "fairness_certification": False,
        "threshold_selection_performed": False,
    }
    return metrics_frame, gaps_frame, metadata
