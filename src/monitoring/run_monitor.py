"""Operational monitoring runner for governed batches and simulated scenarios.

This package is independent of src/development and src/validation. It consumes
feature-and-score frames from the governed CSV/Parquet contract only.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monitoring.distribution import build_distribution_diagnostics

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_COLUMNS = (
    "LIMIT_BAL", "EDUCATION", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
)
PAY_STATUS_COLUMNS = {f"PAY_{month}" for month in range(1, 7)}
OPTIONAL_BATCH_COLUMNS = {
    "probability",
    "y_true",
    "label_available_at",
    "SEX",
    "MARRIAGE",
    "age_band",
    "subgroup",
    "decision",
    "simulation_source",
    "simulation_scenario",
}


def _validate_batch_schema(frame: pd.DataFrame, label: str) -> None:
    """Reject duplicate or undeclared columns, including identifiers and API-log payloads."""
    if not frame.columns.is_unique:
        duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise ValueError(f"{label} batch contains duplicate column names: {duplicates}.")
    if {"probability", "predicted_probability"}.issubset(frame.columns):
        raise ValueError(
            f"{label} batch must contain only one score column: "
            "predicted_probability or its legacy alias probability."
        )
    allowed = set(FEATURE_COLUMNS) | {
        "predicted_probability",
        "model_version",
        "scored_at_utc",
    } | OPTIONAL_BATCH_COLUMNS
    unexpected = set(frame.columns) - allowed
    if unexpected:
        raise ValueError(
            f"{label} batch contains unsupported columns {sorted(unexpected)}. "
            "Use only the governed batch schema; customer identifiers, request "
            "metadata and raw API-log fields are not permitted."
        )


def _validate_optional_labels(frame: pd.DataFrame, label: str) -> None:
    """Reject malformed non-null labels instead of silently excluding them."""
    if "y_true" in frame:
        raw_labels = frame["y_true"]
        labels = pd.to_numeric(raw_labels, errors="coerce")
        invalid = raw_labels.notna() & (labels.isna() | ~labels.isin([0, 1]))
        if invalid.any():
            raise ValueError(
                f"{label} batch y_true values must be binary 0/1 or null."
            )
        frame["y_true"] = labels
    if "decision" in frame:
        decisions = frame["decision"].astype("string").str.strip().str.lower()
        if decisions.isna().any() or not decisions.isin(["flag", "no_flag"]).all():
            raise ValueError(
                f"{label} batch decision values must be 'flag' or 'no_flag'."
            )
        frame["decision"] = decisions


def read_prediction_log(path: Path | str) -> pd.DataFrame:
    """Reject raw API SQLite logs; monitoring accepts governed batch files only."""
    raise ValueError(
        "Raw API prediction logs are not an accepted monitoring input, even when "
        "they contain input_features_json. Supply separate governed reference and "
        "current CSV/Parquet batches matching docs/monitoring_input_contract.md."
    )


def _load_thresholds(path: Path | str | None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "config/monitoring_thresholds.yaml"
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to read monitoring thresholds.") from error
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict) or config.get("status") != "provisional":
        raise ValueError(
            "Monitoring thresholds must be explicitly marked status: provisional; "
            "approved operational thresholds are not accepted by this prototype."
        )
    psi = config.get("psi")
    diagnostics = config.get("distribution_diagnostics")
    if not isinstance(diagnostics, dict) or diagnostics.get("status") != "provisional":
        raise ValueError("Distribution diagnostic settings must remain explicitly provisional.")
    if not isinstance(psi, dict) or not isinstance(diagnostics, dict):
        raise ValueError(
            "Monitoring configuration requires psi and distribution_diagnostics objects."
        )
    for name in ("amber", "red"):
        value = psi.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"PSI threshold {name} must be finite and numeric.")
    if float(psi["amber"]) < 0 or float(psi["red"]) <= float(psi["amber"]):
        raise ValueError("PSI thresholds must satisfy 0 <= amber < red.")
    if isinstance(psi.get("bins"), bool) or not isinstance(psi.get("bins"), int) or psi["bins"] < 2:
        raise ValueError("PSI bins must be an integer of at least 2.")
    epsilon = psi.get("epsilon")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("PSI epsilon must be a finite positive number.")
    for name in ("minimum_reference_samples", "minimum_current_samples"):
        value = diagnostics.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    categorical = diagnostics.get("categorical_features")
    if (
        not isinstance(categorical, list)
        or not categorical
        or len(categorical) != len(set(categorical))
        or not set(categorical).issubset(set(FEATURE_COLUMNS))
    ):
        raise ValueError(
            "distribution_diagnostics.categorical_features must be unique model features."
        )
    if diagnostics.get("ks_method") not in {"auto", "exact", "asymp"}:
        raise ValueError("distribution_diagnostics.ks_method must be auto, exact or asymp.")
    return config


def _alert(
    alerts: list[dict[str, Any]],
    *,
    metric: str,
    value: float,
    amber: float,
    red: float,
    action: str,
    timestamp: str,
    strict: bool = False,
) -> str:
    """Append a green/amber/red alert and return its status."""
    amber_hit = value > amber if strict else value >= amber
    red_hit = value > red if strict else value >= red
    status = "red" if red_hit else "amber" if amber_hit else "green"
    alerts.append(
        {
            "metric": metric,
            "value": float(value),
            "threshold": {"amber": float(amber), "red": float(red)},
            "status": status,
            "recommended_action": action,
            "timestamp": timestamp,
            "decision_impact": (
                "advisory_only; no model approval/rejection, policy change or retraining"
            ),
        }
    )
    return status


def _quality_mask(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    """Flag rows with missing, non-finite or documented out-of-range inputs."""
    invalid = pd.Series(False, index=frame.index)
    for name in FEATURE_COLUMNS:
        values = pd.to_numeric(frame[name], errors="coerce")
        invalid |= values.isna() | ~np.isfinite(values)
        if name == "LIMIT_BAL":
            invalid |= values <= 0
            # A tenfold reference maximum is a conservative pipeline-scaling screen.
            reference_max = pd.to_numeric(reference[name], errors="coerce").max()
            invalid |= values > reference_max * 10
        elif name == "AGE":
            invalid |= ~values.between(18, 100)
        elif name == "EDUCATION":
            invalid |= ~values.isin([1, 2, 3, 4])
        elif name in PAY_STATUS_COLUMNS:
            # PAY_AMT1..PAY_AMT6 are monetary amounts, not status codes.
            invalid |= ~values.isin(range(-2, 10))
    return invalid


def _range_alert(
    alerts: list[dict[str, Any]],
    *,
    metric: str,
    value: float,
    amber_range: list[float],
    red_range: list[float],
    action: str,
    timestamp: str,
) -> str:
    """Alert when a calibration measure falls outside provisional reference ranges."""
    if value < red_range[0] or value > red_range[1]:
        status = "red"
    elif value < amber_range[0] or value > amber_range[1]:
        status = "amber"
    else:
        status = "green"
    alerts.append(
        {
            "metric": metric,
            "value": float(value),
            "threshold": {
                "amber_outside": [float(amber_range[0]), float(amber_range[1])],
                "red_outside": [float(red_range[0]), float(red_range[1])],
            },
            "status": status,
            "recommended_action": action,
            "timestamp": timestamp,
            "decision_impact": (
                "advisory_only; no model approval/rejection, policy change or retraining"
            ),
        }
    )
    return status


def _append_inconclusive_psi_alert(
    alerts: list[dict[str, Any]],
    *,
    metric: str,
    diagnostic: dict[str, Any],
    amber: float,
    red: float,
    action: str,
    timestamp: str,
) -> None:
    """Record unavailable PSI without substituting an artificial metric value."""
    alerts.append(
        {
            "metric": metric,
            "value": None,
            "threshold": {"amber": float(amber), "red": float(red), "status": "provisional"},
            "status": "inconclusive",
            "diagnostic_status": diagnostic["status"],
            "reference_sample_size": diagnostic["reference_sample_size"],
            "current_sample_size": diagnostic["current_sample_size"],
            "recommended_action": action,
            "timestamp": timestamp,
            "decision_impact": (
                "advisory_only; no model approval/rejection, policy change or retraining"
            ),
        }
    )


def _tpr_gap(frame: pd.DataFrame, group_column: str) -> float | None:
    """Return max-minus-min TPR only from the decisions actually applied.

    A probability-only batch is insufficient: the monitor must not invent a
    0.5 cutoff when the serving threshold is model-specific or owner-approved.
    """
    if group_column not in frame or "y_true" not in frame or "decision" not in frame:
        return None
    predicted_positive = (
        frame["decision"].astype("string").str.strip().str.lower().eq("flag")
    )
    labels = pd.to_numeric(frame["y_true"], errors="coerce")
    data = pd.DataFrame(
        {
            "group": frame[group_column],
            "actual": labels,
            "predicted": predicted_positive,
        }
    ).dropna()
    recalls = []
    for _, group in data.groupby("group"):
        positives = group.loc[group["actual"] == 1]
        if not positives.empty:
            recalls.append(float(positives["predicted"].mean()))
    return max(recalls) - min(recalls) if len(recalls) >= 2 else None


def _timezone_aware_utc_series(values: pd.Series) -> pd.Series:
    """Parse explicit-offset timestamps and normalize them to UTC."""
    parsed = []
    for value in values:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            timestamp = pd.NaT
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            parsed.append(pd.NaT)
        else:
            parsed.append(timestamp.tz_convert("UTC"))
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns, UTC]")


def _validate_batch_metadata(frame: pd.DataFrame, label: str) -> str:
    """Require one model version and a valid scoring timestamp for every row."""
    required = {"model_version", "scored_at_utc"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{label} batch must include model_version and scored_at_utc; "
            f"missing={sorted(missing)}."
        )

    versions = frame["model_version"].astype("string").str.strip()
    if versions.isna().any() or versions.eq("").any() or versions.nunique() != 1:
        raise ValueError(
            f"{label} batch must contain one non-empty model_version for all rows."
        )

    # Duplicate timestamps are accepted as provenance metadata. The monitor does
    # not use scored_at_utc as an observation-time series or infer temporal drift.
    timestamps = _timezone_aware_utc_series(frame["scored_at_utc"])
    if timestamps.isna().any():
        raise ValueError(
            f"{label} batch scored_at_utc values must be valid timezone-aware UTC timestamps."
        )
    return str(versions.iloc[0])


def _labelled_rows(frame: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Use only labels with an explicit availability time at or before as_of."""
    if "y_true" not in frame or "label_available_at" not in frame:
        return frame.iloc[0:0].copy()
    mask = frame["y_true"].notna()
    available = _timezone_aware_utc_series(frame["label_available_at"])
    mask &= available.notna() & (available <= pd.Timestamp(as_of))
    return frame.loc[mask].copy()


def _load_operational_metrics(path: Path | str) -> dict[str, float]:
    """Load a bounded, finite API metrics summary for alert evaluation."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Operational metrics must be a readable JSON object.") from error

    if not isinstance(payload, dict):
        raise ValueError("Operational metrics must be a JSON object.")
    allowed = {"error_rate", "p95_latency_ms"}
    unexpected = set(payload) - allowed
    if unexpected:
        raise ValueError(
            f"Operational metrics contain unsupported fields: {sorted(unexpected)}."
        )
    if not payload:
        raise ValueError(
            "Operational metrics must include error_rate, p95_latency_ms or both."
        )

    validated: dict[str, float] = {}
    for name, raw_value in payload.items():
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"Operational metric {name} must be a numeric value.")
        value = float(raw_value)
        if not np.isfinite(value):
            raise ValueError(f"Operational metric {name} must be finite.")
        if name == "error_rate" and not 0.0 <= value <= 1.0:
            raise ValueError("Operational metric error_rate must be within [0, 1].")
        if name == "p95_latency_ms" and value < 0.0:
            raise ValueError("Operational metric p95_latency_ms must be non-negative.")
        validated[name] = value
    return validated


def _write_evidently_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create an Evidently data-drift HTML report (Evidently 0.4 API)."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError as error:
        raise RuntimeError(
            "Evidently is required to generate the operational HTML report. "
            "Install requirements-dev.txt."
        ) from error
    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference.loc[:, list(FEATURE_COLUMNS)],
        current_data=current.loc[:, list(FEATURE_COLUMNS)],
    )
    report.save_html(str(output_path))


def run_monitor(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    output_dir: Path | str,
    thresholds_path: Path | str | None = None,
    scenario: str = "unspecified",
    simulated: bool = False,
    as_of: datetime | None = None,
    operational_metrics_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compare a reference and current batch, write Evidently HTML and alerts JSON."""
    _validate_batch_schema(reference, "Reference")
    _validate_batch_schema(current, "Current")
    missing_reference = set(FEATURE_COLUMNS) - set(reference.columns)
    missing_current = set(FEATURE_COLUMNS) - set(current.columns)
    if missing_reference or missing_current:
        raise ValueError(
            "Monitoring frames must include all 21 model features; "
            f"reference missing={sorted(missing_reference)}, "
            f"current missing={sorted(missing_current)}."
        )
    reference = reference.copy()
    current = current.copy()
    if reference.empty or current.empty:
        raise ValueError("Reference and current monitoring frames must not be empty.")
    score_column = "predicted_probability"
    if score_column not in reference and "probability" in reference:
        reference = reference.rename(columns={"probability": score_column})
    if score_column not in current and "probability" in current:
        current = current.rename(columns={"probability": score_column})
    if score_column not in reference or score_column not in current:
        raise ValueError(
            "Reference and current batches must include actual model score probabilities."
        )

    for label, frame in (("Reference", reference), ("Current", current)):
        for feature in FEATURE_COLUMNS:
            raw_values = frame[feature]
            numeric_values = pd.to_numeric(raw_values, errors="coerce")
            malformed = raw_values.notna() & numeric_values.isna()
            if malformed.any():
                raise ValueError(
                    f"{label} batch feature {feature} contains non-numeric values."
                )
            frame[feature] = numeric_values

    reference_version = _validate_batch_metadata(reference, "Reference")
    current_version = _validate_batch_metadata(current, "Current")
    if reference_version != current_version:
        raise ValueError(
            "Reference and current batches must use the same model_version; "
            "compare each model version with its own reference batch."
        )

    for label, frame in (("Reference", reference), ("Current", current)):
        scores = pd.to_numeric(frame[score_column], errors="coerce")
        if (
            scores.isna().any()
            or not np.isfinite(scores.to_numpy(dtype=float)).all()
            or not scores.between(0.0, 1.0).all()
        ):
            raise ValueError(
                f"{label} batch scores must be finite probabilities within [0, 1]."
            )
        frame[score_column] = scores.astype(float)

    _validate_optional_labels(reference, "Reference")
    _validate_optional_labels(current, "Current")
    reference_invalid = _quality_mask(reference, reference)
    if reference_invalid.any():
        raise ValueError(
            "Reference baseline contains missing, non-finite or out-of-range "
            f"model features in {int(reference_invalid.sum())} rows; "
            "repair the reference batch before calculating drift."
        )

    config = _load_thresholds(thresholds_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    evaluation_time = as_of or datetime.now(timezone.utc)
    if evaluation_time.tzinfo is None or evaluation_time.utcoffset() is None:
        raise ValueError("Monitoring evaluation time must be timezone-aware.")
    alerts: list[dict[str, Any]] = []
    psi_config = config["psi"]
    diagnostic_config = config["distribution_diagnostics"]
    statistical_diagnostics = build_distribution_diagnostics(
        reference,
        current,
        feature_columns=FEATURE_COLUMNS,
        categorical_features=diagnostic_config["categorical_features"],
        score_column=score_column,
        minimum_reference_samples=diagnostic_config["minimum_reference_samples"],
        minimum_current_samples=diagnostic_config["minimum_current_samples"],
        psi_bins=psi_config["bins"],
        epsilon=float(psi_config["epsilon"]),
        ks_method=diagnostic_config["ks_method"],
        psi_thresholds={"amber": float(psi_config["amber"]), "red": float(psi_config["red"])},
    )
    diagnostic_lookup = {
        (item["feature"], item["metric"]): item
        for item in statistical_diagnostics
    }
    psi_action = "Investigate the input population and pipeline; escalation remains owner-reviewed."
    for feature in FEATURE_COLUMNS:
        diagnostic = diagnostic_lookup[(feature, "psi")]
        if diagnostic["value"] is None:
            _append_inconclusive_psi_alert(
                alerts,
                metric=f"feature_psi:{feature}",
                diagnostic=diagnostic,
                amber=float(psi_config["amber"]),
                red=float(psi_config["red"]),
                action=(
                    "PSI is inconclusive at the available finite sample support; "
                    "review the separate input-quality diagnostic."
                ),
                timestamp=timestamp,
            )
        else:
            _alert(
                alerts,
                metric=f"feature_psi:{feature}",
                value=float(diagnostic["value"]),
                amber=float(psi_config["amber"]),
                red=float(psi_config["red"]),
                action=psi_action,
                timestamp=timestamp,
            )

    score_diagnostic = diagnostic_lookup[(score_column, "psi")]
    score_action = (
        "Investigate score distribution changes and assess calibration/revalidation with an owner."
    )
    if score_diagnostic["value"] is None:
        _append_inconclusive_psi_alert(
            alerts,
            metric="score_psi",
            diagnostic=score_diagnostic,
            amber=float(psi_config["amber"]),
            red=float(psi_config["red"]),
            action="Score PSI is inconclusive at the available finite sample support.",
            timestamp=timestamp,
        )
    else:
        _alert(
            alerts,
            metric="score_psi",
            value=float(score_diagnostic["value"]),
            amber=float(psi_config["amber"]),
            red=float(psi_config["red"]),
            action=score_action,
            timestamp=timestamp,
        )
    reference_scores = pd.to_numeric(reference[score_column], errors="coerce").to_numpy(dtype=float)
    current_scores = pd.to_numeric(current[score_column], errors="coerce").to_numpy(dtype=float)
    reference_scores = reference_scores[np.isfinite(reference_scores)]
    current_scores = current_scores[np.isfinite(current_scores)]
    if reference_scores.size == 0:
        raise ValueError("Reference baseline has no finite model scores.")
    if current_scores.size == 0:
        relative_change = float(config["predicted_default_rate"]["relative_change"]["red"]) + 1.0
    else:
        reference_rate = float(reference_scores.mean())
        current_rate = float(current_scores.mean())
        relative_change = abs(current_rate - reference_rate) / max(abs(reference_rate), 1e-9)
    rate_config = config["predicted_default_rate"]["relative_change"]
    _alert(
        alerts,
        metric="predicted_default_rate_relative_change",
        value=relative_change,
        amber=float(rate_config["amber"]),
        red=float(rate_config["red"]),
        action="Check whether the scored population changed and review decision volume.",
        timestamp=timestamp,
        strict=True,
    )

    invalid_rows = _quality_mask(current, reference)
    invalid_share = float(invalid_rows.mean())
    quality_config = config["input_quality"]["missing_or_out_of_range_share"]
    _alert(
        alerts,
        metric="missing_or_out_of_range_input_share",
        value=invalid_share,
        amber=float(quality_config["amber"]),
        red=float(quality_config["red"]),
        action="Check upstream data feed, schema mapping and feature scaling.",
        timestamp=timestamp,
        strict=True,
    )
    for feature in FEATURE_COLUMNS:
        if (
            reference[feature].nunique(dropna=True) > 1
            and current[feature].nunique(dropna=True) <= 1
        ):
            _alert(
                alerts,
                metric=f"constant_feature:{feature}",
                value=1.0,
                amber=1.0,
                red=1.0,
                action="Treat as a data-pipeline break; stop downstream scoring until corrected.",
                timestamp=timestamp,
            )

    labelled = _labelled_rows(current, evaluation_time)
    if not labelled.empty and {"y_true", score_column}.issubset(labelled.columns):
        labels = pd.to_numeric(labelled["y_true"], errors="coerce")
        scores = pd.to_numeric(labelled[score_column], errors="coerce")
        valid = labels.notna() & scores.notna()
        labelled = labelled.loc[valid].copy()
        if len(labelled) and labelled["y_true"].nunique() == 2:
            prevalence = float(pd.to_numeric(labelled["y_true"]).mean())
            score_mean = float(pd.to_numeric(labelled[score_column]).mean())
            calibration_gap = abs(prevalence - score_mean)
            gap_config = config["calibration"]["labelled_prevalence_gap"]
            _alert(
                alerts,
                metric="labelled_prevalence_calibration_gap",
                value=calibration_gap,
                amber=float(gap_config["amber"]),
                red=float(gap_config["red"]),
                action="Review calibration intercept and population prior; consider recalibration.",
                timestamp=timestamp,
                strict=True,
            )
            reference_labelled = _labelled_rows(reference, evaluation_time)
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.metrics import roc_auc_score

                clipped_scores = np.clip(
                    pd.to_numeric(labelled[score_column], errors="coerce").to_numpy(dtype=float),
                    1e-6,
                    1.0 - 1e-6,
                )
                score_logits = np.log(clipped_scores / (1.0 - clipped_scores)).reshape(-1, 1)
                calibration_model = LogisticRegression(C=1e6, max_iter=1000)
                calibration_model.fit(score_logits, labels.to_numpy(dtype=int))
                slope = float(calibration_model.coef_[0, 0])
                slope_config = config["calibration"]["slope"]
                _range_alert(
                    alerts,
                    metric="labelled_calibration_slope",
                    value=slope,
                    amber_range=[float(item) for item in slope_config["amber_outside"]],
                    red_range=[float(item) for item in slope_config["red_outside"]],
                    action=(
                        "Review calibration stability; recalibrate or redevelop "
                        "when the red range is breached."
                    ),
                    timestamp=timestamp,
                )
                current_auc = float(roc_auc_score(labelled["y_true"], labelled[score_column]))
                if (
                    np.isfinite(current_auc)
                    and {"y_true", score_column}.issubset(reference_labelled.columns)
                    and reference_labelled["y_true"].nunique() == 2
                ):
                    reference_auc = float(
                        roc_auc_score(
                            reference_labelled["y_true"],
                            reference_labelled[score_column],
                        )
                    )
                    drop = max(reference_auc - current_auc, 0.0)
                    performance_config = config["performance"]["roc_auc_drop"]
                    _alert(
                        alerts,
                        metric="labelled_roc_auc_drop",
                        value=drop,
                        amber=float(performance_config["amber"]),
                        red=float(performance_config["red"]),
                        action=(
                            "Investigate discrimination deterioration; red requires "
                            "model-risk review."
                        ),
                        timestamp=timestamp,
                        strict=True,
                    )
            except (ValueError, ImportError):
                LOGGER.warning("Scikit-learn labelled metrics unavailable for this monitoring run.")

            subgroup_config = config.get("subgroup", {}).get("tpr_gap_increase", {})
            for group_column in ("SEX", "MARRIAGE", "age_band", "subgroup"):
                current_gap = _tpr_gap(labelled, group_column)
                reference_gap = _tpr_gap(reference_labelled, group_column)
                if current_gap is not None and reference_gap is not None:
                    increase = max(current_gap - reference_gap, 0.0)
                    _alert(
                        alerts,
                        metric=f"subgroup_tpr_gap_increase:{group_column}",
                        value=increase,
                        amber=float(subgroup_config["amber"]),
                        red=float(subgroup_config["red"]),
                        action=(
                            "Review subgroup performance with the approved "
                            "fairness evaluation interface."
                        ),
                        timestamp=timestamp,
                        strict=True,
                    )

    if operational_metrics_path:
        ops = _load_operational_metrics(operational_metrics_path)
        api_config = config["api"]
        if "error_rate" in ops:
            _alert(
                alerts,
                metric="api_error_rate",
                value=float(ops["error_rate"]),
                amber=float(api_config["error_rate"]["amber"]),
                red=float(api_config["error_rate"]["red"]),
                action="Investigate server errors and upstream dependencies.",
                timestamp=timestamp,
                strict=True,
            )
        if "p95_latency_ms" in ops:
            _alert(
                alerts,
                metric="api_p95_latency_ms",
                value=float(ops["p95_latency_ms"]),
                amber=float(api_config["p95_latency_ms"]["amber"]),
                red=float(api_config["p95_latency_ms"]["red"]),
                action="Investigate latency, resource pressure and inference timeout settings.",
                timestamp=timestamp,
                strict=True,
            )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "evidently_report.html"
    _write_evidently_report(reference, current, report_path)
    if simulated:
        report_html = report_path.read_text(encoding="utf-8")
        banner = (
            '<div style="padding:12px;background:#fff3cd;color:#664d03;'
            'font-weight:bold;border:1px solid #ffecb5">'
            f"SIMULATED MONITORING RESULT — {scenario}</div>"
        )
        if "<body>" in report_html:
            report_html = report_html.replace("<body>", "<body>" + banner, 1)
        else:
            report_html = banner + report_html
        report_path.write_text(report_html, encoding="utf-8")
    statistical_statuses = {item["status"] for item in statistical_diagnostics}
    if statistical_statuses.issubset({"calculated", "calculated_with_nonfinite_exclusions"}):
        statistical_status = "calculated"
    elif statistical_statuses.intersection({"calculated", "calculated_with_nonfinite_exclusions"}):
        statistical_status = "partially_inconclusive"
    else:
        statistical_status = "inconclusive"
    statistical_path = destination / "statistical_diagnostics.json"
    statistical_payload = {
        "schema_version": "1.0",
        "scenario": scenario,
        "simulated": bool(simulated),
        "diagnostic_status": statistical_status,
        "decision_impact": "advisory_only",
        "reference_batch_rows": int(len(reference)),
        "current_batch_rows": int(len(current)),
        "model_version": reference_version,
        "configuration": {
            "threshold_status": config["status"],
            "psi": {
                "bins": int(psi_config["bins"]),
                "epsilon": float(psi_config["epsilon"]),
                "amber": float(psi_config["amber"]),
                "red": float(psi_config["red"]),
                "threshold_interpretation": "provisional existing PSI alert conventions only",
            },
            "distribution_diagnostics": {
                "status": diagnostic_config["status"],
                "minimum_reference_samples": int(diagnostic_config["minimum_reference_samples"]),
                "minimum_current_samples": int(diagnostic_config["minimum_current_samples"]),
                "categorical_features": list(diagnostic_config["categorical_features"]),
                "ks_method": diagnostic_config["ks_method"],
            },
        },
        "limitations": [
            "No suitable observation timestamp exists for temporal-drift inference; "
            "scored_at_utc is validated provenance only.",
            "Reference/current batches are cross-sectional distributions, not an ordered "
            "time series.",
            "Synthetic scenarios demonstrate calculation behavior and do not establish "
            "real temporal drift.",
            "No live customer telemetry, automatic production alerting or model action "
            "is implemented.",
            "Diagnostic values and any provisional PSI alert are advisory; they cannot "
            "approve/reject a model, change decision policy or trigger retraining.",
        ],
        "diagnostics": statistical_diagnostics,
    }
    statistical_path.write_text(
        json.dumps(statistical_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    alert_path = destination / "alerts.json"
    alert_payload = {
        "scenario": scenario,
        "simulated": bool(simulated),
        "threshold_status": config.get("status", "unknown"),
        "generated_at": timestamp,
        "as_of": evaluation_time.isoformat(),
        "statistical_diagnostics_file": str(statistical_path),
        "statistical_diagnostic_status": statistical_status,
        "decision_impact": "advisory_only",
        "alerts": alerts,
    }
    alert_path.write_text(
        json.dumps(alert_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    red_count = sum(item["status"] == "red" for item in alerts)
    amber_count = sum(item["status"] == "amber" for item in alerts)
    summary = {
        "scenario": scenario,
        "simulated": bool(simulated),
        "alerts": len(alerts),
        "amber": amber_count,
        "red": red_count,
        "evidently_report": str(report_path),
        "alerts_file": str(alert_path),
        "statistical_diagnostics_file": str(statistical_path),
        "statistical_diagnostic_status": statistical_status,
        "decision_impact": "advisory_only",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    """CLI entry point; non-zero exit is reserved for execution/input failures."""
    parser = argparse.ArgumentParser(description="Run CreditGuard operational monitoring.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Governed current CSV/Parquet batch; raw API prediction logs are not accepted.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--scenario", default="unspecified")
    parser.add_argument("--simulated", action="store_true")
    parser.add_argument("--operational-metrics", type=Path)
    args = parser.parse_args()

    def read_batch(path: Path) -> pd.DataFrame:
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        raise ValueError("Monitoring batch files must be CSV or Parquet.")

    reference = read_batch(args.reference)
    current = read_batch(args.current)
    result = run_monitor(
        reference,
        current,
        output_dir=args.output_dir,
        thresholds_path=args.thresholds,
        scenario=args.scenario,
        simulated=args.simulated,
        operational_metrics_path=args.operational_metrics,
    )
    LOGGER.info("Monitoring summary: %s", json.dumps(result, sort_keys=True))
    # Amber/red values are advisory report content, never CI/deployment/policy gates.
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
