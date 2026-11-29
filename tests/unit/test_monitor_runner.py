"""Focused tests for operational alert scenarios and serving-log compatibility."""

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from monitoring import run_monitor as monitor_module
from monitoring.run_monitor import FEATURE_COLUMNS, read_prediction_log
from scripts.simulate_drift import SCENARIOS, create_scenario, generate_synthetic_reference


@pytest.fixture(autouse=True)
def require_yaml():
    pytest.importorskip("yaml")


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return generate_synthetic_reference(rows=3000, seed=42)


@pytest.fixture(autouse=True)
def stub_evidently_report(monkeypatch):
    def write_report(reference, current, output_path):
        output_path.write_text(
            "<html><body>simulated monitoring report</body></html>",
            encoding="utf-8",
        )

    monkeypatch.setattr(monitor_module, "_write_evidently_report", write_report)


def monitor(reference, scenario, tmp_path):
    current = create_scenario(
        reference,
        scenario,
        seed=42 + SCENARIOS.index(scenario),
    )
    return monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / scenario,
        scenario=scenario,
        simulated=True,
        as_of=datetime.now(timezone.utc),
    )


def _payload(result):
    return json.loads(Path(result["alerts_file"]).read_text(encoding="utf-8"))


def _statistical_payload(result):
    return json.loads(
        Path(result["statistical_diagnostics_file"]).read_text(encoding="utf-8")
    )


def _diagnostic(payload, feature, metric):
    return next(
        item for item in payload["diagnostics"]
        if item["feature"] == feature and item["metric"] == metric
    )


def _alert(result, metric):
    alerts = _payload(result)["alerts"]
    return next(item for item in alerts if item["metric"] == metric)


def _red_alerts(result):
    return [
        item for item in _payload(result)["alerts"]
        if item["status"] == "red"
    ]


def test_subgroup_tpr_requires_recorded_serving_decisions():
    probability_only = pd.DataFrame(
        {
            "SEX": [1, 1, 2, 2, 1, 2],
            "y_true": [1, 1, 1, 1, 0, 0],
            "predicted_probability": [0.9, 0.1, 0.8, 0.7, 0.95, 0.2],
        }
    )
    assert monitor_module._tpr_gap(probability_only, "SEX") is None

    decided = probability_only.assign(
        decision=["flag", "no_flag", "flag", "flag", "no_flag", "no_flag"]
    )
    assert monitor_module._tpr_gap(decided, "SEX") == pytest.approx(0.5)


def test_quality_check_distinguishes_pay_status_from_payment_amounts(reference):
    current = reference.copy()
    for month in range(1, 7):
        current[f"PAY_AMT{month}"] = 12_000.0

    invalid = monitor_module._quality_mask(current, reference)
    assert not invalid.any()

    current.loc[0, "PAY_1"] = 10
    invalid = monitor_module._quality_mask(current, reference)
    assert invalid.loc[0]
    assert not invalid.iloc[1:].any()


def test_stable_scenario_produces_no_alerts(reference, tmp_path):
    result = monitor(reference, "stable", tmp_path)
    assert result["amber"] == 0
    assert result["red"] == 0, f"unexpected red alerts: {_red_alerts(result)}"


def test_mild_limit_shift_produces_amber_not_red(reference, tmp_path):
    result = monitor(reference, "mild_shift", tmp_path)
    alert = _alert(result, "feature_psi:LIMIT_BAL")
    assert alert["status"] == "amber"
    assert result["red"] == 0, f"unexpected red alerts: {_red_alerts(result)}"


def test_strong_repayment_and_score_shifts_produce_red_alerts(reference, tmp_path):
    result = monitor(reference, "strong_shift", tmp_path)
    assert _alert(result, "feature_psi:PAY_1")["status"] == "red"
    assert _alert(result, "score_psi")["status"] == "red"


def test_prior_shift_triggers_labelled_calibration_alert(reference, tmp_path):
    result = monitor(reference, "prior_shift", tmp_path)
    alert = _alert(result, "labelled_prevalence_calibration_gap")
    assert alert["status"] in {"amber", "red"}


def test_pipeline_break_produces_red_quality_alert(reference, tmp_path):
    result = monitor(reference, "pipeline_break", tmp_path)
    assert _alert(result, "missing_or_out_of_range_input_share")["status"] == "red"
    assert result["red"] > 0


def test_delayed_labels_do_not_produce_labelled_metrics(reference, tmp_path):
    result = monitor(reference, "delayed_labels", tmp_path)
    metric_names = {item["metric"] for item in _payload(result)["alerts"]}
    assert "labelled_prevalence_calibration_gap" not in metric_names
    assert "labelled_calibration_slope" not in metric_names


def test_simulation_outputs_are_marked_simulated(reference, tmp_path):
    result = monitor(reference, "stable", tmp_path)
    payload = _payload(result)
    statistical = _statistical_payload(result)
    report = Path(result["evidently_report"]).read_text(encoding="utf-8")
    assert payload["simulated"] is True
    assert statistical["simulated"] is True
    assert statistical["decision_impact"] == "advisory_only"
    assert result["simulated"] is True
    assert "SIMULATED MONITORING RESULT" in report


@pytest.mark.parametrize("batch_side", ["reference", "current"])
@pytest.mark.parametrize(
    ("missing_column", "message"),
    [
        ("AGE", "all 21 model features"),
        ("predicted_probability", "actual model score probabilities"),
        ("model_version", "must include model_version and scored_at_utc"),
        ("scored_at_utc", "must include model_version and scored_at_utc"),
    ],
)
def test_incomplete_monitoring_batches_fail_closed(
    reference,
    tmp_path,
    batch_side,
    missing_column,
    message,
):
    incomplete = reference.drop(columns=[missing_column])
    reference_batch = incomplete if batch_side == "reference" else reference
    current_batch = incomplete if batch_side == "current" else reference.copy()
    output_dir = tmp_path / "must-not-be-created"

    with pytest.raises(ValueError, match=message):
        monitor_module.run_monitor(
            reference_batch,
            current_batch,
            output_dir=output_dir,
            as_of=datetime.now(timezone.utc),
        )

    assert not output_dir.exists()


def test_mixed_model_versions_fail_closed(reference, tmp_path):
    current = reference.copy()
    current.loc[0, "model_version"] = "another-model-version"

    with pytest.raises(ValueError, match="one non-empty model_version"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "mixed-versions",
        )


def test_reference_and_current_model_versions_must_match(reference, tmp_path):
    current = reference.copy()
    current["model_version"] = "different-baseline-version"

    with pytest.raises(ValueError, match="same model_version"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "version-mismatch",
        )


def test_invalid_scoring_timestamp_fails_closed(reference, tmp_path):
    current = reference.copy()
    current.loc[0, "scored_at_utc"] = "not-a-timestamp"

    with pytest.raises(ValueError, match="valid timezone-aware UTC timestamps"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "invalid-timestamp",
        )


def test_labels_without_availability_timestamps_are_not_treated_as_outcomes(
    reference,
    tmp_path,
):
    current = create_scenario(reference, "prior_shift", seed=84)
    current = current.drop(columns=["label_available_at"])

    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "labels-without-availability",
        as_of=datetime.now(timezone.utc),
    )
    metric_names = {item["metric"] for item in _payload(result)["alerts"]}

    assert "labelled_prevalence_calibration_gap" not in metric_names
    assert "labelled_calibration_slope" not in metric_names
    assert "labelled_roc_auc_drop" not in metric_names


def test_naive_scoring_timestamp_fails_closed(reference, tmp_path):
    current = reference.copy()
    current.loc[0, "scored_at_utc"] = "2026-11-28T10:00:00"

    with pytest.raises(ValueError, match="valid timezone-aware UTC timestamps"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "naive-timestamp",
        )


def test_naive_label_availability_timestamp_is_not_treated_as_available(
    reference,
    tmp_path,
):
    current = create_scenario(reference, "prior_shift", seed=85)
    current["label_available_at"] = "2026-11-01T00:00:00"

    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "naive-label-time",
        as_of=datetime.now(timezone.utc),
    )
    metric_names = {item["metric"] for item in _payload(result)["alerts"]}

    assert "labelled_prevalence_calibration_gap" not in metric_names
    assert "labelled_calibration_slope" not in metric_names
    assert "labelled_roc_auc_drop" not in metric_names


def test_api_prediction_logs_are_never_monitoring_batches(tmp_path):
    database = tmp_path / "predictions.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                request_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                customer_reference_hmac TEXT,
                probability REAL NOT NULL,
                decision TEXT NOT NULL
            )
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(predictions)")
        }

    expected_api_columns = {
        "id",
        "timestamp_utc",
        "request_id",
        "model_version",
        "customer_reference_hmac",
        "probability",
        "decision",
    }
    assert columns == expected_api_columns
    assert not set(FEATURE_COLUMNS).intersection(columns)
    assert "input_features_json" not in columns

    # Even a future/raw API log that adds a JSON feature payload is not a
    # permissible monitoring source. Monitoring must use the governed batch.
    with sqlite3.connect(database) as connection:
        connection.execute("ALTER TABLE predictions ADD COLUMN input_features_json TEXT")

    with pytest.raises(ValueError, match="Raw API prediction logs are not an accepted"):
        read_prediction_log(database)


@pytest.mark.parametrize(
    "identifier_column",
    [
        "id",
        "row_key",
        "request_id",
        "customer_id",
        "customer_reference",
        "customer_reference_hmac",
        "input_features_json",
    ],
)
def test_undeclared_identifiers_and_api_log_fields_are_rejected(
    reference,
    tmp_path,
    identifier_column,
):
    current = reference.copy()
    current[identifier_column] = "synthetic-identifier"

    with pytest.raises(ValueError, match="unsupported columns"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "rejected-batch",
        )

    assert not (tmp_path / "rejected-batch").exists()


def test_reference_baseline_with_missing_features_fails_closed(reference, tmp_path):
    invalid_reference = reference.copy()
    invalid_reference.loc[invalid_reference.index[0], "AGE"] = float("nan")

    with pytest.raises(ValueError, match="Reference baseline contains"):
        monitor_module.run_monitor(
            invalid_reference,
            reference,
            output_dir=tmp_path / "invalid-reference",
        )

    assert not (tmp_path / "invalid-reference").exists()


def test_partial_current_feature_missingness_is_reported(reference, tmp_path):
    current = reference.copy()
    missing_rows = current.index[:60]
    current.loc[missing_rows, "AGE"] = float("nan")

    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "partial-missing",
        as_of=datetime.now(timezone.utc),
    )

    quality_alert = _alert(result, "missing_or_out_of_range_input_share")
    assert quality_alert["value"] == pytest.approx(len(missing_rows) / len(current))
    assert quality_alert["status"] == "amber"


def test_all_missing_current_feature_is_inconclusive_and_quality_is_red(reference, tmp_path):
    current = reference.copy()
    current["AGE"] = float("nan")

    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "all-missing",
        as_of=datetime.now(timezone.utc),
    )

    psi_alert = _alert(result, "feature_psi:AGE")
    assert psi_alert["status"] == "inconclusive"
    assert psi_alert["value"] is None
    assert _alert(result, "missing_or_out_of_range_input_share")["status"] == "red"
    metric = _diagnostic(_statistical_payload(result), "AGE", "ks_statistic")
    assert metric["status"] == "inconclusive_no_finite_current_support"
    assert metric["current_sample_size"] == 0


def test_malformed_current_feature_fails_closed(reference, tmp_path):
    current = reference.copy()
    # pandas 3.x refuses assigning a string into the inferred int64 dtype.
    # Object dtype lets the monitor receive and reject the malformed value.
    current["AGE"] = current["AGE"].astype(object)
    current.loc[current.index[0], "AGE"] = "not-a-number"

    with pytest.raises(ValueError, match="feature AGE contains non-numeric values"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "malformed-feature",
        )

    assert not (tmp_path / "malformed-feature").exists()


def test_non_binary_optional_labels_fail_closed(reference, tmp_path):
    current = reference.copy()
    current.loc[current.index[0], "y_true"] = 2

    with pytest.raises(ValueError, match="y_true values must be binary"):
        monitor_module.run_monitor(
            reference,
            current,
            output_dir=tmp_path / "invalid-labels",
        )

    assert not (tmp_path / "invalid-labels").exists()


@pytest.mark.parametrize(
    ("metric", "value", "message"),
    [
        ("error_rate", float("nan"), "must be finite"),
        ("error_rate", -0.01, "within \\[0, 1\\]"),
        ("error_rate", 1.01, "within \\[0, 1\\]"),
        ("error_rate", True, "must be a numeric value"),
        ("p95_latency_ms", float("inf"), "must be finite"),
        ("p95_latency_ms", -1, "must be non-negative"),
        ("p95_latency_ms", False, "must be a numeric value"),
    ],
)
def test_invalid_operational_metrics_fail_before_reports_are_written(
    reference,
    tmp_path,
    metric,
    value,
    message,
):
    metrics_file = tmp_path / "operational-metrics.json"
    metrics_file.write_text(json.dumps({metric: value}), encoding="utf-8")
    output_dir = tmp_path / "invalid-operational-metrics"

    with pytest.raises(ValueError, match=message):
        monitor_module.run_monitor(
            reference,
            reference.copy(),
            output_dir=output_dir,
            operational_metrics_path=metrics_file,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "JSON object"),
        ({}, "must include"),
        ({"error_rate": 0.01, "unexpected": 3}, "unsupported fields"),
    ],
)
def test_operational_metrics_reject_invalid_json_shapes(payload, message, tmp_path):
    metrics_file = tmp_path / "operational-metrics.json"
    metrics_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        monitor_module._load_operational_metrics(metrics_file)


def test_valid_operational_metrics_produce_bounded_alerts(reference, tmp_path):
    metrics_file = tmp_path / "operational-metrics.json"
    metrics_file.write_text(
        json.dumps({"error_rate": 0.02, "p95_latency_ms": 350}),
        encoding="utf-8",
    )
    result = monitor_module.run_monitor(
        reference,
        reference.copy(),
        output_dir=tmp_path / "valid-operational-metrics",
        operational_metrics_path=metrics_file,
    )
    assert _alert(result, "api_error_rate")["status"] == "amber"
    assert _alert(result, "api_p95_latency_ms")["status"] == "amber"




def test_statistical_diagnostics_include_support_and_configuration(reference, tmp_path):
    result = monitor(reference, "stable", tmp_path)
    payload = _statistical_payload(result)
    psi = _diagnostic(payload, "LIMIT_BAL", "psi")
    ks = _diagnostic(payload, "LIMIT_BAL", "ks_statistic")
    js = _diagnostic(payload, "EDUCATION", "jensen_shannon_divergence")

    assert payload["diagnostic_status"] == "calculated"
    assert payload["configuration"]["threshold_status"] == "provisional"
    assert payload["configuration"]["psi"]["bins"] == 10
    assert psi["reference_sample_size"] == len(reference)
    assert psi["current_sample_size"] == len(reference)
    assert psi["configuration"]["binning"] == "reference_quantile_edges"
    assert ks["value"] == pytest.approx(0.0)
    assert ks["p_value"] == pytest.approx(1.0)
    assert js["value"] == pytest.approx(0.0, abs=1e-12)
    alert_names = {item["metric"] for item in _payload(result)["alerts"]}
    assert "ks_statistic:LIMIT_BAL" not in alert_names
    assert "jensen_shannon_divergence:EDUCATION" not in alert_names


def test_categorical_shift_is_reported_as_diagnostic_not_an_alert(reference, tmp_path):
    result = monitor(reference, "categorical_shift", tmp_path)
    payload = _statistical_payload(result)
    education = _diagnostic(payload, "EDUCATION", "jensen_shannon_divergence")
    assert education["status"] == "calculated"
    assert education["value"] > 0.05
    assert "jensen_shannon_divergence:EDUCATION" not in {
        item["metric"] for item in _payload(result)["alerts"]
    }


def test_unseen_ordinal_category_is_recorded_in_governed_batch_evidence(reference, tmp_path):
    current = reference.copy()
    current.loc[current.index[:120], "EDUCATION"] = 5
    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "unseen-ordinal-category",
        as_of=datetime.now(timezone.utc),
    )
    diagnostic = _diagnostic(
        _statistical_payload(result),
        "EDUCATION",
        "jensen_shannon_divergence",
    )
    assert diagnostic["unseen_categories"] == [5.0]
    assert diagnostic["unseen_category_observation_count"] == 120
    assert diagnostic["value"] > 0
    assert _alert(result, "missing_or_out_of_range_input_share")["value"] > 0


def test_small_batches_withhold_distribution_metrics(reference, tmp_path):
    small = reference.iloc[:50].copy()
    result = monitor_module.run_monitor(
        small,
        small.copy(),
        output_dir=tmp_path / "small-batches",
        as_of=datetime.now(timezone.utc),
    )
    payload = _statistical_payload(result)
    age = _diagnostic(payload, "AGE", "ks_statistic")
    assert age["status"] == "inconclusive_insufficient_sample_support"
    assert age["reference_sample_size"] == 50
    assert age["current_sample_size"] == 50
    assert age["value"] is None
    assert _alert(result, "feature_psi:AGE")["status"] == "inconclusive"


def test_nonfinite_current_values_are_counted_in_diagnostic_support(reference, tmp_path):
    current = reference.copy()
    current["AGE"] = current["AGE"].astype(float)
    current.loc[current.index[:9], "AGE"] = float("inf")
    result = monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / "nonfinite-current",
        as_of=datetime.now(timezone.utc),
    )
    diagnostic = _diagnostic(_statistical_payload(result), "AGE", "ks_statistic")
    assert diagnostic["status"] == "calculated_with_nonfinite_exclusions"
    assert diagnostic["current_sample_size"] == len(current) - 9
    assert diagnostic["current_infinite_count"] == 9


def test_duplicate_feature_columns_are_rejected_as_schema_mismatch(reference, tmp_path):
    duplicated = pd.concat([reference, reference[["AGE"]]], axis=1)
    output = tmp_path / "duplicate-feature-schema"
    with pytest.raises(ValueError, match="duplicate column names"):
        monitor_module.run_monitor(
            duplicated,
            reference.copy(),
            output_dir=output,
        )
    assert not output.exists()


def test_duplicate_scoring_timestamps_are_accepted_as_provenance(reference, tmp_path):
    assert reference["scored_at_utc"].duplicated().any()
    result = monitor_module.run_monitor(
        reference,
        reference.copy(),
        output_dir=tmp_path / "duplicate-timestamps",
        as_of=datetime.now(timezone.utc),
    )
    payload = _statistical_payload(result)
    assert any(
        "scored_at_utc is validated provenance only" in item
        for item in payload["limitations"]
    )


def test_statistical_evidence_is_reproducible_across_repeated_runs(reference, tmp_path):
    first = monitor_module.run_monitor(
        reference,
        reference.copy(),
        output_dir=tmp_path / "repeat-one",
        scenario="stable",
        simulated=True,
        as_of=datetime.now(timezone.utc),
    )
    second = monitor_module.run_monitor(
        reference,
        reference.copy(),
        output_dir=tmp_path / "repeat-two",
        scenario="stable",
        simulated=True,
        as_of=datetime.now(timezone.utc),
    )
    assert _statistical_payload(first) == _statistical_payload(second)


def test_red_advisory_monitoring_result_does_not_change_cli_exit_status(monkeypatch, reference):
    monkeypatch.setattr(sys, "argv", [
        "monitor", "--reference", "reference.csv", "--current", "current.csv",
        "--output-dir", "unused",
    ])
    monkeypatch.setattr(monitor_module.pd, "read_csv", lambda _path: reference.copy())
    monkeypatch.setattr(
        monitor_module,
        "run_monitor",
        lambda *args, **kwargs: {"red": 12, "amber": 3, "alerts": 15},
    )
    assert monitor_module.main() == 0


@pytest.mark.parametrize("status_line", ["status: approved", ""])
def test_thresholds_must_be_explicitly_provisional(
    reference,
    tmp_path,
    status_line,
):
    thresholds = tmp_path / "non-provisional.yaml"
    thresholds.write_text(status_line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="status: provisional"):
        monitor_module.run_monitor(
            reference,
            reference.copy(),
            output_dir=tmp_path / "non-provisional",
            thresholds_path=thresholds,
        )

    assert not (tmp_path / "non-provisional").exists()
