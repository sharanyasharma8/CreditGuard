"""Focused tests for operational alert scenarios and serving-log compatibility."""

import json
import sqlite3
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


def _alert(result, metric):
    alerts = _payload(result)["alerts"]
    return next(item for item in alerts if item["metric"] == metric)


def _red_alerts(result):
    return [
        item for item in _payload(result)["alerts"]
        if item["status"] == "red"
    ]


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
    report = Path(result["evidently_report"]).read_text(encoding="utf-8")
    assert payload["simulated"] is True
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


def test_api_metadata_only_prediction_log_is_rejected_by_monitor(tmp_path):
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
        connection.execute(
            """
            INSERT INTO predictions (
                timestamp_utc, request_id, model_version,
                customer_reference_hmac, probability, decision
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "2026-11-28T10:00:00+00:00",
                "synthetic-request",
                "creditguard-api-test-v1",
                "a" * 64,
                0.73,
                "flag",
            ),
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

    with pytest.raises(ValueError, match="does not contain input_features_json"):
        read_prediction_log(database)
