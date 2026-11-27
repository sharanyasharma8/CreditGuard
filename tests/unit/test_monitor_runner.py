"""Focused tests for operational alert scenarios and serving-log compatibility."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from monitoring import run_monitor as monitor_module
from monitoring.run_monitor import read_prediction_log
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


def test_current_serving_log_schema_fails_with_actionable_message(tmp_path):
    database = tmp_path / "predictions.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                request_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                customer_reference_hmac TEXT,
                probability REAL NOT NULL,
                decision TEXT NOT NULL
            )
            """
        )

    with pytest.raises(ValueError, match="does not contain input_features_json"):
        read_prediction_log(database)
